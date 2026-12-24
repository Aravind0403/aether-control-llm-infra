import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, NamedTuple


class AdmissionMode(str, Enum):
    PASSTHROUGH = "passthrough"
    STATIC_CONCURRENCY = "static_concurrency"
    BOUNDED_QUEUE = "bounded_queue"
    SESSION_AWARE = "session_aware"
    SESSION_AWARE_NO_BYPASS = "session_aware_no_bypass"


class AdmissionShedReason(str, Enum):
    CAPACITY_EXCEEDED = "QueueCapacityExceeded"
    DEADLINE_EXPIRED = "QueueDeadlineExpired"
    SESSION_BUDGET_EXCEEDED = "SessionBudgetExceeded"


class AdmissionResult(NamedTuple):
    admitted: bool
    queue_wait_ms: float
    status_code: int
    shed_reason: Optional[AdmissionShedReason] = None
    retry_after_s: int = 5


class QueueCapacityExceededError(Exception):
    """Raised when queue depth exceeds max_queue capacity."""
    def __init__(self, retry_after_s: int = 5):
        super().__init__("Queue capacity exceeded; request shed with HTTP 429")
        self.retry_after_s = retry_after_s


class QueueDeadlineExpiredError(Exception):
    """Raised when request waits in queue longer than queue_deadline_ms."""
    def __init__(self, wait_ms: float, retry_after_s: int = 5):
        super().__init__(f"Queue deadline expired after {wait_ms:.1f}ms; request shed with HTTP 429")
        self.wait_ms = wait_ms
        self.retry_after_s = retry_after_s


class BoundedQueueController:
    """Bounded Queue & Execution Slot Admission Controller.
    
    Implements true bounded admission control:
    - Bounded concurrency: Limits active upstream vLLM requests to `max_concurrency`.
    - Bounded queue: If waiting queue reaches `max_queue`, sheds immediately with 429.
    - Queue deadline: If wait in queue reaches `deadline_ms` before slot acquisition, sheds with 429.
    - Holds execution slot until the upstream stream closes (guaranteed cleanup).
    """

    def __init__(
        self,
        mode: AdmissionMode = AdmissionMode.BOUNDED_QUEUE,
        max_concurrency: int = 8,
        max_queue: int = 32,
        deadline_ms: float = 500.0,
        retry_after_s: int = 5,
    ):
        self.mode = mode
        self.max_concurrency = max_concurrency
        self.max_queue = max_queue
        self.deadline_s = deadline_ms / 1000.0
        self.deadline_ms = deadline_ms
        self.retry_after_s = retry_after_s

        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._lock = asyncio.Lock()
        self._active_count = 0
        self._queued_count = 0

        # Telemetry metrics
        self.total_offered = 0
        self.total_admitted = 0
        self.total_shed_capacity = 0
        self.total_shed_deadline = 0

    @property
    def active_requests(self) -> int:
        return self._active_count

    @property
    def queued_requests(self) -> int:
        return self._queued_count

    @asynccontextmanager
    async def acquire(self):
        """Context manager for acquiring and guaranteed release of an execution slot."""
        wait_ms = await self.acquire_slot()
        try:
            yield wait_ms
        finally:
            self.release_slot()

    async def acquire_slot(self) -> float:
        """Acquires an execution slot according to the admission mode.
        
        Returns:
            queue_wait_ms: Time spent waiting in queue before acquiring slot.
            
        Raises:
            QueueCapacityExceededError: If queue is at capacity.
            QueueDeadlineExpiredError: If deadline elapsed while waiting.
        """
        arrival_t = time.perf_counter()

        async with self._lock:
            self.total_offered += 1

            if self.mode == AdmissionMode.PASSTHROUGH:
                self._active_count += 1
                self.total_admitted += 1
                return 0.0

            if self.mode == AdmissionMode.STATIC_CONCURRENCY:
                if self._active_count >= self.max_concurrency:
                    self.total_shed_capacity += 1
                    raise QueueCapacityExceededError(retry_after_s=self.retry_after_s)
                self._active_count += 1
                self.total_admitted += 1
                return 0.0

            if self.mode == AdmissionMode.BOUNDED_QUEUE:
                # If an execution slot is immediately free, acquire it directly without queueing
                if self._active_count < self.max_concurrency:
                    await self._semaphore.acquire()
                    self._active_count += 1
                    self.total_admitted += 1
                    return 0.0

                # All execution slots are busy; request must wait in queue
                if self._queued_count >= self.max_queue:
                    self.total_shed_capacity += 1
                    raise QueueCapacityExceededError(retry_after_s=self.retry_after_s)

                self._queued_count += 1

        # Request entered waiting queue; wait for semaphore slot with deadline
        in_queue = True
        slot_acquired = False
        try:
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=self.deadline_s)
            except asyncio.TimeoutError:
                async with self._lock:
                    if in_queue:
                        self._queued_count = max(0, self._queued_count - 1)
                        self.total_shed_deadline += 1
                        in_queue = False
                wait_ms = (time.perf_counter() - arrival_t) * 1000.0
                raise QueueDeadlineExpiredError(wait_ms=wait_ms, retry_after_s=self.retry_after_s)

            # Slot acquired successfully from queue
            async with self._lock:
                if in_queue:
                    self._queued_count = max(0, self._queued_count - 1)
                    in_queue = False
                self._active_count += 1
                self.total_admitted += 1
                slot_acquired = True

            queue_wait_ms = (time.perf_counter() - arrival_t) * 1000.0
            return queue_wait_ms

        except (QueueCapacityExceededError, QueueDeadlineExpiredError):
            raise
        except BaseException:
            # Handles CancelledError and any unexpected exception
            if slot_acquired:
                self.release_slot()
            async with self._lock:
                if in_queue:
                    self._queued_count = max(0, self._queued_count - 1)
                    in_queue = False
            raise

    def release_slot(self):
        """Releases the execution slot held by the request."""
        if self.mode == AdmissionMode.PASSTHROUGH:
            self._active_count = max(0, self._active_count - 1)
            return

        if self.mode == AdmissionMode.STATIC_CONCURRENCY:
            self._active_count = max(0, self._active_count - 1)
            return

        # Mode: BOUNDED_QUEUE
        self._active_count = max(0, self._active_count - 1)
        self._semaphore.release()


@dataclass
class SessionState:
    """Tracks KV-token reservation and lifecycle for an admitted agent session."""
    session_id: str
    root_session_id: str
    parent_session_id: Optional[str]
    reserved_tokens: int
    last_activity_t: float
    is_subagent: bool = False
    active_requests: int = 0


class SessionAdmissionResult(NamedTuple):
    queue_wait_ms: float
    admission_class: str  # NEW_SESSION | CONTINUING | SUBAGENT_BYPASS | SUBAGENT_GATED | STATELESS
    reserved_tokens_total: int


class SessionAdmissionController:
    """Session-Aware KV-Footprint Admission Controller (gateway-layer).

    Scope boundary: manages *admission* into stock vLLM by tracking estimated
    live KV-token footprints across multi-turn tool pauses. Does not pin or
    override vLLM's internal LRU block eviction once requests are inside vLLM.

    Rules (cheapest check first):
    1. Reap idle sessions older than `session_ttl_s` with zero in-flight requests.
    2. Continuing turn of an admitted session skips the session-budget gate.
    3. Subagent whose ancestor is admitted bypasses the session-budget gate when
       `allow_subagent_bypass=True` (preventing parent-waiting-on-child deadlock).
       Setting `allow_subagent_bypass=False` reproduces the deadlock for experiments.
    4. New root sessions (or gated subagents) wait until
       `reserved_tokens + est_tokens <= kv_budget_tokens` (bounded by `max_queue`
       and `deadline_ms`).
    5. All admitted requests share `max_concurrency` active upstream HTTP slots.
    """

    def __init__(
        self,
        mode: AdmissionMode = AdmissionMode.SESSION_AWARE,
        max_concurrency: int = 8,
        kv_budget_tokens: int = 65536,
        default_session_tokens: int = 4096,
        session_ttl_s: float = 120.0,
        max_queue: int = 32,
        deadline_ms: float = 5000.0,
        allow_subagent_bypass: bool = True,
        retry_after_s: int = 5,
        max_sessions: Optional[int] = None,
    ):
        self.mode = mode
        self.max_concurrency = max_concurrency
        self.kv_budget_tokens = kv_budget_tokens
        self.default_session_tokens = default_session_tokens
        self.session_ttl_s = session_ttl_s
        self.max_queue = max_queue
        self.deadline_s = deadline_ms / 1000.0
        self.deadline_ms = deadline_ms
        self.allow_subagent_bypass = allow_subagent_bypass
        self.retry_after_s = retry_after_s
        self.max_sessions = max_sessions

        self._cond = asyncio.Condition()
        self._active_count = 0
        self._queued_count = 0
        self._sessions: Dict[str, SessionState] = {}

        # Telemetry metrics
        self.total_offered = 0
        self.total_admitted = 0
        self.total_continuing_admitted = 0
        self.total_subagent_bypasses = 0
        self.total_shed_capacity = 0
        self.total_shed_deadline = 0
        self.total_session_deadlock_timeouts = 0
        self.total_sessions_completed = 0
        self.total_sessions_expired = 0

    @property
    def active_requests(self) -> int:
        return self._active_count

    @property
    def queued_requests(self) -> int:
        return self._queued_count

    @property
    def reserved_tokens(self) -> int:
        return sum(s.reserved_tokens for s in self._sessions.values())

    @property
    def admitted_sessions(self) -> int:
        return sum(1 for s in self._sessions.values() if not s.is_subagent)

    @property
    def admitted_subagents(self) -> int:
        return sum(1 for s in self._sessions.values() if s.is_subagent)

    def _reap_expired_locked(self, now: float) -> int:
        """Removes idle sessions whose TTL has elapsed (caller holds self._cond)."""
        if self.session_ttl_s <= 0:
            return 0
        expired_roots = [
            sid for sid, st in self._sessions.items()
            if not st.is_subagent
            and st.active_requests == 0
            and (now - st.last_activity_t) >= self.session_ttl_s
        ]
        # Also reap orphaned/idle subagents individually
        expired_subs = [
            sid for sid, st in self._sessions.items()
            if st.is_subagent
            and st.active_requests == 0
            and (now - st.last_activity_t) >= self.session_ttl_s
        ]
        removed = 0
        for sid in expired_subs:
            if sid in self._sessions:
                del self._sessions[sid]
                removed += 1
        for rid in expired_roots:
            # Keep root if a child subagent is still actively executing
            has_active_child = any(
                st.root_session_id == rid and st.active_requests > 0
                for st in self._sessions.values()
                if st.session_id != rid
            )
            if has_active_child:
                continue
            to_drop = [
                sid for sid, st in self._sessions.items()
                if sid == rid or (st.root_session_id == rid and st.active_requests == 0)
            ]
            for sid in to_drop:
                del self._sessions[sid]
                removed += 1
        if removed:
            self.total_sessions_expired += removed
        return removed

    def _find_admitted_root_locked(self, parent_session_id: Optional[str]) -> Optional[str]:
        """Resolves parent_session_id to an admitted root session ID, guarding against cycles."""
        if not parent_session_id:
            return None
        seen = set()
        curr = parent_session_id
        while curr and curr not in seen:
            seen.add(curr)
            st = self._sessions.get(curr)
            if st is not None:
                return st.root_session_id
            break
        return None

    @asynccontextmanager
    async def acquire_session(
        self,
        session_id: Optional[str] = None,
        parent_session_id: Optional[str] = None,
        est_tokens: Optional[int] = None,
    ):
        """Context manager acquiring a session reservation and execution slot."""
        result = await self.acquire_slot_for_session(
            session_id=session_id,
            parent_session_id=parent_session_id,
            est_tokens=est_tokens,
        )
        try:
            yield result
        finally:
            await self.release_slot_async(session_id=session_id, session_done=False)

    async def acquire_slot_for_session(
        self,
        session_id: Optional[str] = None,
        parent_session_id: Optional[str] = None,
        est_tokens: Optional[int] = None,
    ) -> SessionAdmissionResult:
        """Evaluates session-budget gate + in-flight concurrency limit."""
        arrival_t = time.monotonic()
        deadline_t = arrival_t + self.deadline_s
        tokens_needed = max(1, int(est_tokens)) if est_tokens and est_tokens > 0 else self.default_session_tokens

        async with self._cond:
            self.total_offered += 1
            self._reap_expired_locked(arrival_t)

            # Determine admission class
            is_stateless = session_id is None
            if is_stateless:
                admission_class = "STATELESS"
                needs_session_gate = True
            elif session_id in self._sessions:
                admission_class = "CONTINUING"
                needs_session_gate = False
            else:
                parent_root = self._find_admitted_root_locked(parent_session_id)
                if parent_root is not None and self.allow_subagent_bypass:
                    admission_class = "SUBAGENT_BYPASS"
                    needs_session_gate = False
                elif parent_session_id is not None:
                    admission_class = "SUBAGENT_GATED"
                    needs_session_gate = True
                else:
                    admission_class = "NEW_SESSION"
                    needs_session_gate = True

            # Fail fast if a single new session exceeds total budget even with zero admitted sessions
            if (
                self.max_sessions is None
                and needs_session_gate
                and not is_stateless
                and tokens_needed > self.kv_budget_tokens
                and len(self._sessions) == 0
            ):
                self.total_shed_capacity += 1
                raise QueueCapacityExceededError(retry_after_s=self.retry_after_s)

            # Helper predicates checked on each wakeup
            def can_enter() -> bool:
                now = time.monotonic()
                self._reap_expired_locked(now)
                if self._active_count >= self.max_concurrency:
                    return False
                if not needs_session_gate or is_stateless:
                    return True
                # Re-check in case another request admitted same session/parent while waiting
                if session_id in self._sessions:
                    return True
                if self.allow_subagent_bypass and self._find_admitted_root_locked(parent_session_id) is not None:
                    return True
                if self.max_sessions is not None:
                    return self.admitted_sessions < self.max_sessions
                return (self.reserved_tokens + tokens_needed) <= self.kv_budget_tokens

            entered_queue = False
            if not can_enter():
                if self._queued_count >= self.max_queue:
                    self.total_shed_capacity += 1
                    raise QueueCapacityExceededError(retry_after_s=self.retry_after_s)
                self._queued_count += 1
                entered_queue = True

            try:
                while not can_enter():
                    remaining = deadline_t - time.monotonic()
                    if remaining <= 0:
                        self.total_shed_deadline += 1
                        if admission_class == "SUBAGENT_GATED":
                            self.total_session_deadlock_timeouts += 1
                        wait_ms = (time.monotonic() - arrival_t) * 1000.0
                        raise QueueDeadlineExpiredError(wait_ms=wait_ms, retry_after_s=self.retry_after_s)
                    try:
                        await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        # Re-check once after timeout in case of simultaneous wakeup
                        if can_enter():
                            break
                        self.total_shed_deadline += 1
                        if admission_class == "SUBAGENT_GATED":
                            self.total_session_deadlock_timeouts += 1
                        wait_ms = (time.monotonic() - arrival_t) * 1000.0
                        raise QueueDeadlineExpiredError(wait_ms=wait_ms, retry_after_s=self.retry_after_s)

                # Commit session reservation + active execution slot atomically
                now = time.monotonic()
                if session_id is not None:
                    if session_id in self._sessions:
                        st = self._sessions[session_id]
                        st.reserved_tokens = max(st.reserved_tokens, tokens_needed)
                        st.last_activity_t = now
                        st.active_requests += 1
                        if admission_class == "CONTINUING":
                            self.total_continuing_admitted += 1
                    else:
                        parent_root = self._find_admitted_root_locked(parent_session_id)
                        if parent_root is not None and self.allow_subagent_bypass:
                            admission_class = "SUBAGENT_BYPASS"
                        is_sub = parent_root is not None and self.allow_subagent_bypass
                        root_id = parent_root if is_sub else session_id
                        self._sessions[session_id] = SessionState(
                            session_id=session_id,
                            root_session_id=root_id,
                            parent_session_id=parent_session_id if is_sub else None,
                            reserved_tokens=tokens_needed,
                            last_activity_t=now,
                            is_subagent=is_sub,
                            active_requests=1,
                        )
                        if is_sub:
                            self.total_subagent_bypasses += 1
                            # Refresh root activity while child executes
                            if root_id in self._sessions:
                                self._sessions[root_id].last_activity_t = now

                self._active_count += 1
                self.total_admitted += 1
                reserved_total = self.reserved_tokens
                wait_ms = (now - arrival_t) * 1000.0
                return SessionAdmissionResult(
                    queue_wait_ms=wait_ms,
                    admission_class=admission_class,
                    reserved_tokens_total=reserved_total,
                )
            finally:
                if entered_queue:
                    self._queued_count = max(0, self._queued_count - 1)

    async def release_slot_async(
        self,
        session_id: Optional[str] = None,
        session_done: bool = False,
        observed_tokens: Optional[int] = None,
    ) -> None:
        """Releases execution slot, updates observed KV footprint, and closes session if done."""
        async with self._cond:
            self._active_count = max(0, self._active_count - 1)
            now = time.monotonic()

            if session_id is not None and session_id in self._sessions:
                st = self._sessions[session_id]
                st.active_requests = max(0, st.active_requests - 1)
                st.last_activity_t = now
                if st.is_subagent and st.root_session_id in self._sessions:
                    self._sessions[st.root_session_id].last_activity_t = now
                if observed_tokens is not None and observed_tokens > 0:
                    st.reserved_tokens = max(st.reserved_tokens, int(observed_tokens))

                if session_done and st.active_requests == 0:
                    self._close_session_locked(session_id)

            self._cond.notify_all()

    def _close_session_locked(self, session_id: str) -> bool:
        """Closes a session (and idle children if closing a root). Caller holds self._cond."""
        st = self._sessions.get(session_id)
        if st is None:
            return False
        if st.is_subagent:
            del self._sessions[session_id]
            self.total_sessions_completed += 1
            return True

        # Root session: remove root + any idle child subagents
        to_remove = [
            sid for sid, child in self._sessions.items()
            if sid == session_id or (child.root_session_id == session_id and child.active_requests == 0)
        ]
        for sid in to_remove:
            del self._sessions[sid]
        self.total_sessions_completed += 1
        return True

    async def close_session(self, session_id: str) -> bool:
        """Explicitly closes a session (e.g. POST /v1/sessions/{id}/close)."""
        async with self._cond:
            st = self._sessions.get(session_id)
            if st is None:
                return False
            closed = self._close_session_locked(session_id)
            self._cond.notify_all()
            return closed

    def stats_dict(self) -> Dict[str, object]:
        return {
            "active_requests": self._active_count,
            "queued_requests": self._queued_count,
            "admitted_sessions": self.admitted_sessions,
            "admitted_subagents": self.admitted_subagents,
            "reserved_tokens": self.reserved_tokens,
            "kv_budget_tokens": self.kv_budget_tokens,
            "allow_subagent_bypass": self.allow_subagent_bypass,
            "total_offered": self.total_offered,
            "total_admitted": self.total_admitted,
            "total_continuing_admitted": self.total_continuing_admitted,
            "total_subagent_bypasses": self.total_subagent_bypasses,
            "total_shed_capacity": self.total_shed_capacity,
            "total_shed_deadline": self.total_shed_deadline,
            "total_session_deadlock_timeouts": self.total_session_deadlock_timeouts,
            "total_sessions_completed": self.total_sessions_completed,
            "total_sessions_expired": self.total_sessions_expired,
            "mode": self.mode.value,
        }
