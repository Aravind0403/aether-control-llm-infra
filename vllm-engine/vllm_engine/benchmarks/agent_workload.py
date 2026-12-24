"""Multi-turn agentic workload generator & replay runner for session-aware admission.

Models realistic coding-agent behavior against stock vLLM (with --enable-prefix-caching)
or the local mock backend:
- Root sessions arrive on an open-loop schedule with growing shared prompt prefixes.
- Between turns, sessions pause for simulated tool calls (HTTP idle, KV state live).
- Sessions may spawn a child subagent (X-Parent-Session-Id) and block until it finishes.
- Optionally scrapes vLLM's Prometheus /metrics endpoint for KV cache usage, prefix
  cache hit rate, and preemption counts.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import httpx
import numpy as np


@dataclass
class AgentSessionSpec:
    session_id: str
    arrival_s: float
    turns: int
    est_tokens: int
    tool_pause_s: float
    max_output_tokens: int = 32
    spawn_subagent_after_turn: Optional[int] = None  # 1-indexed turn after which parent waits on child
    subagent_est_tokens: int = 512
    subagent_turns: int = 1
    prefix_seed_text: str = ""


@dataclass
class AgentBenchmarkSummary:
    mode_label: str
    sessions_offered: int
    sessions_completed: int
    sessions_failed: int
    sessions_deadlocked: int
    requests_sent: int
    requests_shed_429: int
    total_duration_s: float
    session_completion_rate_pct: float
    turn1_ttft_p50_ms: float
    turn1_ttft_p99_ms: float
    resumed_ttft_p50_ms: float
    resumed_ttft_p99_ms: float
    turn1_queue_wait_p99_ms: float
    gateway_stats: Dict[str, Any] = field(default_factory=dict)
    vllm_metrics_before: Optional[Dict[str, float]] = None
    vllm_metrics_after: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _make_prefix_text(session_id: str, approx_tokens: int) -> str:
    """Builds a deterministic repeated-word prefix (~approx_tokens Qwen BPE tokens)."""
    vocab = [
        "context", "module", "scheduler", "cache", "kvblock", "prefill",
        "decode", "session", "agent", "tool", "kernel", "metric",
    ]
    # Empirically measured on Qwen2.5-1.5B-Instruct tokenizer: ~1.177 tokens/word for vocab
    words_needed = max(8, int(approx_tokens / 1.177))
    body = " ".join(vocab[i % len(vocab)] for i in range(words_needed))
    return f"[session={session_id}] System context: {body}"


def generate_agent_sessions(
    num_sessions: int = 12,
    arrival_rate_rps: float = 2.0,
    seed: int = 42,
    turns: int = 3,
    tool_pause_s: float = 0.08,
    short_tokens: int = 1024,
    long_tokens: int = 4096,
    mixed_cohort: bool = True,
    subagent_fraction: float = 0.5,
    max_output_tokens: int = 32,
) -> List[AgentSessionSpec]:
    """Generates a deterministic, reproducible open-loop multi-turn agent trace."""
    rng = np.random.default_rng(seed)
    specs: List[AgentSessionSpec] = []
    current_t = 0.0

    for i in range(num_sessions):
        if i > 0 and arrival_rate_rps > 0:
            current_t += float(rng.exponential(scale=1.0 / arrival_rate_rps))
        sid = f"sess-{i:03d}"
        if mixed_cohort:
            est_tok = long_tokens if (i % 3 == 0) else short_tokens
        else:
            est_tok = short_tokens
        spawns_child = (turns >= 2) and (rng.random() < subagent_fraction)
        spawn_turn = 1 if spawns_child else None
        specs.append(
            AgentSessionSpec(
                session_id=sid,
                arrival_s=current_t,
                turns=turns,
                est_tokens=est_tok,
                tool_pause_s=tool_pause_s,
                max_output_tokens=max_output_tokens,
                spawn_subagent_after_turn=spawn_turn,
                subagent_est_tokens=max(256, est_tok // 4),
                subagent_turns=1,
                prefix_seed_text=_make_prefix_text(sid, est_tok),
            )
        )
    return specs


def parse_vllm_prometheus_metrics(text: str) -> Dict[str, float]:
    """Extracts key vLLM KV-cache and preemption gauges/counters from Prometheus text."""
    targets = {
        "gpu_cache_usage_perc": r"vllm:gpu_cache_usage_perc(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
        "gpu_prefix_cache_hit_rate": r"vllm:gpu_prefix_cache_hit_rate(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
        "num_preemptions_total": r"vllm:num_preemptions_total(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
        "num_requests_waiting": r"vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
    }
    parsed: Dict[str, float] = {}
    for key, pattern in targets.items():
        m = re.search(pattern, text)
        if m:
            try:
                parsed[key] = float(m.group(1))
            except ValueError:
                pass
    return parsed


async def scrape_vllm_metrics(backend_url: Optional[str]) -> Optional[Dict[str, float]]:
    if not backend_url:
        return None
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{backend_url.rstrip('/')}/metrics")
            if resp.status_code != 200:
                return None
            data = parse_vllm_prometheus_metrics(resp.text)
            return data if data else None
    except Exception:
        return None


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=float), p))


async def _send_turn_streaming(
    client: httpx.AsyncClient,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    session_id: str,
    est_tokens: int,
    session_done: bool,
    parent_session_id: Optional[str] = None,
    timeout_s: float = 60.0,
) -> Dict[str, Any]:
    headers = {
        "X-Session-Id": session_id,
        "X-Est-Tokens": str(est_tokens),
        "X-Session-Done": "true" if session_done else "false",
    }
    if parent_session_id:
        headers["X-Parent-Session-Id"] = parent_session_id

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
    }

    t0 = time.perf_counter()
    first_content_t: Optional[float] = None
    queue_wait_ms = 0.0
    reply_parts: List[str] = []

    try:
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=timeout_s,
        ) as resp:
            if resp.headers.get("x-aether-queue-time-ms"):
                try:
                    queue_wait_ms = float(resp.headers["x-aether-queue-time-ms"])
                except ValueError:
                    pass
            if resp.status_code == 429:
                return {
                    "ok": False,
                    "shed_429": True,
                    "status_code": 429,
                    "ttft_ms": None,
                    "queue_wait_ms": queue_wait_ms,
                    "reply": "",
                }
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "shed_429": False,
                    "status_code": resp.status_code,
                    "ttft_ms": None,
                    "queue_wait_ms": queue_wait_ms,
                    "reply": "",
                }

            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = evt.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        if first_content_t is None:
                            first_content_t = time.perf_counter()
                        reply_parts.append(content)

        ttft_ms = ((first_content_t - t0) * 1000.0) if first_content_t is not None else None
        return {
            "ok": True,
            "shed_429": False,
            "status_code": 200,
            "ttft_ms": ttft_ms,
            "queue_wait_ms": queue_wait_ms,
            "reply": "".join(reply_parts),
        }
    except Exception:
        return {
            "ok": False,
            "shed_429": False,
            "status_code": 0,
            "ttft_ms": None,
            "queue_wait_ms": queue_wait_ms,
            "reply": "",
        }


async def run_agent_workload_replay(
    client: httpx.AsyncClient,
    sessions: List[AgentSessionSpec],
    model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    mode_label: str = "session_aware",
    vllm_metrics_url: Optional[str] = None,
    request_timeout_s: float = 60.0,
) -> AgentBenchmarkSummary:
    """Replays a multi-turn parent/subagent session trace against a gateway client."""
    metrics_before = await scrape_vllm_metrics(vllm_metrics_url)

    t_start = time.perf_counter()
    requests_sent = 0
    requests_shed_429 = 0
    sessions_completed = 0
    sessions_failed = 0
    sessions_deadlocked = 0
    turn1_ttfts: List[float] = []
    resumed_ttfts: List[float] = []
    turn1_queue_waits: List[float] = []

    async def run_one_session(spec: AgentSessionSpec) -> None:
        nonlocal requests_sent, requests_shed_429, sessions_completed, sessions_failed, sessions_deadlocked
        if spec.arrival_s > 0:
            await asyncio.sleep(spec.arrival_s)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": spec.prefix_seed_text},
        ]
        try:
            for turn_idx in range(1, spec.turns + 1):
                messages.append({"role": "user", "content": f"Turn {turn_idx}: analyze step {turn_idx}."})
                is_last = turn_idx == spec.turns
                requests_sent += 1
                res = await _send_turn_streaming(
                    client=client,
                    model=model,
                    messages=messages,
                    max_tokens=spec.max_output_tokens,
                    session_id=spec.session_id,
                    est_tokens=spec.est_tokens,
                    session_done=is_last,
                    timeout_s=request_timeout_s,
                )
                if res["shed_429"]:
                    requests_shed_429 += 1
                if not res["ok"]:
                    sessions_failed += 1
                    # Explicitly close session if it was already admitted on earlier turns
                    if turn_idx > 1:
                        await client.post(f"/v1/sessions/{spec.session_id}/close")
                    return

                if res["ttft_ms"] is not None:
                    if turn_idx == 1:
                        turn1_ttfts.append(res["ttft_ms"])
                        turn1_queue_waits.append(res["queue_wait_ms"])
                    else:
                        resumed_ttfts.append(res["ttft_ms"])

                messages.append({"role": "assistant", "content": res["reply"] or "ok"})

                # Optional blocking subagent call (parent waits for child!)
                if spec.spawn_subagent_after_turn == turn_idx:
                    child_id = f"{spec.session_id}-child"
                    child_messages = [
                        {"role": "user", "content": f"Subagent task for {spec.session_id}."}
                    ]
                    requests_sent += 1
                    child_res = await _send_turn_streaming(
                        client=client,
                        model=model,
                        messages=child_messages,
                        max_tokens=max(8, spec.max_output_tokens // 2),
                        session_id=child_id,
                        parent_session_id=spec.session_id,
                        est_tokens=spec.subagent_est_tokens,
                        session_done=True,
                        timeout_s=request_timeout_s,
                    )
                    if child_res["shed_429"]:
                        requests_shed_429 += 1
                    if not child_res["ok"]:
                        sessions_deadlocked += 1
                        sessions_failed += 1
                        await client.post(f"/v1/sessions/{spec.session_id}/close")
                        return
                    messages.append({"role": "user", "content": f"Tool/subagent result: {child_res['reply']}"})

                if not is_last and spec.tool_pause_s > 0:
                    await asyncio.sleep(spec.tool_pause_s)

            sessions_completed += 1
        except Exception:
            sessions_failed += 1

    await asyncio.gather(*(run_one_session(s) for s in sessions))
    total_duration_s = time.perf_counter() - t_start

    gateway_stats: Dict[str, Any] = {}
    try:
        sr = await client.get("/aether/stats", timeout=2.0)
        if sr.status_code == 200:
            gateway_stats = sr.json().get("controller", {})
    except Exception:
        pass

    metrics_after = await scrape_vllm_metrics(vllm_metrics_url)
    offered = len(sessions)
    rate_pct = (sessions_completed / offered * 100.0) if offered > 0 else 0.0

    return AgentBenchmarkSummary(
        mode_label=mode_label,
        sessions_offered=offered,
        sessions_completed=sessions_completed,
        sessions_failed=sessions_failed,
        sessions_deadlocked=sessions_deadlocked,
        requests_sent=requests_sent,
        requests_shed_429=requests_shed_429,
        total_duration_s=total_duration_s,
        session_completion_rate_pct=rate_pct,
        turn1_ttft_p50_ms=_percentile(turn1_ttfts, 50),
        turn1_ttft_p99_ms=_percentile(turn1_ttfts, 99),
        resumed_ttft_p50_ms=_percentile(resumed_ttfts, 50),
        resumed_ttft_p99_ms=_percentile(resumed_ttfts, 99),
        turn1_queue_wait_p99_ms=_percentile(turn1_queue_waits, 99),
        gateway_stats=gateway_stats,
        vllm_metrics_before=metrics_before,
        vllm_metrics_after=metrics_after,
    )
