import asyncio
import json
import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import httpx
from starlette.requests import Request

from vllm_engine.gateway.admission import (
    AdmissionMode,
    SessionAdmissionController,
    QueueCapacityExceededError,
    QueueDeadlineExpiredError,
)
from vllm_engine.gateway.proxy import create_gateway_app
from vllm_engine.benchmarks.agent_workload import (
    AgentSessionSpec,
    generate_agent_sessions,
    parse_vllm_prometheus_metrics,
    run_agent_workload_replay,
)


def _create_mock_agent_backend(chunk_delay_s: float = 0.005):
    mock_app = FastAPI()

    @mock_app.post("/v1/chat/completions")
    async def chat_completions(req: Request):
        body = await req.json()
        max_tokens = min(body.get("max_tokens", 8), 16)
        is_stream = body.get("stream", False)

        if not is_stream:
            return {
                "id": "chatcmpl-agent-mock",
                "choices": [{"message": {"role": "assistant", "content": "done"}}],
                "usage": {"prompt_tokens": 512, "completion_tokens": max_tokens, "total_tokens": 512 + max_tokens},
            }

        async def gen():
            for i in range(max_tokens):
                await asyncio.sleep(chunk_delay_s)
                yield f"data: {json.dumps({'id': 'c', 'choices': [{'delta': {'content': 'tok '}}]})}\n\n"
            usage = {"prompt_tokens": 512, "completion_tokens": max_tokens, "total_tokens": 512 + max_tokens}
            yield f"data: {json.dumps({'id': 'c', 'choices': [], 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return mock_app


@pytest.mark.asyncio
async def test_continuing_turn_skips_session_budget_gate():
    ctrl = SessionAdmissionController(
        max_concurrency=2,
        kv_budget_tokens=4096,
        default_session_tokens=4096,
        deadline_ms=100.0,
    )
    # Admit parent filling 100% of KV budget, then release HTTP slot (tool pause)
    r1 = await ctrl.acquire_slot_for_session(session_id="parent", est_tokens=4096)
    assert r1.admission_class == "NEW_SESSION"
    assert ctrl.reserved_tokens == 4096
    await ctrl.release_slot_async(session_id="parent", session_done=False)
    assert ctrl.active_requests == 0
    assert ctrl.admitted_sessions == 1

    # New unrelated session must shed after deadline because budget is full
    with pytest.raises(QueueDeadlineExpiredError):
        await ctrl.acquire_slot_for_session(session_id="other", est_tokens=1024)

    # Continuing turn of parent MUST pass immediately (even with budget full and growing tokens)
    r2 = await ctrl.acquire_slot_for_session(session_id="parent", est_tokens=5000)
    assert r2.admission_class == "CONTINUING"
    assert r2.queue_wait_ms < 50.0
    await ctrl.release_slot_async(session_id="parent", session_done=True)

    assert ctrl.admitted_sessions == 0
    assert ctrl.reserved_tokens == 0
    assert ctrl.total_sessions_completed == 1


@pytest.mark.asyncio
async def test_subagent_deadlocks_without_bypass_and_succeeds_with_bypass():
    # 1. Without bypass -> child is gated behind full parent budget and times out (deadlock!)
    ctrl_no_bypass = SessionAdmissionController(
        mode=AdmissionMode.SESSION_AWARE_NO_BYPASS,
        max_concurrency=2,
        kv_budget_tokens=4096,
        deadline_ms=60.0,
        allow_subagent_bypass=False,
    )
    await ctrl_no_bypass.acquire_slot_for_session(session_id="p1", est_tokens=4096)
    await ctrl_no_bypass.release_slot_async(session_id="p1", session_done=False)

    with pytest.raises(QueueDeadlineExpiredError):
        await ctrl_no_bypass.acquire_slot_for_session(
            session_id="p1-child",
            parent_session_id="p1",
            est_tokens=512,
        )
    assert ctrl_no_bypass.total_session_deadlock_timeouts == 1
    await ctrl_no_bypass.close_session("p1")
    assert ctrl_no_bypass.reserved_tokens == 0

    # 2. With bypass -> child enters immediately even while parent holds 100% of KV budget
    ctrl_bypass = SessionAdmissionController(
        mode=AdmissionMode.SESSION_AWARE,
        max_concurrency=2,
        kv_budget_tokens=4096,
        deadline_ms=60.0,
        allow_subagent_bypass=True,
    )
    await ctrl_bypass.acquire_slot_for_session(session_id="p1", est_tokens=4096)
    await ctrl_bypass.release_slot_async(session_id="p1", session_done=False)

    child_res = await ctrl_bypass.acquire_slot_for_session(
        session_id="p1-child",
        parent_session_id="p1",
        est_tokens=512,
    )
    assert child_res.admission_class == "SUBAGENT_BYPASS"
    assert ctrl_bypass.total_subagent_bypasses == 1
    assert ctrl_bypass.admitted_subagents == 1

    # Child completes -> only child closes, parent stays admitted
    await ctrl_bypass.release_slot_async(session_id="p1-child", session_done=True)
    assert ctrl_bypass.admitted_subagents == 0
    assert ctrl_bypass.admitted_sessions == 1

    # Parent finishes -> everything released cleanly
    await ctrl_bypass.close_session("p1")
    assert ctrl_bypass.admitted_sessions == 0
    assert ctrl_bypass.reserved_tokens == 0


@pytest.mark.asyncio
async def test_session_close_wakes_queued_new_session():
    ctrl = SessionAdmissionController(
        max_concurrency=2,
        kv_budget_tokens=4096,
        deadline_ms=1000.0,
    )
    await ctrl.acquire_slot_for_session(session_id="s1", est_tokens=4096)
    await ctrl.release_slot_async(session_id="s1", session_done=False)

    waiter = asyncio.create_task(ctrl.acquire_slot_for_session(session_id="s2", est_tokens=4096))
    await asyncio.sleep(0.03)
    assert ctrl.queued_requests == 1

    closed = await ctrl.close_session("s1")
    assert closed is True
    r2 = await asyncio.wait_for(waiter, timeout=1.0)
    assert r2.admission_class == "NEW_SESSION"
    assert ctrl.queued_requests == 0
    assert ctrl.admitted_sessions == 1
    await ctrl.release_slot_async(session_id="s2", session_done=True)
    assert ctrl.reserved_tokens == 0


@pytest.mark.asyncio
async def test_ttl_reaper_cleans_abandoned_session():
    ctrl = SessionAdmissionController(
        max_concurrency=2,
        kv_budget_tokens=4096,
        session_ttl_s=0.05,
        deadline_ms=200.0,
    )
    await ctrl.acquire_slot_for_session(session_id="abandoned", est_tokens=4096)
    await ctrl.release_slot_async(session_id="abandoned", session_done=False)
    await asyncio.sleep(0.07)

    res = await ctrl.acquire_slot_for_session(session_id="newcomer", est_tokens=4096)
    assert res.admission_class == "NEW_SESSION"
    assert ctrl.total_sessions_expired == 1
    await ctrl.release_slot_async(session_id="newcomer", session_done=True)
    assert ctrl.reserved_tokens == 0


@pytest.mark.asyncio
async def test_oversized_single_session_fails_fast():
    ctrl = SessionAdmissionController(kv_budget_tokens=2048, deadline_ms=5000.0)
    with pytest.raises(QueueCapacityExceededError):
        await ctrl.acquire_slot_for_session(session_id="huge", est_tokens=8192)
    assert ctrl.total_shed_capacity == 1
    assert ctrl.queued_requests == 0


@pytest.mark.asyncio
async def test_mixed_token_footprint_admits_multiple_short_sessions():
    ctrl = SessionAdmissionController(
        max_concurrency=4,
        kv_budget_tokens=4096,
        deadline_ms=100.0,
    )
    # Four 1024-token short sessions all fit in 4096 budget
    for i in range(4):
        await ctrl.acquire_slot_for_session(session_id=f"short-{i}", est_tokens=1024)
        await ctrl.release_slot_async(session_id=f"short-{i}", session_done=False)
    assert ctrl.admitted_sessions == 4
    assert ctrl.reserved_tokens == 4096

    # Fifth 1024-token session must wait and expire
    with pytest.raises(QueueDeadlineExpiredError):
        await ctrl.acquire_slot_for_session(session_id="short-4", est_tokens=1024)


@pytest.mark.asyncio
async def test_proxy_session_headers_usage_and_close():
    mock_app = _create_mock_agent_backend(chunk_delay_s=0.002)
    gw = create_gateway_app(
        backend_url="http://mock-vllm",
        admission_mode=AdmissionMode.SESSION_AWARE,
        max_concurrency=2,
        kv_budget_tokens=2048,
        deadline_ms=500.0,
    )
    gw.state.client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app),
        base_url="http://mock-vllm",
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw), base_url="http://gw") as client:
        # Turn 1: reserves 256 tokens, then backend usage reports 516 total tokens -> reservation updates
        r1 = await client.post(
            "/v1/chat/completions",
            headers={"X-Session-Id": "agent-1", "X-Est-Tokens": "256"},
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
        )
        assert r1.status_code == 200
        assert r1.headers["X-Aether-Admission-Class"] == "NEW_SESSION"
        assert gw.state.controller.reserved_tokens == 516  # 512 prompt + 4 completion from mock usage

        # Close via explicit endpoint
        close_resp = await client.post("/v1/sessions/agent-1/close")
        assert close_resp.status_code == 200
        assert close_resp.json()["closed"] is True
        assert gw.state.controller.reserved_tokens == 0

        stats = (await client.get("/aether/stats")).json()["controller"]
        assert stats["total_sessions_completed"] == 1
        assert stats["active_requests"] == 0


@pytest.mark.asyncio
async def test_agent_workload_replay_compares_bypass_vs_no_bypass():
    mock_app = _create_mock_agent_backend(chunk_delay_s=0.005)
    sessions = [
        AgentSessionSpec(
            session_id="parent-1",
            arrival_s=0.0,
            turns=2,
            est_tokens=4096,
            tool_pause_s=0.02,
            max_output_tokens=4,
            spawn_subagent_after_turn=1,
            subagent_est_tokens=512,
            prefix_seed_text="System context",
        )
    ]

    # Mode A: NO BYPASS -> deadlocks!
    gw_no_bypass = create_gateway_app(
        backend_url="http://mock-vllm",
        admission_mode=AdmissionMode.SESSION_AWARE_NO_BYPASS,
        max_concurrency=2,
        kv_budget_tokens=4096,
        deadline_ms=100.0,
    )
    gw_no_bypass.state.client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app),
        base_url="http://mock-vllm",
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_no_bypass), base_url="http://gw") as client:
        res_deadlock = await run_agent_workload_replay(
            client=client,
            sessions=sessions,
            model="mock",
            mode_label="session_aware_no_bypass",
        )
    assert res_deadlock.sessions_deadlocked == 1
    assert res_deadlock.sessions_completed == 0
    assert res_deadlock.requests_shed_429 == 1

    # Mode B: WITH BYPASS -> completes cleanly!
    gw_bypass = create_gateway_app(
        backend_url="http://mock-vllm",
        admission_mode=AdmissionMode.SESSION_AWARE,
        max_concurrency=2,
        kv_budget_tokens=4096,
        deadline_ms=100.0,
    )
    gw_bypass.state.client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app),
        base_url="http://mock-vllm",
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_bypass), base_url="http://gw") as client:
        res_ok = await run_agent_workload_replay(
            client=client,
            sessions=sessions,
            model="mock",
            mode_label="session_aware",
        )
    assert res_ok.sessions_deadlocked == 0
    assert res_ok.sessions_completed == 1
    assert res_ok.requests_shed_429 == 0
    assert res_ok.gateway_stats["total_subagent_bypasses"] == 1
    assert res_ok.gateway_stats["reserved_tokens"] == 0


def test_generate_agent_sessions_deterministic_and_prometheus_parser():
    s1 = generate_agent_sessions(num_sessions=6, seed=7, mixed_cohort=True)
    s2 = generate_agent_sessions(num_sessions=6, seed=7, mixed_cohort=True)
    assert s1 == s2
    assert len({s.est_tokens for s in s1}) == 2  # mixed short + long cohorts

    sample_metrics = """
    # HELP vllm:gpu_cache_usage_perc GPU KV-cache usage
    vllm:gpu_cache_usage_perc{engine="0"} 0.72
    vllm:gpu_prefix_cache_hit_rate 0.64
    vllm:num_preemptions_total 3
    vllm:num_requests_waiting 5
    """
    parsed = parse_vllm_prometheus_metrics(sample_metrics)
    assert parsed["gpu_cache_usage_perc"] == 0.72
    assert parsed["gpu_prefix_cache_hit_rate"] == 0.64
    assert parsed["num_preemptions_total"] == 3.0
    assert parsed["num_requests_waiting"] == 5.0
