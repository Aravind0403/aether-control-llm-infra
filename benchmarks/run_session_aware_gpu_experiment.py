#!/usr/bin/env python3
"""Real-GPU Paired Experiment: Session-Aware Admission Control on Stock vLLM.

Runs on host loopback directly alongside standalone vLLM (with --enable-prefix-caching).
Measures:
  1. Experiment 1 (4 paired modes x N seeds): uncapped vs fixed_request_cap vs
     session_aware_no_bypass (deadlock control) vs session_aware (subagent bypass).
  2. Experiment 2 (mixed session lengths): fixed session-count cap vs token-footprint
     budget across a short-context cohort and a long-context cohort.

Continuously polls vLLM /metrics (KV usage, prefix cache hit rate, preemptions)
and nvidia-smi (GPU util, memory, clock, power) during each trial.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "vllm-engine"))

from vllm_engine.gateway.admission import AdmissionMode
from vllm_engine.gateway.proxy import create_gateway_app
from vllm_engine.benchmarks.agent_workload import (
    AgentSessionSpec,
    generate_agent_sessions,
    run_agent_workload_replay,
)


def parse_all_vllm_metrics(text: str) -> Dict[str, float]:
    """Extracts vLLM KV, prefix-cache, and preemption metrics (v0.7+ naming)."""
    patterns = {
        "gpu_cache_usage_perc": r"vllm:gpu_cache_usage_perc(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
        "gpu_prefix_cache_hit_rate": r"vllm:gpu_prefix_cache_hit_rate(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
        "prefix_cache_hits_total": r"vllm:gpu_prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
        "prefix_cache_queries_total": r"vllm:gpu_prefix_cache_queries_total(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
        "num_preemptions_total": r"vllm:num_preemptions_total(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
        "num_requests_running": r"vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
        "num_requests_waiting": r"vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
        "prompt_tokens_total": r"vllm:prompt_tokens_total(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
        "generation_tokens_total": r"vllm:generation_tokens_total(?:\{[^}]*\})?\s+([0-9eE+\-.]+)",
    }
    out: Dict[str, float] = {}
    for k, pat in patterns.items():
        # Sum across any label variants if counter appears multiple times
        matches = re.findall(pat, text)
        if matches:
            try:
                out[k] = float(matches[0]) if ("perc" in k or "rate" in k) else sum(float(x) for x in matches)
            except ValueError:
                pass
    return out


def sample_nvidia_smi() -> Optional[Dict[str, Any]]:
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,clocks.sm,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) >= 7:
            return {
                "name": parts[0],
                "util_pct": float(parts[1]),
                "mem_used_mib": float(parts[2]),
                "mem_total_mib": float(parts[3]),
                "sm_clock_mhz": float(parts[4]),
                "power_w": float(parts[5]),
                "temp_c": float(parts[6]),
            }
    except Exception:
        pass
    return None


def make_isolated_sessions(
    base_sessions: List[AgentSessionSpec],
    tag: str,
    override_est_tokens: Optional[int] = None,
) -> List[AgentSessionSpec]:
    """Clones trace with unique prefix namespace so modes never share cached KV blocks."""
    cloned: List[AgentSessionSpec] = []
    for s in base_sessions:
        prefix = s.prefix_seed_text.replace(f"[session={s.session_id}]", f"[run={tag}|session={s.session_id}]")
        if prefix == s.prefix_seed_text:
            prefix = f"[run={tag}] {s.prefix_seed_text}"
        cloned.append(
            AgentSessionSpec(
                session_id=f"{tag}-{s.session_id}",
                arrival_s=s.arrival_s,
                turns=s.turns,
                est_tokens=(override_est_tokens if override_est_tokens is not None else s.est_tokens),
                tool_pause_s=s.tool_pause_s,
                max_output_tokens=s.max_output_tokens,
                spawn_subagent_after_turn=s.spawn_subagent_after_turn,
                subagent_est_tokens=(override_est_tokens if override_est_tokens is not None else s.subagent_est_tokens),
                subagent_turns=s.subagent_turns,
                prefix_seed_text=prefix,
            )
        )
    return cloned


async def run_one_trial(
    backend_url: str,
    model: str,
    mode_label: str,
    admission_mode: AdmissionMode,
    sessions: List[AgentSessionSpec],
    max_concurrency: int,
    max_queue: int,
    deadline_ms: float,
    kv_budget_tokens: int,
    default_session_tokens: int,
    session_ttl_s: float,
    port: int,
    request_timeout_s: float = 90.0,
    max_sessions: Optional[int] = None,
) -> Dict[str, Any]:
    app = create_gateway_app(
        backend_url=backend_url,
        admission_mode=admission_mode,
        max_concurrency=max_concurrency,
        max_queue=max_queue,
        deadline_ms=deadline_ms,
        kv_budget_tokens=kv_budget_tokens,
        default_session_tokens=default_session_tokens,
        session_ttl_s=session_ttl_s,
        timeout_s=request_timeout_s,
        max_sessions=max_sessions,
    )
    config = uvicorn.Config(app=app, host="127.0.0.1", port=port, log_level="error", access_log=False)
    server = uvicorn.Server(config)
    srv_task = asyncio.create_task(server.serve())

    base_url = f"http://127.0.0.1:{port}"
    async with httpx.AsyncClient() as hc:
        for _ in range(80):
            try:
                r = await hc.get(f"{base_url}/health", timeout=0.5)
                if r.status_code == 200:
                    break
            except Exception:
                pass
            await asyncio.sleep(0.05)

    # Background telemetry poller
    stop_event = asyncio.Event()
    vllm_samples: List[Dict[str, float]] = []
    gpu_samples: List[Dict[str, Any]] = []

    async def poll_telemetry() -> None:
        async with httpx.AsyncClient(timeout=2.0) as mc:
            while not stop_event.is_set():
                try:
                    resp = await mc.get(f"{backend_url.rstrip('/')}/metrics")
                    if resp.status_code == 200:
                        m = parse_all_vllm_metrics(resp.text)
                        if m:
                            vllm_samples.append(m)
                except Exception:
                    pass
                g = sample_nvidia_smi()
                if g:
                    gpu_samples.append(g)
                await asyncio.sleep(0.25)

    metrics_before: Dict[str, float] = {}
    async with httpx.AsyncClient(timeout=2.0) as mc:
        try:
            rb = await mc.get(f"{backend_url.rstrip('/')}/metrics")
            if rb.status_code == 200:
                metrics_before = parse_all_vllm_metrics(rb.text)
        except Exception:
            pass

    poll_task = asyncio.create_task(poll_telemetry())
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=request_timeout_s) as client:
            summary = await run_agent_workload_replay(
                client=client,
                sessions=sessions,
                model=model,
                mode_label=mode_label,
                vllm_metrics_url=None,  # we scrape richer v0.7 metrics directly
                request_timeout_s=request_timeout_s,
            )
    finally:
        stop_event.set()
        await poll_task
        server.should_exit = True
        await srv_task

    metrics_after: Dict[str, float] = {}
    async with httpx.AsyncClient(timeout=2.0) as mc:
        try:
            ra = await mc.get(f"{backend_url.rstrip('/')}/metrics")
            if ra.status_code == 200:
                metrics_after = parse_all_vllm_metrics(ra.text)
        except Exception:
            pass

    # Compute exact counter deltas & peak gauges
    delta_preemptions = metrics_after.get("num_preemptions_total", 0.0) - metrics_before.get("num_preemptions_total", 0.0)
    delta_prompt_tok = metrics_after.get("prompt_tokens_total", 0.0) - metrics_before.get("prompt_tokens_total", 0.0)
    delta_gen_tok = metrics_after.get("generation_tokens_total", 0.0) - metrics_before.get("generation_tokens_total", 0.0)
    delta_cache_hits = metrics_after.get("prefix_cache_hits_total", 0.0) - metrics_before.get("prefix_cache_hits_total", 0.0)
    delta_cache_queries = metrics_after.get("prefix_cache_queries_total", 0.0) - metrics_before.get("prefix_cache_queries_total", 0.0)
    computed_hit_rate = (delta_cache_hits / delta_cache_queries) if delta_cache_queries > 0 else None

    peak_kv_usage = max((s.get("gpu_cache_usage_perc", 0.0) for s in vllm_samples), default=0.0)
    peak_waiting = max((s.get("num_requests_waiting", 0.0) for s in vllm_samples), default=0.0)
    avg_hit_rate_gauge = (
        float(np.mean([s["gpu_prefix_cache_hit_rate"] for s in vllm_samples if "gpu_prefix_cache_hit_rate" in s]))
        if any("gpu_prefix_cache_hit_rate" in s for s in vllm_samples)
        else None
    )
    peak_mem_mib = max((g["mem_used_mib"] for g in gpu_samples), default=0.0)
    avg_sm_clock = float(np.mean([g["sm_clock_mhz"] for g in gpu_samples])) if gpu_samples else 0.0
    avg_power_w = float(np.mean([g["power_w"] for g in gpu_samples])) if gpu_samples else 0.0

    result = summary.to_dict()
    result["vllm_delta"] = {
        "preemptions": delta_preemptions,
        "prompt_tokens": delta_prompt_tok,
        "generation_tokens": delta_gen_tok,
        "prefix_cache_hits": delta_cache_hits,
        "prefix_cache_queries": delta_cache_queries,
        "prefix_cache_hit_rate_computed": computed_hit_rate,
        "prefix_cache_hit_rate_gauge_mean": avg_hit_rate_gauge,
        "peak_gpu_cache_usage_perc": peak_kv_usage,
        "peak_num_requests_waiting": peak_waiting,
        "num_telemetry_samples": len(vllm_samples),
    }
    result["gpu_telemetry"] = {
        "peak_mem_mib": peak_mem_mib,
        "avg_sm_clock_mhz": round(avg_sm_clock, 1),
        "avg_power_w": round(avg_power_w, 1),
        "num_samples": len(gpu_samples),
    }
    # Drain briefly between modes so vLLM settles
    await asyncio.sleep(2.5)
    return result


async def warmup_vllm(backend_url: str, model: str) -> None:
    print("Running warmup requests against vLLM...")
    async with httpx.AsyncClient(base_url=backend_url, timeout=60.0) as hc:
        for i in range(4):
            r = await hc.post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": f"Warmup query {i}: explain KV caching briefly."}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                },
            )
            r.raise_for_status()
    print("Warmup complete.")


def print_row(tag: str, r: Dict[str, Any]) -> None:
    vd = r["vllm_delta"]
    hr = vd["prefix_cache_hit_rate_computed"]
    if hr is None:
        hr = vd["prefix_cache_hit_rate_gauge_mean"]
    hr_str = f"{hr*100:.1f}%" if hr is not None else "n/a"
    print(
        f"  [{tag:28s}] done={r['sessions_completed']:2d}/{r['sessions_offered']:2d} "
        f"dlk={r['sessions_deadlocked']:2d} shed={r['requests_shed_429']:2d} "
        f"t1_p50={r['turn1_ttft_p50_ms']:7.1f}ms t1_p99={r['turn1_ttft_p99_ms']:7.1f}ms "
        f"res_p50={r['resumed_ttft_p50_ms']:6.1f}ms peak_kv={vd['peak_gpu_cache_usage_perc']*100:5.1f}% "
        f"hit={hr_str:>6s} preempt={int(vd['preemptions']):2d} dur={r['total_duration_s']:5.1f}s"
    )


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--kv-pool-tokens", type=int, default=32768, help="Actual vLLM GPU KV-cache token capacity")
    parser.add_argument("--kv-budget-tokens", type=int, default=24576, help="Gateway session KV budget tokens")
    parser.add_argument("--seeds", default="101,102")
    parser.add_argument("--deadline-ms", type=float, default=6000.0)
    parser.add_argument("--output", default="session_aware_gpu_experiment.json")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    await warmup_vllm(args.backend, args.model)

    # Probe exact metric names exposed by this vLLM build
    async with httpx.AsyncClient(timeout=5.0) as hc:
        m_text = (await hc.get(f"{args.backend.rstrip('/')}/metrics")).text
    metric_keys = sorted(set(re.findall(r"^(vllm:[a-zA-Z0-9_]+)", m_text, re.M)))
    gpu_info = sample_nvidia_smi()

    report: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": args.backend,
        "model": args.model,
        "gpu_info": gpu_info,
        "kv_pool_tokens": args.kv_pool_tokens,
        "kv_budget_tokens": args.kv_budget_tokens,
        "deadline_ms": args.deadline_ms,
        "seeds": seeds,
        "vllm_metric_names": metric_keys,
        "experiment_1_deadlock_and_admission": [],
        "experiment_2_fixed_cap_vs_token_footprint": [],
    }

    # --- Experiment 1: 4 modes x seeds (tight KV pool, mixed sessions + blocking subagents) ---
    print("\n=== Experiment 1: Uncapped vs Fixed Cap vs No-Bypass (Deadlock) vs Session-Aware ===")
    exp1_modes = [
        ("uncapped", AdmissionMode.PASSTHROUGH, 64, 64, args.deadline_ms, args.kv_budget_tokens),
        ("fixed_request_cap_4", AdmissionMode.STATIC_CONCURRENCY, 4, 0, args.deadline_ms, args.kv_budget_tokens),
        ("session_aware_no_bypass", AdmissionMode.SESSION_AWARE_NO_BYPASS, 8, 64, args.deadline_ms, args.kv_budget_tokens),
        ("session_aware", AdmissionMode.SESSION_AWARE, 8, 64, args.deadline_ms, args.kv_budget_tokens),
    ]
    base_port = 8100
    for seed in seeds:
        base_sessions = generate_agent_sessions(
            num_sessions=16,
            arrival_rate_rps=4.0,
            seed=seed,
            turns=4,
            tool_pause_s=1.0,
            short_tokens=2048,
            long_tokens=5120,
            mixed_cohort=True,
            subagent_fraction=0.6,
            max_output_tokens=32,
        )
        print(f"\nSeed {seed}: {len(base_sessions)} sessions (subagents={sum(1 for s in base_sessions if s.spawn_subagent_after_turn)})")
        for idx, (label, mode, max_c, max_q, dl_ms, kv_b) in enumerate(exp1_modes):
            tag = f"e1-s{seed}-{label}"
            sess = make_isolated_sessions(base_sessions, tag)
            res = await run_one_trial(
                backend_url=args.backend,
                model=args.model,
                mode_label=label,
                admission_mode=mode,
                sessions=sess,
                max_concurrency=max_c,
                max_queue=max_q,
                deadline_ms=dl_ms,
                kv_budget_tokens=kv_b,
                default_session_tokens=2048,
                session_ttl_s=60.0,
                port=base_port + idx,
            )
            res["seed"] = seed
            report["experiment_1_deadlock_and_admission"].append(res)
            print_row(f"s{seed}:{label}", res)

    # --- Experiment 2: Fixed Session Cap (count=6) vs Token-Footprint Budget on Short vs Long ---
    print("\n=== Experiment 2: Fixed Session Cap (count=6) vs Token-Footprint Budget ===")
    cohorts = [
        ("short_1536", 16, 1536, 1536, 0.8),
        ("long_5600", 10, 5600, 5600, 0.8),
    ]
    for cname, n_sess, s_tok, l_tok, pause_s in cohorts:
        base_sessions = generate_agent_sessions(
            num_sessions=n_sess,
            arrival_rate_rps=5.0,
            seed=202,
            turns=4,
            tool_pause_s=pause_s,
            short_tokens=s_tok,
            long_tokens=l_tok,
            mixed_cohort=False,
            subagent_fraction=0.0,
            max_output_tokens=32,
        )
        # 2A: Uncapped control
        t_unc = make_isolated_sessions(base_sessions, f"e2-{cname}-uncapped")
        r_unc = await run_one_trial(
            backend_url=args.backend,
            model=args.model,
            mode_label=f"{cname}:uncapped",
            admission_mode=AdmissionMode.PASSTHROUGH,
            sessions=t_unc,
            max_concurrency=64,
            max_queue=64,
            deadline_ms=15000.0,
            kv_budget_tokens=args.kv_budget_tokens,
            default_session_tokens=s_tok,
            session_ttl_s=60.0,
            port=8120,
        )
        r_unc["cohort"] = cname
        r_unc["policy"] = "uncapped"
        report["experiment_2_fixed_cap_vs_token_footprint"].append(r_unc)
        print_row(f"{cname}:uncapped", r_unc)

        # 2B: Fixed session-count cap = 6 (real count-based session cap, ignoring token budget)
        t_fix = make_isolated_sessions(base_sessions, f"e2-{cname}-fixed6")
        r_fix = await run_one_trial(
            backend_url=args.backend,
            model=args.model,
            mode_label=f"{cname}:fixed_session_cap_6",
            admission_mode=AdmissionMode.SESSION_AWARE,
            sessions=t_fix,
            max_concurrency=8,
            max_queue=64,
            deadline_ms=45000.0,
            kv_budget_tokens=args.kv_budget_tokens,
            default_session_tokens=s_tok,
            session_ttl_s=60.0,
            port=8121,
            max_sessions=6,
        )
        r_fix["cohort"] = cname
        r_fix["policy"] = "fixed_session_cap_6"
        report["experiment_2_fixed_cap_vs_token_footprint"].append(r_fix)
        print_row(f"{cname}:fixed_cap_6", r_fix)

        # 2C: Token-footprint budget (same kv_budget_tokens for both cohorts!)
        t_tok = make_isolated_sessions(base_sessions, f"e2-{cname}-footprint")
        r_tok = await run_one_trial(
            backend_url=args.backend,
            model=args.model,
            mode_label=f"{cname}:token_footprint",
            admission_mode=AdmissionMode.SESSION_AWARE,
            sessions=t_tok,
            max_concurrency=8,
            max_queue=64,
            deadline_ms=45000.0,
            kv_budget_tokens=args.kv_budget_tokens,
            default_session_tokens=s_tok,
            session_ttl_s=60.0,
            port=8122,
        )
        r_tok["cohort"] = cname
        r_tok["policy"] = "token_footprint"
        report["experiment_2_fixed_cap_vs_token_footprint"].append(r_tok)
        print_row(f"{cname}:token_footprint", r_tok)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full JSON report to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
