# Session-Aware KV-Footprint Admission Control — Real RTX 4090 Report

**Execution Date**: 2026-12-24  
**Hardware**: 1x NVIDIA GeForce RTX 4090 (24 GB VRAM)  
**NVIDIA Driver**: `580.178.04`  
**Serving Engine**: Standalone `vllm/vllm-openai:v0.7.2` (host loopback, no SSH tunnel latency in timings)  
**Model**: `Qwen/Qwen2.5-1.5B-Instruct` (`bfloat16`, `--enforce-eager`, `--max-model-len 8192`, `--block-size 16`, `--enable-prefix-caching`)  
**KV Pool**: `--num-gpu-blocks-override 2048` (**32,768 exact GPU KV tokens**; default CPU swap pool: 9,362 blocks)  
**Gateway Budget**: `kv_budget_tokens = 24,576` (75% of GPU KV pool)  
**Vast.ai Instance**: `67778055` (`$0.3513/hr`, `$0.06` total spend; **destroyed, 0 active instances**, remaining credit `$4.40`)  
**Raw Artifacts**:
- [`session_aware_gpu_experiment.json`](session_aware_gpu_experiment.json) (Experiments 1 & 2)
- [`session_aware_deadlock_and_pressure.json`](session_aware_deadlock_and_pressure.json) (Experiments 3 & 4)

---

## Scope & Honest Boundary

This experiment evaluates **gateway-layer session-aware admission control** in front of **stock vLLM `v0.7.2`** (zero engine fork):
- **Tested:** Tracking estimated live KV-token footprints across tool pauses (`X-Session-Id`, `X-Est-Tokens`, updated from observed `usage.total_tokens`), prioritizing continuing turns, letting blocking subagents bypass the gate (`X-Parent-Session-Id`), explicit close (`X-Session-Done` / `POST /v1/sessions/{id}/close`), and TTL reaping.
- **Not claimed:** The gateway does **not** override or pin blocks inside vLLM's internal LRU eviction manager. It controls *admission pressure*, not engine-side eviction order.

---

## 1. Key Findings (Wins & Costs Together)

1. **Parent-waiting-on-child deadlock is real — and subagent bypass fixes it (Exp 3):**
   When 4 parents reserved `6,144` tokens each (`24,576 / 24,576` = 100% of budget) and blocked waiting on a subagent (`deadline_ms=3000`):
   - `session_aware_no_bypass`: **0 / 4 completed**, **4 / 4 deadlocked** (`total_session_deadlock_timeouts=4`, 4 HTTP 429 sheds, `3.7 s`).
   - `session_aware` (bypass enabled): **4 / 4 completed**, **0 / 4 deadlocked**, 4 bypasses, **0 sheds**, `1.3 s`, `0` tokens leaked at end.
2. **Continuing-turn TTFT improves up to 9× under heavy KV pressure — at a large turn-1 wait & makespan cost (Exp 4):**
   On 20 mixed multi-turn sessions (`2,560`/`6,144` tokens, 4 turns, `1.5 s` tool pause):
   - `uncapped`: `20/20` done, `peak_kv = 98.8%`, `resumed_ttft P50 = 288.1 ms` (P99 `919.7 ms`), `turn1_ttft P50 = 181.3 ms`, makespan **`12.8 s`**.
   - `fixed_request_cap_4`: **only `8/20` done** (`12` HTTP 429 sheds — blind to paused sessions), `peak_kv = 55.0%`, `resumed_ttft P50 = 30.7 ms`, makespan `9.1 s`.
   - `session_aware`: **`20/20` done**, `0` sheds, `peak_kv = 70.1%`, **`resumed_ttft P50 = 32.1 ms` (9.0× lower vs. uncapped)**, P99 `386.0 ms` — **at the honest cost of `turn1_ttft P50 = 5,274.7 ms` (P99 `16,363.1 ms`) and makespan `25.7 s` (2.0× slower total completion)**.
3. **Token-footprint admission beats a fixed session-count cap across differing context sizes (Exp 2):**
   Holding the same policy across short (`1,536` tok) and long (`5,600` tok) cohorts:
   - **Short cohort (16 sessions):** `fixed_session_cap_6` left **74.5% of KV cache idle** (`peak_kv = 25.5%`), inflated `turn1_ttft P50` from **`48.4 → 2,466.7 ms` (51× worse)**, and slowed makespan from `7.8 → 12.5 s`. `token_footprint` (`24,576` tok) **matched uncapped speed** (`turn1_ttft P50 = 48.5 ms`, `7.8 s`, `peak_kv = 35.4%`).
   - **Long cohort (10 sessions):** `fixed_session_cap_6` hit `peak_kv = 87.9%` (`resumed_ttft P50 = 83.6 ms`, `turn1_ttft P99 = 3,708.9 ms`). `token_footprint` kept `peak_kv = 70.4%` and cut `resumed_ttft P50` to **`42.7 ms`** (7.9× lower vs. uncapped's `338.2 ms`), trading off `turn1_ttft P50 = 3,081.1 ms` (P99 `6,873.4 ms`) and `12.8 s` makespan (vs. `8.7 s` uncapped).

---

## 2. Full Results Tables

### Experiment 1 — Mixed Multi-Turn Sessions + Blocking Subagents (`16` sessions, `2,048`/`5,120` tok, `4` turns, `1.0 s` pause, `deadline_ms=6000`)

| Seed | Mode | Completed | Deadlocked | Shed (429) | Bypasses | Turn-1 TTFT P50 / P99 (ms) | Resumed TTFT P50 / P99 (ms) | Peak KV (%) | Duration (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 101 | `uncapped` | 16 / 16 | 0 | 0 | 0 | 63.3 / 167.5 | 138.0 / 675.3 | 95.3% | 9.8 |
| 101 | `fixed_request_cap_4` | 9 / 16 | 0 | 7 | 0 | 68.1 / 174.2 | 34.8 / 54.2 | 37.9% | 8.5 |
| 101 | `session_aware_no_bypass` | 16 / 16 | 0 | 0 | 0 | 2,137.2 / 5,177.1 | 31.0 / 113.8 | 53.4% | 13.9 |
| 101 | `session_aware` | 15 / 16 | 0 | 1* | 6 | 2,255.5 / 3,039.3 | 33.4 / 102.1 | 72.2% | 10.6 |
| 102 | `uncapped` | 16 / 16 | 0 | 0 | 0 | 138.1 / 520.3 | 220.9 / 666.4 | 97.2% | 9.5 |
| 102 | `fixed_request_cap_4` | 8 / 16 | 0 | 8 | 0 | 63.5 / 145.0 | 37.1 / 171.8 | 45.4% | 7.5 |
| 102 | `session_aware_no_bypass` | 15 / 16 | 0 | 1* | 0 | 3,287.5 / 3,838.1 | 29.3 / 98.7 | 63.5% | 11.1 |
| 102 | `session_aware` | 15 / 16 | 0 | 1* | 6 | 3,021.8 / 3,671.2 | 29.1 / 69.3 | 50.6% | 10.8 |

*\*In Experiment 1, the 1 shed in `session_aware` (both seeds) and `session_aware_no_bypass` (seed 102) was a **new root session** exceeding the `6,000 ms` queue deadline (`total_shed_deadline = 1`, `total_session_deadlock_timeouts = 0`). With a 6 s deadline and ~1–3 s parent lifetimes, queued children drained in time before timing out — motivating Experiment 3 below.*

### Experiment 2 — Fixed Session Cap (`6`) vs. Token-Footprint Budget (`24,576` tok)

| Cohort | Policy | Completed | Turn-1 TTFT P50 / P99 (ms) | Resumed TTFT P50 / P99 (ms) | Peak KV (%) | Duration (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `short_1536` (16 sess) | `uncapped` | 16 / 16 | 48.4 / 65.1 | 29.2 / 51.0 | 39.9% | 7.8 |
| `short_1536` (16 sess) | `fixed_session_cap_6` | 16 / 16 | 2,466.7 / 5,430.3 | 30.7 / 54.3 | 25.5% | 12.5 |
| `short_1536` (16 sess) | `token_footprint` | 16 / 16 | 48.5 / 167.8 | 26.8 / 64.9 | 35.4% | 7.8 |
| `long_5600` (10 sess) | `uncapped` | 10 / 10 | 194.4 / 875.9 | 338.2 / 822.9 | 87.5% | 8.7 |
| `long_5600` (10 sess) | `fixed_session_cap_6` | 10 / 10 | 239.5 / 3,708.9 | 83.6 / 146.2 | 87.9% | 9.9 |
| `long_5600` (10 sess) | `token_footprint` | 10 / 10 | 3,081.1 / 6,873.4 | 42.7 / 82.4 | 70.4% | 12.8 |

### Experiment 3 — Exact Parent-Waiting-on-Child Deadlock Proof (`4` parents × `6,144` = `24,576` budget, `deadline_ms=3000`)

| Mode | Completed | Deadlocked | Shed (429) | `dlk_timeouts` | Bypasses | Resumed TTFT P50 (ms) | Reserved Tokens End | Duration (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_bypass` | **0 / 4** | **4 / 4** | 4 | **4** | 0 | — | 0 | 3.7 |
| `with_bypass` | **4 / 4** | **0 / 4** | 0 | **0** | **4** | 41.7 | 0 | 1.3 |

### Experiment 4 — Heavy KV Pressure (`20` mixed sessions, `2,560`/`6,144` tok, `4` turns, `1.5 s` pause)

| Mode | Completed | Shed (429) | Bypasses | Turn-1 TTFT P50 / P99 (ms) | Turn-1 Queue Wait P99 (ms) | Resumed TTFT P50 / P99 (ms) | Peak KV (%) | Duration (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uncapped` | 20 / 20 | 0 | 0 | 181.3 / 1,073.3 | 0.0 | 288.1 / 919.7 | 98.8% | 12.8 |
| `fixed_request_cap_4` | 8 / 20 | 12 | 0 | 162.4 / 215.6 | 0.0 | 30.7 / 144.2 | 55.0% | 9.1 |
| `session_aware` | 20 / 20 | 0 | 10 | 5,274.7 / 16,363.1 | 16,209.7 | 32.1 / 386.0 | 70.1% | 25.7 |

---

## 3. Measurement Caveats & Open Follow-Ups

1. **`vllm:gpu_prefix_cache_hit_rate` is a rolling window gauge, not a per-trial counter.** In `vllm:v0.7.2`, Prometheus exposes `gpu_prefix_cache_hit_rate` without separate `hits_total` / `queries_total` counters, so `s101:uncapped` (`19.5%`) reflected a cold rolling window while subsequent trials inherited a warm window (`~48–58%`). Future runs should restart vLLM or isolate per-mode hit rates by parsing per-window engine logs directly.
2. **Zero preemptions (`num_preemptions_total = 0`) across all trials.** Even when `peak_gpu_cache_usage_perc` hit `98.8%`, vLLM stayed below sustained preemption/swap thrashing over these short 10–25 s bursts (with default `9,362` CPU swap blocks available). A longer multi-minute run with `--swap-space 0` or `Qwen2.5-7B-Instruct` would directly induce preemptions and isolate prefix-eviction recovery cost.
3. **Why `session_aware` doubled makespan (`25.7 s` vs. `12.8 s`) in Exp 4.** Conservative upfront reservation (`X-Est-Tokens`) plus holding KV budget during `1.5 s` tool pauses limits session concurrency even when the GPU itself has idle compute between turns — the exact single-GPU analog of Arbor II's throughput-vs-wait trade-off.
4. **Prompt token calibration.** `_make_prefix_text` was calibrated empirically against the `Qwen/Qwen2.5-1.5B-Instruct` tokenizer (`~1.177` tokens/word) prior to running.
