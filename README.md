# ThermoGate-Agent — Sentry Agent Tracing Challenge (`#sentrychallenge`)

Catching a **silent INT8 physics-surrogate quantization bug** (`14/40` unsafe thermal designs shipped with `0` Python exceptions!) and an **89.4% context-snowball token explosion** (`68,534` tokens → `2,163` tokens on `THERM-028`) using **`sentry-sdk` 3.1.0 Streaming GenAI Spans**.

![Sentry AI Agents Overview](artifacts/sentry_ai_agents_dashboard.png)
![Sentry AI Agent Activity Waterfall](artifacts/sentry_ai_spans_waterfall.png)

## Verified 40-Task Paired Benchmark Results

| Metric (40 Paired Chip-Cooling Tasks) | `v0.1.0-naive-int8` (Before) | `v0.2.0-verify-before-spend` (After) | Improvement |
|---|---:|---:|---:|
| **Verified Safe Designs (Exact 2D FVM Truth)** | `65.0%` (26/40) | **`100.0%` (40/40)** | **`+35.0 pts`** |
| **Silent Unsafe Thermal Escapes (`T_max > T_limit`)** | `14 / 40` (`35.0%`) | **`0 / 40` (`0.0%`)** | **`100% eliminated`** |
| **Mean Tokens / Task** | `21,480.4` | **`2,285.4`** | **`-89.36%`** |
| **Worst-Case Task (`THERM-028`) Tokens** | `68,534` | **`2,163`** | **`31.7× reduction`** |
| **Mean LLM Cost / Task** | `$0.02779` | **`$0.00362`** | **`-86.96%`** |
| **Mean End-to-End Latency / Task** | `1,141.2 ms` | **`630.8 ms`** | **`1.81× faster`** |
| **Exact Two-Sided Binomial Sign Test** | `0` paired wins | **`40` paired wins** | **`p = 1.82e-12`** |

## Quickstart (3 Commands to Reproduce & Populate Your Live Sentry Dashboard)

```powershell
# 1. Run unit tests (verifies FVM conservation, INT8 drift, and sentry-sdk 3.1.0 StreamedSpans)
python -m unittest -v test_thermogate.py

# 2. Run offline 40-task paired benchmark + generate SVG charts in artifacts/
python run_benchmark.py --tasks 40

# 3. Ship all 80 real GenAI agent conversations (805 streamed spans!) to your Sentry DSN:
python run_benchmark.py --dsn "https://YOUR_PUBLIC_KEY@oXXXX.ingest.sentry.io/YYYY" --tasks 40
```

*(Optional: set `$env:GEMINI_API_KEY="..."; $env:THERMOGATE_LIVE_LLM="1"` to also include live Gemini 2.5 Flash reasoning calls inside every `gen_ai.chat` span.)*

## Native `sentry-sdk` 3.1.0 GenAI Span Hierarchy Used
- `sentry.op = "gen_ai.invoke_agent"` (`invoke_agent ThermoGate-PhysicsGated`) + `sentry_sdk.ai.set_conversation_id(...)`
- `sentry.op = "gen_ai.chat"` (`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.request.model`, `gen_ai.response.text`)
- `sentry.op = "gen_ai.execute_tool"` (`surrogate_predict_thermal_int8` & `fvm_verify_exact_physics` with custom `physics.energy_residual_pct`, `physics.t_max_kelvin`, `agent.payload_tokens_added`)
- `sentry.op = "gen_ai.evaluate"` (`evaluate physics_invariant_gate` — zero-token conservation & boundary guardband verifier!)
