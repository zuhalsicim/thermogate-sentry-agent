---
title: "Our Thermal Engineering Agent Shipped 14 Overheating Heatsinks with Zero Exceptions (and Burned 68,534 Tokens Retrying). Sentry Agent Tracing Caught Both."
published: false
description: "How instrumenting a physics-surrogate engineering agent with sentry-sdk 3.1.0 StreamedSpans exposed a silent INT8 Kelvin quantization drift and an 89.4% context-snowball loop."
tags: devchallenge, sentrychallenge, ai, python
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry).*

## What Happens When an AI Agent's Tool Lies Politely?

Most AI agent observability demos focus on loud failures: HTTP `500`s, malformed tool JSON, or rate-limit crashes.

In scientific and hardware engineering agents, the scariest failures **never raise an exception**.

I built **`ThermoGate`**, an autonomous electronics-cooling design agent that configures copper micro-channel heatsinks (`fin_count`, `channel_width_mm`, `inlet_velocity_mps`) for high-heat-flux chips (`95 W – 265 W`). For every task, the agent must satisfy two coupled physical constraints:
1. Peak junction/baseplate temperature $T_{\max} \le T_{\text{limit}}$ (typically $345\text{–}365\text{ K}$), and
2. Channel hydraulic pressure drop $\Delta P \le \Delta P_{\text{budget}}$.

To avoid running a full 2D Finite-Volume Method (`fvm_verify_exact_physics`) PDE solve on every exploratory step, `v0.1.0` gave the agent a fast **INT8 quantized thermal surrogate** (`surrogate_predict_thermal_int8`).

Every HTTP status was `200 OK`. Every tool response passed Pydantic/JSON schema validation. Unit tests were green.

Yet when we instrumented `ThermoGate` with **Sentry Agent Tracing (`sentry-sdk` 3.1.0)** across a paired benchmark of **40 thermal engineering tasks**, the traces immediately exposed a double disaster:
1. **Silent Unsafe Hardware Escapes:** On **14 out of 40 tasks (`35.0%`)**, `v0.1.0` confidently signed off on heatsinks that **overheated past $T_{\text{limit}}$ by up to $8\text{ K}$** under an exact Finite-Volume audit.
2. **A `31.7×` Context-Snowball Token Explosion:** On tasks where a late exact-FVM spot-check *did* run (like `THERM-028`), input tokens exploded from **`2,163` tokens to `68,534` tokens** in a single conversation (`21,480.4` mean tokens/task across the benchmark!).

---

## Instrumenting with `sentry-sdk` 3.1.0 Streaming GenAI Spans

Because `sentry-sdk` 3.1.0 uses the v3 OpenTelemetry-aligned **`StreamedSpan`** pipeline (`before_send_span` + `attributes={"sentry.op": ...}`), we wired four semantic span types across the agent loop and attached **domain-specific physical invariant attributes** right alongside token counts:

- **`gen_ai.invoke_agent`** (`invoke_agent ThermoGate-*`) grouped via `sentry_sdk.ai.set_conversation_id(conv_id)`
- **`gen_ai.chat`** capturing `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.request.model`, and `agent.step_index`
- **`gen_ai.execute_tool`** capturing `gen_ai.tool.name`, `gen_ai.tool.input`, `gen_ai.tool.output`, `agent.payload_tokens_added`, and **`physics.energy_residual_pct`**
- **`gen_ai.evaluate`** (`evaluate physics_invariant_gate` in `v0.2.0`) tracking zero-token conservation & guardband checks

```python
import sentry_sdk
import sentry_sdk.ai
from sentry_sdk import consts
from sentry_sdk.consts import SPANDATA

sentry_sdk.init(
    dsn=os.environ["SENTRY_DSN"],
    traces_sample_rate=1.0,
    release="thermogate-agent@0.2.0-verify-before-spend",
    data_collection={"gen_ai": {"inputs": True, "outputs": True}},
)

with sentry_sdk.new_scope() as scope:
    sentry_sdk.ai.set_conversation_id(conv_id)
    with sentry_sdk.start_span(
        name=f"invoke_agent {agent_name}",
        attributes={
            "sentry.op": consts.OP.GEN_AI_INVOKE_AGENT,
            SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
            SPANDATA.GEN_AI_AGENT_NAME: agent_name,
            SPANDATA.GEN_AI_CONVERSATION_ID: conv_id,
        },
    ) as agent_span:
        # Child spans: gen_ai.chat -> gen_ai.execute_tool -> gen_ai.evaluate
        ...
```

![Sentry AI Agents Overview Dashboard](https://raw.githubusercontent.com/zuhalsicim/thermogate-sentry-agent/main/artifacts/sentry_ai_agents_dashboard.png)

![Sentry Agent Activity Timeline showing step-by-step context snowball](https://raw.githubusercontent.com/zuhalsicim/thermogate-sentry-agent/main/artifacts/sentry_ai_spans_waterfall.png)

---

## What the Sentry Traces Revealed

Opening `THERM-028` inside Sentry's **AI Spans Waterfall** made two coupled root causes jump off the screen within 30 seconds:

### Bug #1: Quantizing Absolute Kelvin Instead of $\Delta T = T - T_{\text{amb}}$
Look at `physics.energy_residual_pct` on our `execute_tool surrogate_predict_thermal_int8` spans in `v0.1.0`: **`14.2%` to `18.6%` steady-state energy imbalance!**

Why? `v0.1.0` quantized raw absolute Kelvin temperatures $[0\text{ K}, 508\text{ K}]$ into signed INT8 (`[-128, 127]`), burning integer dynamic range on the $298\text{ K}$ ambient offset (`2.0 K` bucket width!) and smoothing away localized high-Biot hotspot peaks (`hotspot_asymmetry = 0.88`). Whenever the agent skipped an exact FVM check, it trusted an INT8 surrogate that under-predicted $T_{\max}$ by $5\text{–}8\text{ K}$ — silently shipping unsafe designs.

### Bug #2: The `68,534`-Token "Disagreement Spiral"
On `THERM-028`, the INT8 surrogate told the LLM at Step 1 that `T_max` was safe. At Step 2, the agent ran a late `fvm_verify_exact_physics` check—which **rejected** the design!

Look at what happened across `gen_ai.chat` steps 1 → 8 in the Sentry trace:
- Each `execute_tool` call returned the **entire raw $24 \times 24$ temperature and flux grid in JSON** (`agent.payload_tokens_added ≈ 3,100 tokens` per call!).
- Because the tool response didn't expose `conservation_residual_pct` or quarantine the poisoned surrogate, the LLM went right back to calling the broken INT8 surrogate with tiny `+0.18 m/s` velocity nudges while re-ingesting every prior $24 \times 24$ float matrix on every single turn:
  - Step 1 `gen_ai.chat`: `342` input tokens
  - Step 3 `gen_ai.chat`: `6,580` input tokens
  - Step 6 `gen_ai.chat`: `15,940` input tokens
  - Step 8 `gen_ai.chat`: `22,310` input tokens (**`68,534` cumulative tokens** on a single heatsink!)

---

## How We Fixed It (`v0.2.0-verify-before-spend`)

Guided directly by the Sentry trace attributes, we made three surgical changes:

1. **$\Delta T = T - T_{\text{amb}}$ INT8 Quantization (`5×` Finer Resolution):** Instead of quantizing $0\text{–}508\text{ K}$, `predict_delta_temp_int8_surrogate` quantizes only temperature rise $\Delta T \in [0, 102\text{ K}]$ (`0.40 K` step) with Biot-aware copper spreading factors.
2. **Zero-Token Deterministic `gen_ai.evaluate` Physics Invariant Gate:** Before *any* surrogate output is allowed back into the LLM context, `check_physics_invariants` runs in **`0.18 ms` and `0` LLM tokens**. If steady-state energy conservation residual exceeds `1.5%`, $T_{\min} < T_{\text{amb}}$, or $|T_{\text{limit}} - T_{\max}| \le 2.5\text{ K}$ (safety boundary guardband), the harness **deterministically falls back to `fvm_verify_exact_physics` inside the tool boundary** and requires final FVM sign-off before completion.
3. **Compact 45-Token Violation Summaries:** Replaced raw $24 \times 24$ JSON float dumps in LLM context with structured scalar margins (`t_max_K`, `dP_Pa`, `thermal_margin_K`, `pressure_margin_Pa`, `energy_residual_pct`, `violations`), while keeping full metrics on Sentry span attributes for observability.

---

## Paired Before / After Results (40 Engineering Tasks)

We evaluated `v0.1.0` (`340` streamed spans) vs `v0.2.0` (`465` streamed spans including `gen_ai.evaluate` gates) on the exact same 40 thermal tasks and ran an exact two-sided binomial sign test:

| Metric (40 Paired Tasks) | `v0.1.0` (Naive INT8) | `v0.2.0` (Physics-Gated) | Delta |
|---|---:|---:|---:|
| **Ground-Truth Safe Rate** | `65.0%` (26/40) | **`100.0%` (40/40)** | **`+35.0%`** |
| **Silent Unsafe Thermal Escapes** | `14 / 40` | **`0 / 40`** | **`-100%`** |
| **Mean Total Tokens / Task** | `21,480.4` | **`2,285.4`** | **`-89.36%`** |
| **Mean Cost / Task** | `$0.02779` | **`$0.00362`** | **`-86.96%`** |
| **Mean Agent Latency / Task** | `1,141.2 ms` | **`630.8 ms`** | **`1.81× faster`** |
| **Showcase Task (`THERM-028`) Tokens** | `68,534` | **`2,163`** | **`31.7× lower`** |
| **Paired Sign Test ($p$-value)** | `0` wins | **`40` wins** | **`p = 1.82 × 10⁻¹²`** |

### Key Takeaway
Standard error monitoring never fires when a quantized model or numerical tool returns plausible-looking numbers with `200 OK`. Attaching **domain invariant residuals** (`physics.energy_residual_pct`) and **per-tool context growth** (`agent.payload_tokens_added`) directly onto Sentry `gen_ai.execute_tool` and `gen_ai.evaluate` spans turns invisible scientific hallucinations into deterministic engineering fixes.

**Source Code & Reproducible 40-Task Benchmark:** https://github.com/zuhalsicim/thermogate-sentry-agent
