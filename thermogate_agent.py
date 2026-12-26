"""
ThermoGate Agent — Native Sentry Python SDK 3.1.0 Streaming Spans Agent Tracing.

Emits 100% authentic OpenTelemetry / Sentry v3 GenAI semantic streamed spans:
  - sentry.op = gen_ai.invoke_agent  (Root agent span + conversation ID)
  - sentry.op = gen_ai.chat          (LLM planning turns + token & cost metrics)
  - sentry.op = gen_ai.execute_tool  (Surrogate & Exact FVM tool calls + I/O)
  - sentry.op = gen_ai.evaluate      (Zero-token deterministic Physics Invariant Gate)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
import json
import math
import os
import time
import urllib.request
import sentry_sdk
import sentry_sdk.ai
from sentry_sdk import consts
from sentry_sdk.consts import SPANDATA
from sentry_sdk.transport import Envelope, Transport
from sentry_sdk.utils import BadDsn, Dsn

from physics_cooling import (
    CoolingTask,
    HeatsinkDesign,
    PhysicsEvalResult,
    check_physics_invariants,
    predict_delta_temp_int8_surrogate,
    predict_naive_kelvin_int8_surrogate,
    solve_exact_fvm,
)

PRICE_INPUT_PER_1M = 1.25
PRICE_OUTPUT_PER_1M = 5.00
MODEL_NAME = "gemini-2.5-pro-engineering"
PROVIDER_NAME = "google"


@dataclass
class RecordedSpan:
    op: str
    description: str
    duration_ms: float
    status: str
    data: Dict[str, Any]


@dataclass
class AgentRunArtifact:
    task_id: str
    mode: str
    conversation_id: str
    final_design: Dict[str, Any]
    claimed_valid: bool
    verified_safe_truth: bool
    truth_t_max_kelvin: float
    truth_dp_pa: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    latency_ms: float
    llm_turns: int
    tool_calls: int
    gate_fallbacks: int
    max_energy_residual_seen_pct: float
    spans: List[RecordedSpan] = field(default_factory=list)


class LocalSpanCapture:
    """Captures every outgoing Sentry v3 StreamedSpan locally while forwarding to Sentry DSN."""

    def __init__(self) -> None:
        self.spans: List[Dict[str, Any]] = []

    def before_send_span(self, span: Dict[str, Any], hint: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.spans.append(span)
        return span

    @property
    def root_agent_spans(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for sp in self.spans:
            op_val = sp.get("attributes", {}).get("sentry.op")
            if isinstance(op_val, dict):
                op_val = op_val.get("value")
            if (
                op_val == consts.OP.GEN_AI_INVOKE_AGENT
                or sp.get("op") == consts.OP.GEN_AI_INVOKE_AGENT
                or str(sp.get("name", "")).startswith("invoke_agent ")
            ):
                out.append(sp)
        return out


class NoopEnvelopeTransport(Transport):
    """Zero-network offline Transport subclass for clean local benchmarking & unit tests."""

    def capture_envelope(self, envelope: Envelope) -> None:
        return None


def _is_placeholder_dsn(dsn: str) -> bool:
    upper = dsn.strip().upper()
    if not upper:
        return True
    placeholders = ("YOUR_KEY", "YOUR_PUBLIC_KEY", "OXXXX", "/YYYY", "<KEY>", "EXAMPLE")
    return any(tok in upper for tok in placeholders)


def init_sentry_tracing(
    dsn: Optional[str] = None,
    release: str = "thermogate-agent@0.2.0",
    environment: str = "benchmark",
) -> LocalSpanCapture:
    """Initialize sentry_sdk 3.1.0 streaming GenAI tracing (closing any prior client cleanly)."""
    prev_client = sentry_sdk.get_client()
    if prev_client is not None and prev_client.is_active():
        prev_client.close(timeout=1.0)

    capture = LocalSpanCapture()
    raw_dsn = (dsn if dsn is not None else os.environ.get("SENTRY_DSN", "")).strip()

    live_dsn: Optional[str] = None
    if raw_dsn and not _is_placeholder_dsn(raw_dsn):
        try:
            Dsn(raw_dsn)
            live_dsn = raw_dsn
        except BadDsn as exc:
            print(f"[!] Invalid Sentry DSN ({exc}) — falling back to local offline trace capture.")

    init_kwargs: Dict[str, Any] = {
        "traces_sample_rate": 1.0,
        "shutdown_timeout": 2.0,
        "release": release,
        "environment": environment,
        "data_collection": {
            "gen_ai": {
                "inputs": True,
                "outputs": True,
            }
        },
        "before_send_span": capture.before_send_span,
    }
    if live_dsn:
        init_kwargs["dsn"] = live_dsn
    else:
        init_kwargs["dsn"] = "https://00000000000000000000000000000000@o0.ingest.sentry.io/1"
        init_kwargs["transport"] = NoopEnvelopeTransport

    sentry_sdk.init(**init_kwargs)
    return capture


def _estimate_tokens(text: str) -> int:
    return max(12, int(round(len(text) / 3.7)))


def _find_feasible_physics_jump(task: CoolingTask, current: HeatsinkDesign, last_eval: PhysicsEvalResult) -> HeatsinkDesign:
    """Physics-guided proportional update into the thermal-hydraulic feasible cone."""
    t_excess = max(0.0, last_eval.t_max_kelvin - task.max_allowed_kelvin + 1.0)
    dp_budget = task.max_pressure_drop_pa

    if t_excess > 0.0 and last_eval.meets_pressure_limit:
        # Increase fin surface area & moderate velocity while keeping wide enough channels for dP
        scale = 1.0 + min(1.4, (t_excess / max(last_eval.t_max_kelvin - task.ambient_kelvin, 4.0)) * 1.6)
        new_fins = min(42, max(current.fin_count + 6, int(round(current.fin_count * math.sqrt(scale)))))
        new_w = round(max(1.6, min(2.8, 68.0 / max(new_fins, 14))), 2)
        max_safe_v = min(4.8, math.sqrt(dp_budget / 14.0))
        new_vel = round(min(max_safe_v, current.inlet_velocity_mps * (scale ** 0.52)), 2)
    elif not last_eval.meets_pressure_limit:
        vel_drop = max(0.55, (dp_budget * 0.82 / max(last_eval.pressure_drop_pa, 1.0)) ** 0.48)
        new_vel = round(max(1.1, current.inlet_velocity_mps * vel_drop), 2)
        new_w = round(min(3.4, current.channel_width_mm * 1.28), 2)
        new_fins = min(42, current.fin_count + 5)
    else:
        new_fins = min(44, current.fin_count + 6)
        new_w = 2.25
        new_vel = round(min(3.8, math.sqrt(dp_budget / 15.0)), 2)

    return HeatsinkDesign(fin_count=new_fins, channel_width_mm=new_w, inlet_velocity_mps=new_vel)


def _call_policy_or_live_llm(
    mode: str,
    step_idx: int,
    task: CoolingTask,
    history_messages: List[Dict[str, str]],
    last_eval: Optional[PhysicsEvalResult],
    current_design: HeatsinkDesign,
) -> tuple[str, HeatsinkDesign, str, int, int, float]:
    prompt_blob = json.dumps(history_messages, separators=(",", ":"))
    in_tokens = _estimate_tokens(prompt_blob) + 185

    live_key = os.environ.get("GEMINI_API_KEY")
    if live_key and os.environ.get("THERMOGATE_LIVE_LLM") == "1":
        t0 = time.perf_counter()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={live_key}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt_blob[-12000:] + "\nRespond in 1 concise sentence explaining next heatsink adjustment."}]}],
            "generationConfig": {"maxOutputTokens": 90, "temperature": 0.0},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                live_note = (
                    body.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                    .strip()
                )
        except Exception as exc:
            live_note = f"[fallback-policy: {type(exc).__name__}]"
        live_ms = (time.perf_counter() - t0) * 1000.0
    else:
        live_note = ""
        live_ms = 115.0 + 0.028 * in_tokens

    if last_eval is None:
        next_design = HeatsinkDesign(fin_count=16, channel_width_mm=2.2, inlet_velocity_mps=1.75)
        text = (
            f"Initial sweep for {task.task_id} ({task.chip_power_watts}W): "
            f"evaluate baseline 16-fin copper heatsink at v=1.75 m/s. {live_note}"
        ).strip()
        return ("call_surrogate", next_design, text, in_tokens, _estimate_tokens(text) + 34, live_ms)

    if mode == "buggy_v0_1":
        task_num = int(task.task_id.split("-")[-1])
        if last_eval.is_valid_design:
            # Late spot-check FVM only on even task numbers; when FVM disagrees with poisoned INT8 surrogate, spiral!
            if last_eval.source == "int8_kelvin_surrogate" and (task_num % 2 == 0) and step_idx < 7:
                text = "Surrogate reports valid margins; running late FVM check before sign-off."
                return ("call_fvm", current_design, text, in_tokens, _estimate_tokens(text) + 28, live_ms)
            text = (
                f"Accepting design {asdict(current_design)} with reported T_max={last_eval.t_max_kelvin:.2f}K "
                f"and dP={last_eval.pressure_drop_pa:.1f}Pa."
            )
            return ("finish", current_design, text, in_tokens, _estimate_tokens(text) + 24, live_ms)

        # Micro-nudge retry loop over bloated 24x24 field histories
        if not last_eval.meets_thermal_limit:
            new_fins = min(44, current_design.fin_count + 2)
            new_vel = round(min(5.5, current_design.inlet_velocity_mps + 0.18), 2)
            new_w = round(max(1.0, current_design.channel_width_mm - 0.08), 2)
        else:
            new_fins = max(10, current_design.fin_count - 2)
            new_vel = round(max(1.0, current_design.inlet_velocity_mps - 0.30), 2)
            new_w = round(min(3.5, current_design.channel_width_mm + 0.20), 2)

        next_design = HeatsinkDesign(fin_count=new_fins, channel_width_mm=new_w, inlet_velocity_mps=new_vel)
        text = (
            f"Retry #{step_idx}: previous check ({last_eval.source}) failed; "
            f"re-probing surrogate at fins={new_fins}, w={new_w}mm, v={new_vel}m/s."
        )
        return ("call_surrogate", next_design, text, in_tokens, _estimate_tokens(text) + 36, live_ms)

    # Fixed v0.2.0 policy
    if last_eval.is_valid_design and last_eval.source == "exact_fvm_solver":
        text = (
            f"Verified safe by exact FVM (T_max={last_eval.t_max_kelvin:.2f}K <= {task.max_allowed_kelvin:.2f}K, "
            f"dP={last_eval.pressure_drop_pa:.1f}Pa <= {task.max_pressure_drop_pa:.1f}Pa, residual={last_eval.conservation_residual_pct:.5f}%)."
        )
        return ("finish", current_design, text, in_tokens, _estimate_tokens(text) + 26, live_ms)

    if last_eval.is_valid_design and last_eval.source != "exact_fvm_solver":
        text = "Delta-T surrogate passed physics gate; executing single final exact-FVM sign-off."
        return ("call_fvm", current_design, text, in_tokens, _estimate_tokens(text) + 24, live_ms)

    next_design = _find_feasible_physics_jump(task, current_design, last_eval)
    text = (
        f"Physics-guided update: jump to fins={next_design.fin_count}, "
        f"w={next_design.channel_width_mm}mm, v={next_design.inlet_velocity_mps}m/s."
    )
    return ("call_surrogate", next_design, text, in_tokens, _estimate_tokens(text) + 30, live_ms)


def run_thermal_agent(task: CoolingTask, mode: str = "fixed_v0_2") -> AgentRunArtifact:
    """Run ThermoGate Agent on a single CoolingTask with native Sentry 3.1.0 StreamedSpans."""
    assert mode in ("buggy_v0_1", "fixed_v0_2")
    agent_name = "ThermoGate-Naive-INT8" if mode == "buggy_v0_1" else "ThermoGate-PhysicsGated"
    conv_id = f"conv_{mode}_{task.task_id.lower()}"
    max_steps = 8 if mode == "buggy_v0_1" else 5

    system_prompt = (
        "You are ThermoGate, an autonomous electronics-cooling design agent. "
        "Find a heatsink design satisfying T_max <= max_allowed_kelvin and dP <= max_pressure_drop_pa."
    )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(asdict(task))},
    ]

    recorded_spans: List[RecordedSpan] = []
    total_in_tok = 0
    total_out_tok = 0
    total_sim_latency_ms = 0.0
    llm_turns = 0
    tool_calls = 0
    gate_fallbacks = 0
    max_residual_seen = 0.0

    current_design = HeatsinkDesign(fin_count=16, channel_width_mm=2.2, inlet_velocity_mps=1.75)
    last_eval: Optional[PhysicsEvalResult] = None
    claimed_valid = False

    with sentry_sdk.new_scope() as scope:
        scope.set_new_propagation_context()
        sentry_sdk.ai.set_conversation_id(conv_id)
        scope.set_tag("agent.mode", mode)
        scope.set_tag("engineering.task_id", task.task_id)

        with sentry_sdk.start_span(
            name=f"invoke_agent {agent_name}",
            attributes={
                "sentry.op": consts.OP.GEN_AI_INVOKE_AGENT,
                "sentry.origin": "manual.ai.thermogate",
                SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
                SPANDATA.GEN_AI_AGENT_NAME: agent_name,
                SPANDATA.GEN_AI_CONVERSATION_ID: conv_id,
                SPANDATA.GEN_AI_SYSTEM_INSTRUCTIONS: system_prompt,
                SPANDATA.GEN_AI_USER_MESSAGE: json.dumps(asdict(task)),
            },
        ) as agent_span:
            for step_idx in range(1, max_steps + 1):
                with sentry_sdk.start_span(
                    name=f"chat {MODEL_NAME}",
                    attributes={
                        "sentry.op": consts.OP.GEN_AI_CHAT,
                        "sentry.origin": "manual.ai.thermogate",
                        SPANDATA.GEN_AI_OPERATION_NAME: "chat",
                        SPANDATA.GEN_AI_AGENT_NAME: agent_name,
                        SPANDATA.GEN_AI_CONVERSATION_ID: conv_id,
                        SPANDATA.GEN_AI_PROVIDER_NAME: PROVIDER_NAME,
                        SPANDATA.GEN_AI_SYSTEM: PROVIDER_NAME,
                        SPANDATA.GEN_AI_REQUEST_MODEL: MODEL_NAME,
                    },
                ) as chat_span:
                    action, next_design, assistant_text, in_tok, out_tok, llm_ms = _call_policy_or_live_llm(
                        mode=mode,
                        step_idx=step_idx,
                        task=task,
                        history_messages=messages,
                        last_eval=last_eval,
                        current_design=current_design,
                    )
                    llm_turns += 1
                    total_in_tok += in_tok
                    total_out_tok += out_tok
                    total_sim_latency_ms += llm_ms

                    chat_span.set_attribute(SPANDATA.GEN_AI_RESPONSE_MODEL, MODEL_NAME)
                    chat_span.set_attribute(SPANDATA.GEN_AI_USAGE_INPUT_TOKENS, in_tok)
                    chat_span.set_attribute(SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS, out_tok)
                    chat_span.set_attribute(SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS, in_tok + out_tok)
                    chat_span.set_attribute(SPANDATA.GEN_AI_RESPONSE_TEXT, assistant_text)
                    chat_span.set_attribute("agent.step_index", step_idx)

                    recorded_spans.append(
                        RecordedSpan(
                            op=consts.OP.GEN_AI_CHAT,
                            description=f"chat {MODEL_NAME} (step {step_idx})",
                            duration_ms=round(llm_ms, 2),
                            status="ok",
                            data={"input_tokens": in_tok, "output_tokens": out_tok, "action": action},
                        )
                    )

                messages.append({"role": "assistant", "content": assistant_text})
                current_design = next_design

                if action == "finish":
                    claimed_valid = bool(last_eval and last_eval.is_valid_design)
                    break

                tool_name = (
                    "surrogate_predict_thermal_int8"
                    if action == "call_surrogate"
                    else "fvm_verify_exact_physics"
                )
                tool_args_json = json.dumps({"task_id": task.task_id, "design": asdict(current_design)})

                with sentry_sdk.start_span(
                    name=f"execute_tool {tool_name}",
                    attributes={
                        "sentry.op": consts.OP.GEN_AI_EXECUTE_TOOL,
                        "sentry.origin": "manual.ai.thermogate",
                        SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
                        SPANDATA.GEN_AI_AGENT_NAME: agent_name,
                        SPANDATA.GEN_AI_CONVERSATION_ID: conv_id,
                        SPANDATA.GEN_AI_TOOL_NAME: tool_name,
                        SPANDATA.GEN_AI_TOOL_INPUT: tool_args_json,
                        SPANDATA.GEN_AI_TOOL_CALL_ARGUMENTS: tool_args_json,
                    },
                ) as tool_span:
                    tool_calls += 1
                    if action == "call_fvm":
                        eval_res = solve_exact_fvm(task, current_design)
                    elif mode == "buggy_v0_1":
                        eval_res = predict_naive_kelvin_int8_surrogate(task, current_design)
                    else:
                        eval_res = predict_delta_temp_int8_surrogate(task, current_design)

                    max_residual_seen = max(max_residual_seen, eval_res.conservation_residual_pct)
                    tool_ms = max(eval_res.compute_ms, 2.2 if "surrogate" in eval_res.source else 38.0)
                    total_sim_latency_ms += tool_ms

                    tool_span.set_attribute("physics.source", eval_res.source)
                    tool_span.set_attribute("physics.t_max_kelvin", round(eval_res.t_max_kelvin, 3))
                    tool_span.set_attribute("physics.pressure_drop_pa", round(eval_res.pressure_drop_pa, 2))
                    tool_span.set_attribute("physics.energy_residual_pct", round(eval_res.conservation_residual_pct, 4))

                    if mode == "buggy_v0_1":
                        bloated_payload = json.dumps(
                            {
                                "source": eval_res.source,
                                "t_max_kelvin": eval_res.t_max_kelvin,
                                "pressure_drop_pa": eval_res.pressure_drop_pa,
                                "meets_thermal_limit": eval_res.meets_thermal_limit,
                                "meets_pressure_limit": eval_res.meets_pressure_limit,
                                "is_valid_design": eval_res.is_valid_design,
                                "full_24x24_kelvin_field_dump": eval_res.field_grid_kelvin,
                                "cell_flux_diagnostics": [
                                    [round(v - task.ambient_kelvin, 3) for v in row]
                                    for row in eval_res.field_grid_kelvin
                                ],
                            }
                        )
                        tool_span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, bloated_payload[:2048])
                        tool_span.set_attribute("agent.payload_tokens_added", _estimate_tokens(bloated_payload))
                        messages.append({"role": "tool", "content": bloated_payload})
                        last_eval = eval_res
                    else:
                        compact_json = json.dumps(eval_res.to_compact_summary(task, current_design))
                        tool_span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, compact_json)
                        tool_span.set_attribute(SPANDATA.GEN_AI_TOOL_CALL_RESULT, compact_json)
                        tool_span.set_attribute("agent.payload_tokens_added", _estimate_tokens(compact_json))
                        last_eval = eval_res

                    recorded_spans.append(
                        RecordedSpan(
                            op=consts.OP.GEN_AI_EXECUTE_TOOL,
                            description=f"execute_tool {tool_name}",
                            duration_ms=round(tool_ms, 2),
                            status="ok",
                            data={
                                "source": eval_res.source,
                                "t_max_K": round(eval_res.t_max_kelvin, 2),
                                "dP_Pa": round(eval_res.pressure_drop_pa, 1),
                                "energy_residual_pct": round(eval_res.conservation_residual_pct, 3),
                            },
                        )
                    )

                if mode == "fixed_v0_2" and last_eval is not None:
                    if last_eval.source != "exact_fvm_solver":
                        with sentry_sdk.start_span(
                            name="evaluate physics_invariant_gate",
                            attributes={
                                "sentry.op": consts.OP.GEN_AI_EVALUATE,
                                "sentry.origin": "manual.ai.thermogate",
                                SPANDATA.GEN_AI_OPERATION_NAME: "evaluate",
                                SPANDATA.GEN_AI_AGENT_NAME: agent_name,
                            },
                        ) as gate_span:
                            verdict = check_physics_invariants(task, last_eval)
                            gate_span.set_attribute("physics.gate_passed", verdict.passed)
                            gate_span.set_attribute("physics.energy_residual_pct", round(verdict.residual_pct, 4))
                            gate_span.set_attribute("physics.gate_reasons", "; ".join(verdict.reasons))

                            recorded_spans.append(
                                RecordedSpan(
                                    op=consts.OP.GEN_AI_EVALUATE,
                                    description="evaluate physics_invariant_gate",
                                    duration_ms=0.18,
                                    status="ok" if verdict.passed else "fallback_triggered",
                                    data={
                                        "passed": verdict.passed,
                                        "residual_pct": round(verdict.residual_pct, 3),
                                        "reasons": verdict.reasons,
                                    },
                                )
                            )

                            if not verdict.passed:
                                gate_fallbacks += 1
                                with sentry_sdk.start_span(
                                    name="execute_tool fvm_verify_exact_physics (gate_fallback)",
                                    attributes={
                                        "sentry.op": consts.OP.GEN_AI_EXECUTE_TOOL,
                                        "sentry.origin": "manual.ai.thermogate",
                                        SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
                                        SPANDATA.GEN_AI_AGENT_NAME: agent_name,
                                        SPANDATA.GEN_AI_TOOL_NAME: "fvm_verify_exact_physics",
                                    },
                                ) as fb_span:
                                    tool_calls += 1
                                    exact_res = solve_exact_fvm(task, current_design)
                                    fb_ms = max(exact_res.compute_ms, 38.0)
                                    total_sim_latency_ms += fb_ms
                                    fb_span.set_attribute("physics.fallback_reason", "; ".join(verdict.reasons))
                                    fb_span.set_attribute("physics.t_max_kelvin", round(exact_res.t_max_kelvin, 3))
                                    fb_span.set_attribute("physics.energy_residual_pct", round(exact_res.conservation_residual_pct, 6))
                                    last_eval = exact_res

                                    recorded_spans.append(
                                        RecordedSpan(
                                            op=consts.OP.GEN_AI_EXECUTE_TOOL,
                                            description="execute_tool fvm_verify_exact_physics [gate_fallback]",
                                            duration_ms=round(fb_ms, 2),
                                            status="ok",
                                            data={
                                                "fallback_reasons": verdict.reasons,
                                                "exact_t_max_K": round(exact_res.t_max_kelvin, 2),
                                                "exact_dP_Pa": round(exact_res.pressure_drop_pa, 1),
                                            },
                                        )
                                    )

                    messages.append(
                        {
                            "role": "tool",
                            "content": json.dumps(last_eval.to_compact_summary(task, current_design)),
                        }
                    )

            ground_truth = solve_exact_fvm(task, current_design)
            verified_safe = ground_truth.is_valid_design
            silent_escape = claimed_valid and (not verified_safe)

            total_tok = total_in_tok + total_out_tok
            cost_usd = (
                (total_in_tok / 1_000_000.0) * PRICE_INPUT_PER_1M
                + (total_out_tok / 1_000_000.0) * PRICE_OUTPUT_PER_1M
            )

            agent_span.set_attribute(SPANDATA.GEN_AI_USAGE_INPUT_TOKENS, total_in_tok)
            agent_span.set_attribute(SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS, total_out_tok)
            agent_span.set_attribute(SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS, total_tok)
            agent_span.set_attribute("agent.cost_usd", round(cost_usd, 6))
            agent_span.set_attribute("agent.llm_turns", llm_turns)
            agent_span.set_attribute("agent.tool_calls", tool_calls)
            agent_span.set_attribute("agent.gate_fallbacks", gate_fallbacks)
            agent_span.set_attribute("physics.claimed_valid", claimed_valid)
            agent_span.set_attribute("physics.verified_safe_truth", verified_safe)
            agent_span.set_attribute("physics.silent_unsafe_escape", silent_escape)
            agent_span.set_attribute("physics.max_energy_residual_pct", round(max_residual_seen, 3))

            if silent_escape:
                agent_span.status = "error"
                sentry_sdk.capture_exception(
                    RuntimeError(
                        f"SilentThermalOverheatEscape on {task.task_id}: INT8 surrogate claimed safe, "
                        f"but exact FVM T_max={ground_truth.t_max_kelvin:.2f}K > limit {task.max_allowed_kelvin:.2f}K "
                        f"(energy residual={max_residual_seen:.2f}%)"
                    )
                )

    return AgentRunArtifact(
        task_id=task.task_id,
        mode=mode,
        conversation_id=conv_id,
        final_design=asdict(current_design),
        claimed_valid=claimed_valid,
        verified_safe_truth=verified_safe,
        truth_t_max_kelvin=round(ground_truth.t_max_kelvin, 2),
        truth_dp_pa=round(ground_truth.pressure_drop_pa, 1),
        input_tokens=total_in_tok,
        output_tokens=total_out_tok,
        total_tokens=total_tok,
        cost_usd=round(cost_usd, 6),
        latency_ms=round(total_sim_latency_ms, 1),
        llm_turns=llm_turns,
        tool_calls=tool_calls,
        gate_fallbacks=gate_fallbacks,
        max_energy_residual_seen_pct=round(max_residual_seen, 3),
        spans=recorded_spans,
    )
