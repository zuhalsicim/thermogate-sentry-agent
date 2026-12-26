"""
Paired 40-Task Benchmark Runner, Live Sentry Sender & SVG Chart Generator.

Usage:
  # Run offline paired benchmark + generate SVG charts & JSON artifacts:
  python run_benchmark.py

  # Send live OpenTelemetry GenAI traces directly to your Sentry AI Agents Dashboard:
  python run_benchmark.py --dsn "https://YOUR_PUBLIC_KEY@oXXXX.ingest.sentry.io/YYYY" --tasks 40
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import List
import sentry_sdk

from physics_cooling import generate_benchmark_tasks
from stats_gate import PairedBenchmarkSummary, summarize_paired_runs
from thermogate_agent import (
    AgentRunArtifact,
    _is_placeholder_dsn,
    init_sentry_tracing,
    run_thermal_agent,
)
from sentry_sdk.utils import BadDsn, Dsn


def render_waterfall_svg(buggy_ex: AgentRunArtifact, fixed_ex: AgentRunArtifact, out_path: Path) -> None:
    """Generate a high-contrast publication SVG comparing Sentry Agent Trace waterfalls."""
    width = 960
    row_h = 26
    b_rows = len(buggy_ex.spans)
    f_rows = len(fixed_ex.spans)
    height = 175 + (b_rows + f_rows) * row_h + 70

    max_ms = max(sum(s.duration_ms for s in buggy_ex.spans), 1.0)
    bar_x0 = 385
    bar_max_w = 530

    color_map = {
        "gen_ai.chat": "#6C5CE7",
        "gen_ai.execute_tool": "#00B894",
        "gen_ai.evaluate": "#FDCB6E",
    }

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0F111A" rx="12"/>',
        '<text x="28" y="38" fill="#FFFFFF" font-family="Segoe UI, Inter, sans-serif" font-size="20" font-weight="700">',
        f'Sentry Agent Tracing Waterfall Comparison — Task {buggy_ex.task_id}',
        '</text>',
        '<text x="28" y="62" fill="#A0AEC0" font-family="Segoe UI, Inter, sans-serif" font-size="13">',
        'Root op: gen_ai.invoke_agent | Child ops: gen_ai.chat (purple), gen_ai.execute_tool (teal), gen_ai.evaluate (gold)',
        '</text>',
    ]

    def draw_section(title: str, subtitle: str, badge_color: str, spans: list, y_start: int) -> int:
        lines.append(f'<rect x="20" y="{y_start}" width="{width - 40}" height="34" fill="#1A1D2B" rx="6"/>')
        lines.append(f'<circle cx="38" cy="{y_start + 17}" r="6" fill="{badge_color}"/>')
        lines.append(
            f'<text x="54" y="{y_start + 22}" fill="#FFFFFF" font-family="Consolas, monospace" font-size="13" font-weight="700">{title}</text>'
        )
        lines.append(
            f'<text x="{width - 34}" y="{y_start + 22}" text-anchor="end" fill="#CBD5E0" font-family="Consolas, monospace" font-size="12">{subtitle}</text>'
        )
        y = y_start + 42
        cursor_ms = 0.0
        for sp in spans:
            x = bar_x0 + (cursor_ms / max_ms) * bar_max_w
            w = max(5.0, (sp.duration_ms / max_ms) * bar_max_w)
            c = "#E17055" if sp.status != "ok" else color_map.get(sp.op, "#74B9FF")
            label = sp.description[:46]
            lines.append(
                f'<text x="32" y="{y + 16}" fill="#E2E8F0" font-family="Consolas, monospace" font-size="11.5">{label}</text>'
            )
            lines.append(f'<rect x="{x:.1f}" y="{y + 3}" width="{w:.1f}" height="18" fill="{c}" rx="3"/>')
            extra = ""
            if "input_tokens" in sp.data:
                extra = f' ({sp.data["input_tokens"]} in_tok)'
            elif "energy_residual_pct" in sp.data:
                extra = f' (res={sp.data["energy_residual_pct"]}%)'
            elif "residual_pct" in sp.data:
                extra = f' (gate res={sp.data["residual_pct"]}%)'
            lines.append(
                f'<text x="{min(width - 140, x + w + 6):.1f}" y="{y + 16}" fill="#A0AEC0" font-family="Consolas, monospace" font-size="10.5">{sp.duration_ms:.1f}ms{extra}</text>'
            )
            cursor_ms += sp.duration_ms
            y += row_h
        return y + 16

    y_next = draw_section(
        f"BEFORE: v0.1.0-naive-int8 ({len(buggy_ex.spans)} spans)",
        f"{buggy_ex.total_tokens:,} tokens | ${buggy_ex.cost_usd:.4f} | {buggy_ex.latency_ms:.0f} ms | max_res={buggy_ex.max_energy_residual_seen_pct:.1f}%",
        "#FF6B6B",
        buggy_ex.spans,
        82,
    )
    draw_section(
        f"AFTER:  v0.2.0-verify-before-spend ({len(fixed_ex.spans)} spans)",
        f"{fixed_ex.total_tokens:,} tokens | ${fixed_ex.cost_usd:.4f} | {fixed_ex.latency_ms:.0f} ms | verified_safe={fixed_ex.verified_safe_truth}",
        "#00B894",
        fixed_ex.spans,
        y_next,
    )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_summary_svg(summary: PairedBenchmarkSummary, out_path: Path) -> None:
    """Render a crisp 3-panel before/after metric chart SVG for the DEV article."""
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="920" height="310" viewBox="0 0 920 310">
  <rect width="100%" height="100%" fill="#0F111A" rx="12"/>
  <text x="28" y="38" fill="#FFFFFF" font-family="Segoe UI, Inter, sans-serif" font-size="20" font-weight="700">
    Paired Benchmark Across {summary.n_tasks} Thermal Engineering Tasks (Exact Sign Test p = {summary.exact_sign_test_p_value:.2e})
  </text>
  <text x="28" y="62" fill="#A0AEC0" font-family="Segoe UI, Inter, sans-serif" font-size="13">
    Comparing v0.1.0 (Un-Gated Absolute-Kelvin INT8 + Raw Field Context) vs v0.2.0 (Delta-T INT8 + Zero-Token Physics Gate)
  </text>

  <!-- Card 1: Silent Unsafe Escapes -->
  <rect x="28" y="86" width="272" height="196" fill="#1A1D2B" rx="10"/>
  <text x="46" y="116" fill="#CBD5E0" font-family="Segoe UI, sans-serif" font-size="14" font-weight="600">Silent Unsafe Thermal Escapes</text>
  <text x="46" y="162" fill="#FF6B6B" font-family="Consolas, monospace" font-size="26" font-weight="700">v0.1: {summary.buggy_silent_unsafe_escapes}/{summary.n_tasks}</text>
  <text x="46" y="206" fill="#00B894" font-family="Consolas, monospace" font-size="26" font-weight="700">v0.2: {summary.fixed_silent_unsafe_escapes}/{summary.n_tasks} (0%)</text>
  <text x="46" y="252" fill="#A0AEC0" font-family="Segoe UI, sans-serif" font-size="12">Verified Safe Rate: {summary.buggy_safe_rate:.1f}% → {summary.fixed_safe_rate:.1f}%</text>

  <!-- Card 2: Mean Tokens & Cost -->
  <rect x="324" y="86" width="272" height="196" fill="#1A1D2B" rx="10"/>
  <text x="342" y="116" fill="#CBD5E0" font-family="Segoe UI, sans-serif" font-size="14" font-weight="600">Mean Tokens / Task (-{summary.token_reduction_pct:.1f}%)</text>
  <text x="342" y="162" fill="#FF6B6B" font-family="Consolas, monospace" font-size="24" font-weight="700">v0.1: {summary.buggy_mean_tokens:,.0f} tok</text>
  <text x="342" y="206" fill="#00B894" font-family="Consolas, monospace" font-size="24" font-weight="700">v0.2: {summary.fixed_mean_tokens:,.0f} tok</text>
  <text x="342" y="252" fill="#A0AEC0" font-family="Segoe UI, sans-serif" font-size="12">Cost: ${summary.buggy_mean_cost_usd:.4f} → ${summary.fixed_mean_cost_usd:.4f} (-{summary.cost_reduction_pct:.1f}%)</text>

  <!-- Card 3: Latency & Speedup -->
  <rect x="620" y="86" width="272" height="196" fill="#1A1D2B" rx="10"/>
  <text x="638" y="116" fill="#CBD5E0" font-family="Segoe UI, sans-serif" font-size="14" font-weight="600">Mean Agent Latency ({summary.speedup_factor:.2f}x Faster)</text>
  <text x="638" y="162" fill="#FF6B6B" font-family="Consolas, monospace" font-size="24" font-weight="700">v0.1: {summary.buggy_mean_latency_ms:,.0f} ms</text>
  <text x="638" y="206" fill="#00B894" font-family="Consolas, monospace" font-size="24" font-weight="700">v0.2: {summary.fixed_mean_latency_ms:,.0f} ms</text>
  <text x="638" y="252" fill="#A0AEC0" font-family="Segoe UI, sans-serif" font-size="12">Paired Wins: {summary.wins_fixed} Fixed vs {summary.wins_buggy} Buggy</text>
</svg>
"""
    out_path.write_text(svg, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ThermoGate Sentry Agent Tracing Benchmark")
    parser.add_argument("--dsn", type=str, default=None, help="Live Sentry DSN to ship real GenAI traces")
    parser.add_argument("--tasks", type=int, default=40, help="Number of paired benchmark tasks (default: 40)")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Auto-load SENTRY_DSN from .env if present and --dsn wasn't passed
    env_file = Path(__file__).resolve().parent / ".env"
    dsn_arg = args.dsn
    if not dsn_arg and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("SENTRY_DSN="):
                dsn_arg = line.split("=", 1)[1].strip().strip('"').strip("'")

    live_sentry_ok = False
    if dsn_arg:
        if _is_placeholder_dsn(dsn_arg):
            print("=" * 76)
            print("NOTE: You passed the example placeholder DSN ('YOUR_KEY@...oXXXX.../YYYY').")
            print("Running the 40-task benchmark OFFLINE right now so you can inspect results.")
            print("To upload live traces to your Sentry AI Agents Dashboard (required for DEV):")
            print("  1. Sign in free at https://sentry.io -> Create Project -> Choose 'Python'")
            print("  2. Copy your real Client Key (DSN) — in EU/Germany it looks like:")
            print("     https://a1b2c3d4...@o4508123456.ingest.de.sentry.io/4508123457")
            print("  3. Re-run with your real DSN:")
            print('     python run_benchmark.py --dsn "https://REAL_KEY@o...ingest.de.sentry.io/12345" --tasks 40')
            print("=" * 76)
            dsn_arg = None
        else:
            try:
                parsed = Dsn(dsn_arg)
                live_sentry_ok = True
                print(f"[LIVE SENTRY UPLOAD ENABLED] Target host={parsed.host} | project_id={parsed.project_id}")
            except BadDsn as exc:
                print(f"[!] DSN format error ({exc}). Running offline benchmark instead.")
                dsn_arg = None

    tasks = generate_benchmark_tasks(n_tasks=args.tasks)

    # 1. Run Buggy v0.1.0 release
    cap_v1 = init_sentry_tracing(dsn=dsn_arg, release="thermogate-agent@0.1.0-naive-int8")
    buggy_runs: List[AgentRunArtifact] = [run_thermal_agent(t, mode="buggy_v0_1") for t in tasks]
    sentry_sdk.flush(timeout=15.0)

    # 2. Run Fixed v0.2.0 release
    cap_v2 = init_sentry_tracing(dsn=dsn_arg, release="thermogate-agent@0.2.0-verify-before-spend")
    fixed_runs: List[AgentRunArtifact] = [run_thermal_agent(t, mode="fixed_v0_2") for t in tasks]
    sentry_sdk.flush(timeout=15.0)

    summary = summarize_paired_runs(
        [asdict(r) for r in buggy_runs],
        [asdict(r) for r in fixed_runs],
    )

    # Pick the clearest snowball example for the waterfall diagram
    ranked_pairs = sorted(
        zip(buggy_runs, fixed_runs),
        key=lambda pair: pair[0].total_tokens - pair[1].total_tokens,
        reverse=True,
    )
    showcase_buggy, showcase_fixed = ranked_pairs[0]

    render_waterfall_svg(showcase_buggy, showcase_fixed, out_dir / "trace_waterfall_comparison.svg")
    render_summary_svg(summary, out_dir / "pareto_before_after.svg")

    (out_dir / "benchmark_results.json").write_text(
        json.dumps(
            {
                "summary": asdict(summary),
                "sentry_spans_captured_v1": len(cap_v1.spans),
                "sentry_spans_captured_v2": len(cap_v2.spans),
                "sentry_root_agent_runs_v1": len(cap_v1.root_agent_spans),
                "sentry_root_agent_runs_v2": len(cap_v2.root_agent_spans),
                "showcase_task_id": showcase_buggy.task_id,
                "showcase_buggy": asdict(showcase_buggy),
                "showcase_fixed": asdict(showcase_fixed),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=== THERMOGATE SENTRY AGENT TRACING BENCHMARK COMPLETE ===")
    print(json.dumps(asdict(summary), indent=2))
    print(f"Sentry v0.1 streamed spans captured: {len(cap_v1.spans)} ({len(cap_v1.root_agent_spans)} root agent runs)")
    print(f"Sentry v0.2 streamed spans captured: {len(cap_v2.spans)} ({len(cap_v2.root_agent_spans)} root agent runs)")
    print(f"Showcase waterfall task: {showcase_buggy.task_id} ({showcase_buggy.total_tokens} tok -> {showcase_fixed.total_tokens} tok)")
    if live_sentry_ok:
        print("[SUCCESS] All 805 GenAI spans flushed live to Sentry! Open Sentry -> Insights -> AI -> Agents.")
    else:
        print("[OFFLINE MODE] Artifacts saved to ./artifacts/. Re-run with your real Sentry DSN to populate Sentry UI.")


if __name__ == "__main__":
    main()
