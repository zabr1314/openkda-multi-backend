# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Markdown and self-contained offline HTML reporting for OpenKDA ledgers & trajectories."""

from __future__ import annotations

import html
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .profilers.rocprof import RocprofReport


def _safe_float(val: object, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _fmt_opt_sci(val: object) -> str:
    if val is None or isinstance(val, bool):
        return "n/a"
    try:
        num = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "n/a"
    return f"{num:.2e}" if math.isfinite(num) else "n/a"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSON lines from ``path``."""
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _device_label(row: Mapping[str, Any]) -> str:
    name = str(row.get("device_name", "")).strip()
    arch = str(row.get("device_arch", "")).strip()
    vendor = str(row.get("vendor", "")).strip()
    if name and arch:
        return f"{name} ({arch})"
    if name:
        return name
    if arch and vendor:
        return f"{vendor} ({arch})"
    return arch or vendor or "unknown"


def format_ledger_markdown(entries: Sequence[Mapping[str, Any]]) -> str:
    """Render tamper-evident JSONL ledger rows as a Markdown evaluation table."""
    lines = [
        "| # | Operator | Device | Isolation | Static | Pass | Geomean vs Base | Geomean vs Ref | SHA-256 |",
        "| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for idx, row in enumerate(entries, start=1):
        dev = _device_label(row)
        iso = row.get("isolation_mode", "in_process")
        sg = "PASS" if row.get("static_gate_passed", True) else "FAIL"
        ok = "PASS" if row.get("all_passed") else "FAIL"
        g_base = f"{_safe_float(row.get('geomean_vs_baseline'), 0.0):.2f}x"
        g_ref_raw = row.get("geomean_vs_reference")
        g_ref = (
            f"{_safe_float(g_ref_raw, 0.0):.2f}x"
            if g_ref_raw is not None and math.isfinite(_safe_float(g_ref_raw, float("nan")))
            else "n/a"
        )
        sha = str(row.get("candidate_sha256", ""))[:12]
        lines.append(
            f"| {idx} | `{row.get('op_name', '')}` | {dev} | {iso} | {sg} | {ok} | {g_base} | {g_ref} | `{sha}` |"
        )
    return "\n".join(lines)


def _render_trajectory_svg(trajectories: Sequence[Mapping[str, Any]]) -> str:
    if not trajectories:
        return ""
    width, height = 760, 220
    pad_l, pad_r, pad_t, pad_b = 54, 24, 24, 38
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    gens = [int(t.get("generation", idx)) for idx, t in enumerate(trajectories)]
    vals = [max(0.0, _safe_float(t.get("geomean_vs_baseline"), 0.0)) for t in trajectories]
    max_y = max([1.2, *vals]) * 1.15
    max_x = max(1, max(gens) - min(gens))
    min_g = min(gens)

    def _x(g: int) -> float:
        return pad_l + ((g - min_g) / max_x) * plot_w

    def _y(v: float) -> float:
        return pad_t + plot_h - (v / max_y) * plot_h

    # Running best curve
    best_points: list[str] = []
    running_best = 0.0
    for rec in trajectories:
        g = int(rec.get("generation", 0))
        v = max(0.0, _safe_float(rec.get("geomean_vs_baseline"), 0.0))
        if rec.get("all_passed") and v > running_best:
            running_best = v
        best_points.append(f"{_x(g):.1f},{_y(running_best):.1f}")

    y_1x = _y(1.0)
    dots: list[str] = []
    labels: list[str] = []
    for rec in trajectories:
        g = int(rec.get("generation", 0))
        v = max(0.0, _safe_float(rec.get("geomean_vs_baseline"), 0.0))
        cx, cy = _x(g), _y(v)
        if not rec.get("static_gate_passed", True):
            color = "#ef4444"
            tag = "STATIC_REJECT"
        elif not rec.get("all_passed"):
            color = "#f59e0b"
            tag = "JUDGE_FAIL"
        elif rec.get("promoted"):
            color = "#10b981"
            tag = "PROMOTED"
        else:
            color = "#3b82f6"
            tag = "PASS"
        title = html.escape(f"Gen {g} [{tag}]: {v:.2f}x — {rec.get('rationale', '')}")
        dots.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{color}" stroke="#0f172a" stroke-width="1.5">'
            f"<title>{title}</title></circle>"
        )
        labels.append(
            f'<text x="{cx:.1f}" y="{height - 12}" text-anchor="middle" fill="#94a3b8" font-size="11">G{g}</text>'
        )

    return f"""
<section class="card">
  <h2>Autonomous Evolution Trajectory ({len(trajectories)} Generations)</h2>
  <p class="muted">Green = Promoted new best &middot; Blue = Valid pass &middot; Amber = Runtime/accuracy reject &middot; Red = Stage 0 AST anti-cheat reject</p>
  <svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="Evolution trajectory chart">
    <line x1="{pad_l}" y1="{y_1x:.1f}" x2="{width - pad_r}" y2="{y_1x:.1f}" stroke="#64748b" stroke-dasharray="4 4" stroke-width="1"/>
    <text x="{pad_l - 8}" y="{y_1x + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">1.0x</text>
    <text x="{pad_l - 8}" y="{pad_t + 6}" text-anchor="end" fill="#94a3b8" font-size="11">{max_y:.1f}x</text>
    <text x="{pad_l - 8}" y="{pad_t + plot_h + 4}" text-anchor="end" fill="#94a3b8" font-size="11">0.0x</text>
    <polyline fill="none" stroke="#10b981" stroke-width="2.5" points="{' '.join(best_points)}"/>
    {''.join(dots)}
    {''.join(labels)}
  </svg>
</section>
"""


def _render_rocprof_section(report: RocprofReport | None) -> str:
    if report is None or report.primary_kernel is None:
        return ""
    pk = report.primary_kernel
    metrics = [
        ("Primary Kernel", f"<code>{html.escape(pk.name)}</code>"),
        ("Bottleneck", f'<span class="badge warn">{html.escape(report.bottleneck)}</span>'),
        ("Avg Latency", f"{pk.avg_duration_us:.2f} us ({pk.calls} calls)"),
        ("VGPR / SGPR", f"{pk.vgpr_count} / {pk.sgpr_count}"),
        (
            "LDS / Scratch",
            f"{pk.lds_bytes} B ({report.lds_utilization_pct:.0f}%) / {pk.scratch_bytes} B"
            if report.lds_utilization_pct is not None
            else f"{pk.lds_bytes} B / {pk.scratch_bytes} B",
        ),
        (
            "Achieved HBM BW",
            f"{report.achieved_bw_gbps:.1f} GB/s" if report.achieved_bw_gbps is not None else "n/a",
        ),
        (
            "L2 / TCC Hit Rate",
            f"{report.l2_hit_rate_pct:.1f}%" if report.l2_hit_rate_pct is not None else "n/a",
        ),
    ]
    metric_cards = "".join(
        f'<div class="mini-kpi"><div class="label">{html.escape(k)}</div><div class="val">{v}</div></div>'
        for k, v in metrics
    )
    dir_items = "".join(f"<li>{html.escape(d)}</li>" for d in report.directives)
    return f"""
<section class="card">
  <h2>AMD <code>rocprofv3</code> Hardware Counter Diagnosis</h2>
  <div class="mini-grid">{metric_cards}</div>
  <h3>Actionable Compiler / Kernel Directives</h3>
  <ul class="directives">{dir_items}</ul>
</section>
"""


def format_ledger_html(
    entries: Sequence[Mapping[str, Any]],
    *,
    trajectories: Sequence[Mapping[str, Any]] = (),
    rocprof_report: RocprofReport | None = None,
    title: str = "OpenKDA Multi-Backend Verification Dashboard",
) -> str:
    """Render a zero-dependency, self-contained HTML verification dashboard for judges."""
    total = len(entries)
    passed_entries = [e for e in entries if e.get("all_passed")]
    passed = len(passed_entries)
    peak_base = max(
        (_safe_float(e.get("geomean_vs_baseline"), 0.0) for e in passed_entries),
        default=0.0,
    )
    peak_ref = max(
        (_safe_float(e.get("geomean_vs_reference"), 0.0) for e in passed_entries),
        default=0.0,
    )
    archs = sorted({_device_label(e) for e in entries})
    pass_rate = (passed / total * 100.0) if total else 0.0

    table_rows: list[str] = []
    shape_sections: list[str] = []

    for idx, row in enumerate(entries, start=1):
        op = html.escape(str(row.get("op_name", "")))
        dev = html.escape(_device_label(row))
        vendor = html.escape(str(row.get("vendor", "")))
        iso = html.escape(str(row.get("isolation_mode", "in_process")))
        flush_mb = _safe_float(row.get("l2_flush_bytes"), 0.0) / (1024 * 1024)
        seeds = html.escape(str(row.get("seeds_verified", [])))
        sg_ok = bool(row.get("static_gate_passed", True))
        all_ok = bool(row.get("all_passed"))
        g_base = _safe_float(row.get("geomean_vs_baseline"), 0.0)
        g_ref_raw = row.get("geomean_vs_reference")
        g_ref_val = _safe_float(g_ref_raw, float("nan"))
        g_ref_str = f"{g_ref_val:.2f}x" if math.isfinite(g_ref_val) else "n/a"
        sha = html.escape(str(row.get("candidate_sha256", ""))[:12])

        table_rows.append(
            f"<tr>"
            f"<td>{idx}</td>"
            f"<td><code>{op}</code></td>"
            f"<td><span class=\"badge vendor\">{vendor}</span> {dev}</td>"
            f"<td>{flush_mb:.0f} MB</td>"
            f"<td><code>{iso}</code></td>"
            f"<td><span class=\"badge {'ok' if sg_ok else 'fail'}\">{'PASS' if sg_ok else 'FAIL'}</span></td>"
            f"<td><span class=\"badge {'ok' if all_ok else 'fail'}\">{'PASS' if all_ok else 'FAIL'}</span></td>"
            f"<td class=\"num\"><strong>{g_base:.2f}x</strong></td>"
            f"<td class=\"num\">{g_ref_str}</td>"
            f"<td><code>{sha}</code></td>"
            f"</tr>"
        )

        results = row.get("results") or []
        if results:
            max_sp = max(
                (max(0.0, _safe_float(r.get("speedup_vs_baseline"), 0.0)) for r in results),
                default=1.0,
            )
            scale_max = max(max_sp, 1.5)
            bar_rows: list[str] = []
            for r in results:
                label = html.escape(str(r.get("shape_label", "")))
                sp = max(0.0, _safe_float(r.get("speedup_vs_baseline"), 0.0))
                b_us = _safe_float(r.get("baseline_us"), 0.0)
                c_us = _safe_float(r.get("candidate_us"), 0.0)
                rel_l2_str = _fmt_opt_sci(r.get("rel_l2_err"))
                drift = _safe_float(r.get("baseline_drift_pct"), 0.0) * 100.0
                pct = max(0.0, min(100.0, (sp / scale_max) * 100.0)) if scale_max > 0 else 0.0
                bar_cls = "bar-good" if sp >= 1.0 else "bar-lag"
                r_ok = bool(r.get("passed"))
                bar_rows.append(
                    f"<tr>"
                    f"<td><code>{label}</code></td>"
                    f"<td class=\"num\">{b_us:.1f} us</td>"
                    f"<td class=\"num\">{c_us:.1f} us</td>"
                    f"<td class=\"bar-cell\">"
                    f"<div class=\"bar-track\"><div class=\"bar-fill {bar_cls}\" style=\"width:{pct:.1f}%\"></div></div>"
                    f"<span class=\"bar-num\">{sp:.2f}x</span>"
                    f"</td>"
                    f"<td class=\"num\">{rel_l2_str}</td>"
                    f"<td class=\"num\">{drift:.2f}%</td>"
                    f"<td><span class=\"badge {'ok' if r_ok else 'fail'}\">{'PASS' if r_ok else 'FAIL'}</span></td>"
                    f"</tr>"
                )
            shape_sections.append(
                f"""
<section class="card">
  <h2>#{idx} <code>{op}</code> &mdash; {dev}</h2>
  <p class="muted">Cold-cache flush: {flush_mb:.0f} MB &middot; Seeds: <code>{seeds}</code> &middot; Isolation: <code>{iso}</code> &middot; SHA-256: <code>{sha}</code></p>
  <table>
    <thead>
      <tr>
        <th>Shape</th><th class="num">Baseline</th><th class="num">Candidate</th>
        <th>Speedup vs Baseline</th><th class="num">Rel L2</th><th class="num">ABBA Drift</th><th>Status</th>
      </tr>
    </thead>
    <tbody>{''.join(bar_rows)}</tbody>
  </table>
</section>
"""
            )

    safe_title = html.escape(title)
    arch_summary = html.escape(", ".join(archs) if archs else "None")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #0b1120; --surface: #111827; --border: #1f2937;
    --text: #e5e7eb; --muted: #94a3b8; --ok: #10b981; --warn: #f59e0b; --fail: #ef4444; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 28px; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  header {{ margin-bottom: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 10px; font-size: 18px; }}
  h3 {{ margin: 14px 0 6px; font-size: 14px; color: var(--accent); }}
  .muted {{ color: var(--muted); font-size: 13px; margin: 0 0 12px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .kpi, .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
  .card {{ margin-bottom: 18px; }}
  .kpi .label, .mini-kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 26px; font-weight: 700; margin-top: 4px; color: var(--text); }}
  .mini-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }}
  .mini-kpi {{ background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }}
  .mini-kpi .val {{ font-size: 14px; font-weight: 600; margin-top: 3px; word-break: break-all; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; background: #0f172a; padding: 2px 5px; border-radius: 4px; color: #cbd5e1; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .badge.ok {{ background: rgba(16,185,129,0.18); color: #34d399; }}
  .badge.fail {{ background: rgba(239,68,68,0.18); color: #f87171; }}
  .badge.warn {{ background: rgba(245,158,11,0.18); color: #fbbf24; }}
  .badge.vendor {{ background: rgba(56,189,248,0.16); color: #7dd3fc; }}
  .bar-cell {{ display: flex; align-items: center; gap: 10px; min-width: 210px; }}
  .bar-track {{ flex: 1; height: 10px; background: #1e293b; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .bar-good {{ background: linear-gradient(90deg, #10b981, #34d399); }}
  .bar-lag {{ background: linear-gradient(90deg, #f59e0b, #fbbf24); }}
  .bar-num {{ width: 48px; text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }}
  .chart {{ width: 100%; height: auto; background: #0f172a; border-radius: 8px; border: 1px solid var(--border); }}
  .directives {{ margin: 0; padding-left: 18px; font-size: 13px; }}
  .directives li {{ margin-bottom: 4px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>{safe_title}</h1>
    <p class="muted">Zero-pynvml Multi-Backend Kernel Design Agent &middot; Stage 0 AST Gate + Subprocess Isolation + Cold-Cache Paired ABBA &middot; Verified Hardware: {arch_summary}</p>
  </header>

  <div class="kpi-grid">
    <div class="kpi"><div class="label">Verified Runs</div><div class="val">{passed} / {total} ({pass_rate:.0f}%)</div></div>
    <div class="kpi"><div class="label">Peak Geomean vs Upstream</div><div class="val">{peak_base:.2f}x</div></div>
    <div class="kpi"><div class="label">Peak Geomean vs FP32 Ref</div><div class="val">{peak_ref:.2f}x</div></div>
    <div class="kpi"><div class="label">Hardware Targets</div><div class="val">{len(archs)}</div></div>
  </div>

  <section class="card">
    <h2>Cross-Architecture Verified Ledger</h2>
    <table>
      <thead>
        <tr>
          <th>#</th><th>Operator</th><th>Hardware</th><th>Cold Flush</th><th>Isolation</th>
          <th>AST Gate</th><th>Pass</th><th class="num">vs Upstream</th><th class="num">vs Ref</th><th>SHA-256</th>
        </tr>
      </thead>
      <tbody>{''.join(table_rows)}</tbody>
    </table>
  </section>

  {_render_trajectory_svg(trajectories)}
  {_render_rocprof_section(rocprof_report)}
  {''.join(shape_sections)}
</div>
</body>
</html>
"""
