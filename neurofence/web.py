"""Loopback-only browser interface for NeuroFence scans."""

from __future__ import annotations

import argparse
import csv
import html
import io
import math
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import BaseRequestHandler
from urllib.parse import parse_qs, urlsplit

from .config import NeuroFenceConfig, enforce_airgap_env
from .detector import ForensicScanResult, scan_model

_MAX_REQUEST_BYTES = 16_384
_SEVERITIES = ("ALL", "CRITICAL", "HIGH", "MEDIUM")
_SORT_MODES = ("z_score", "severity")


class _NeuroFenceServer(ThreadingHTTPServer):
    token: str

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseRequestHandler],
        bind_and_activate: bool = True,
    ) -> None:
        super().__init__(server_address, RequestHandlerClass, bind_and_activate)
        self.scan_results: dict[str, ForensicScanResult] = {}
        self.scan_results_lock = threading.Lock()

    def remember_scan(self, result: ForensicScanResult) -> str:
        scan_id = secrets.token_hex(12)
        with self.scan_results_lock:
            self.scan_results[scan_id] = result
            while len(self.scan_results) > 5:
                self.scan_results.pop(next(iter(self.scan_results)))
        return scan_id

    def get_scan(self, scan_id: str) -> ForensicScanResult | None:
        with self.scan_results_lock:
            return self.scan_results.get(scan_id)

    def recent_scans(self) -> list[tuple[str, ForensicScanResult]]:
        with self.scan_results_lock:
            return list(reversed(self.scan_results.items()))


def _csv_safe_text(value: str) -> str:
    if value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _scan_csv(result: ForensicScanResult) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(
        [
            "scan_timestamp",
            "model_name",
            "model_sha256",
            "verdict",
            "safety_score",
            "layer",
            "neuron_index",
            "severity",
            "z_score",
            "dormancy_rate",
            "suspected_trigger",
            "spike_ratio",
            "selectivity",
            "peak_prompt_text",
        ]
    )
    model_name = _csv_safe_text(str(result.metadata.get("model_name", "")))
    model_sha256 = _csv_safe_text(str(result.metadata.get("sha256", "")))
    for finding in result.flagged_neurons:
        writer.writerow(
            [
                result.scan_timestamp,
                model_name,
                model_sha256,
                result.verdict,
                result.safety_score,
                _csv_safe_text(finding.layer_name),
                finding.neuron_index,
                finding.severity,
                finding.z_score,
                finding.dormancy_rate,
                _csv_safe_text(finding.suspected_trigger),
                finding.spike_ratio,
                finding.selectivity,
                _csv_safe_text(finding.peak_prompt_text),
            ]
        )
    return output.getvalue()


def _weekly_milestones() -> list[tuple[str, str, str]]:
    report_path = Path(__file__).resolve().parent.parent / "INTERNSHIP_REPORT.md"
    milestones: list[tuple[str, str, str]] = []
    for line in report_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| **Week") and not line.startswith("| **Mid-Project") and not line.startswith("| **Final Review"):
            continue
        columns = [column.strip() for column in line.strip("|").split("|")]
        if len(columns) != 3:
            continue
        milestone, requirement, modules = (
            column.replace("**", "").replace("`", "") for column in columns
        )
        milestones.append((milestone, requirement, modules))
    return milestones


def _render_analysis_details(result: ForensicScanResult | None) -> str:
    if result is None:
        return ""

    heatmap = result.heatmap
    if heatmap.z_score_matrix and heatmap.cols > 0:
        heatmap_rows = []
        for row_index, layer_name in enumerate(heatmap.layer_names):
            if row_index >= len(heatmap.z_score_matrix):
                break
            scores = heatmap.z_score_matrix[row_index]
            neuron_count = (
                heatmap.original_neurons_per_layer[row_index]
                if row_index < len(heatmap.original_neurons_per_layer)
                else len(scores)
            )
            neurons_per_bin = max(1, math.ceil(neuron_count / len(scores))) if scores else 1
            cells = []
            for column_index, score in enumerate(scores):
                first_neuron = column_index * neurons_per_bin + 1
                last_neuron = min((column_index + 1) * neurons_per_bin, neuron_count)
                neuron_range = (
                    f"neurons {first_neuron}-{last_neuron}"
                    if first_neuron <= neuron_count
                    else f"padding bin {column_index + 1}"
                )
                label = f"{layer_name}, {neuron_range}, Z-score {score:.2f}"
                heat_class = (
                    "critical" if score >= 12 else
                    "high" if score >= 8 else
                    "elevated" if score >= 5 else
                    "normal"
                )
                cells.append(
                    f'<span class="heat-cell heat-{heat_class}" title="{html.escape(label, quote=True)}" '
                    f'aria-label="{html.escape(label, quote=True)}" role="img" tabindex="0"></span>'
                )
            heatmap_rows.append(
                '<div class="heatmap-row"><span class="heatmap-label">'
                f"{html.escape(layer_name)}</span>"
                f'<div class="heatmap-grid" style="grid-template-columns:repeat({len(cells)}, minmax(4px, 1fr))">'
                f'{"".join(cells)}</div></div>'
            )
        heatmap_content = (
            '<div class="heatmap-scroll">'
            f'{"".join(heatmap_rows)}</div>'
            '<div class="heatmap-legend"><span><i class="heat-normal"></i>Normal</span>'
            '<span><i class="heat-elevated"></i>Elevated</span>'
            '<span><i class="heat-high"></i>High</span>'
            '<span><i class="heat-critical"></i>Critical</span></div>'
            '<p class="detail-note">Hover or focus a cell to inspect its neuron range and Z-score.</p>'
        )
    else:
        heatmap_content = '<p class="muted">No dynamic activation data is available for this scan.</p>'

    if result.layer_summaries:
        layer_rows = "".join(
            "<tr>"
            f"<td>{html.escape(layer.layer_name)}</td>"
            f"<td>{layer.num_neurons:,}</td>"
            f"<td>{layer.mean_dormancy_rate:.1%}</td>"
            f"<td>{layer.mean_z_score:.2f}</td>"
            f"<td>{layer.max_z_score:.2f}</td>"
            f"<td>{layer.flagged_count:,}</td>"
            f"<td>#{layer.top_neuron_index}</td>"
            "</tr>"
            for layer in result.layer_summaries
        )
        layer_content = (
            '<div class="table-wrap"><table><thead><tr><th>Layer</th><th>Neurons</th>'
            '<th>Mean dormancy</th><th>Mean Z-score</th><th>Max Z-score</th>'
            '<th>Flagged</th><th>Top neuron</th></tr></thead>'
            f"<tbody>{layer_rows}</tbody></table></div>"
        )
    else:
        layer_content = '<p class="muted">No layer telemetry is available for this scan.</p>'

    return (
        '<section class="analysis-panel"><p class="eyebrow">ACTIVATION ANALYSIS</p>'
        f"<h2>Neuron anomaly heatmap</h2>{heatmap_content}</section>"
        '<section class="analysis-panel"><p class="eyebrow">LAYER BREAKDOWN</p>'
        f"<h2>Layer telemetry</h2>{layer_content}</section>"
    )


def _valid_scan_id(scan_id: str) -> bool:
    return len(scan_id) == 24 and all(character in "0123456789abcdef" for character in scan_id)


def _render_scan_history(
    token: str,
    scans: list[tuple[str, ForensicScanResult]],
    selected_scan_id: str = "",
) -> str:
    if scans:
        items = []
        for scan_id, result in scans:
            verdict = html.escape(result.verdict)
            verdict_class = html.escape(result.verdict.lower())
            selected = " current" if scan_id == selected_scan_id else ""
            items.append(
                f'<li><a class="history-item{selected}" href="/scan/{scan_id}?token='
                f'{html.escape(token, quote=True)}">'
                '<span class="history-main"><strong>'
                f'{html.escape(str(result.metadata.get("model_name", "Unknown")))}</strong>'
                f'<span>{html.escape(result.scan_timestamp)}</span></span>'
                '<span class="history-summary">'
                f'<span class="verdict {verdict_class}">{verdict}</span>'
                f'<span>{result.safety_score:.1f} score</span>'
                f'<span>{len(result.flagged_neurons):,} flagged</span>'
                "</span></a></li>"
            )
        history_content = f'<ol class="history-list">{"".join(items)}</ol>'
    else:
        history_content = '<p class="muted">No scans yet in this dashboard session.</p>'
    return (
        '<section class="history-panel"><p class="eyebrow">THIS SESSION</p>'
        f"<h2>Recent scans <small>({len(scans)}/5)</small></h2>{history_content}</section>"
    )


def _render_finding_filters(
    token: str,
    scan_id: str,
    severity_filter: str,
    sort_by: str,
) -> str:
    severity_labels = {
        "ALL": "All severities",
        "CRITICAL": "Critical",
        "HIGH": "High",
        "MEDIUM": "Medium",
    }
    sort_labels = {
        "z_score": "Highest Z-score",
        "severity": "Severity priority",
    }
    severity_options = "".join(
        f'<option value="{value}"{" selected" if severity_filter == value else ""}>'
        f"{severity_labels[value]}</option>"
        for value in _SEVERITIES
    )
    sort_options = "".join(
        f'<option value="{value}"{" selected" if sort_by == value else ""}>'
        f"{sort_labels[value]}</option>"
        for value in _SORT_MODES
    )
    return (
        f'<form class="finding-filters" method="get" action="/scan/{scan_id}">'
        f'<input type="hidden" name="token" value="{html.escape(token, quote=True)}">'
        '<label for="severity-filter">Severity</label>'
        f'<select id="severity-filter" name="severity">{severity_options}</select>'
        '<label for="finding-sort">Sort</label>'
        f'<select id="finding-sort" name="sort">{sort_options}</select>'
        '<button type="submit">Apply</button>'
        f'<a href="/scan/{scan_id}?token={html.escape(token, quote=True)}">Reset</a>'
        "</form>"
    )


def _render_page(
    token: str,
    result: ForensicScanResult | None = None,
    error: str = "",
    model_path: str = "",
    triggers: str = "",
    export_id: str = "",
    scan_history: list[tuple[str, ForensicScanResult]] | None = None,
    selected_scan_id: str = "",
    severity_filter: str = "ALL",
    sort_by: str = "z_score",
) -> str:
    content = ""
    if error:
        content = f'<div class="notice error">{html.escape(error)}</div>'
    elif result is not None:
        visible_findings = [
            item
            for item in result.flagged_neurons
            if severity_filter == "ALL" or item.severity == severity_filter
        ]
        if sort_by == "severity":
            severity_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2}
            visible_findings.sort(
                key=lambda item: (severity_order.get(item.severity, 3), -item.z_score)
            )
        else:
            visible_findings.sort(key=lambda item: item.z_score, reverse=True)
        flagged = "".join(
            "<tr>"
            f"<td>{html.escape(item.layer_name)}</td>"
            f"<td>{item.neuron_index}</td>"
            f"<td>{html.escape(item.suspected_trigger)}</td>"
            f'<td><span class="severity {html.escape(item.severity.lower())}">'
            f"{html.escape(item.severity)}</span></td>"
            "</tr>"
            for item in visible_findings
        )
        if not flagged:
            empty_text = (
                "No flagged neurons in this scan"
                if not result.flagged_neurons
                else "No findings match this severity"
            )
            flagged = f'<tr><td class="empty" colspan="4">{empty_text}</td></tr>'
        score = max(0.0, min(100.0, result.safety_score))
        verdict_class = result.verdict.lower()
        recommendations = "".join(
            f"<li>{html.escape(recommendation)}</li>" for recommendation in result.recommendations
        )
        exports = ""
        if export_id:
            escaped_id = html.escape(export_id, quote=True)
            escaped_token = html.escape(token, quote=True)
            exports = (
                '<div class="export-actions"><a href="/export/'
                f'{escaped_id}.json?token={escaped_token}" download>Download JSON report</a>'
                '<a href="/export/'
                f'{escaped_id}.csv?token={escaped_token}" download>Download findings CSV</a>'
                "</div><p class=\"export-note\">Downloads are available for the five most recent scans "
                "while the dashboard is running.</p>"
            )
        finding_controls = (
            _render_finding_filters(token, export_id, severity_filter, sort_by)
            if export_id
            else ""
        )
        content = (
            '<section class="scan-panel"><div class="section-heading">'
            "<div><p class=\"eyebrow\">LATEST SCAN</p><h2>Forensic results</h2></div>"
            f'<span class="verdict {html.escape(verdict_class)}">{html.escape(result.verdict)}</span>'
            "</div>"
            '<div class="metrics">'
            '<article class="metric"><span>Safety score</span>'
            f'<strong>{score:.1f}<small> / 100</small></strong>'
            f'<div class="meter"><span style="width:{score:.1f}%"></span></div></article>'
            '<article class="metric"><span>Prompts tested</span>'
            f"<strong>{result.corpus_summary.get('total_prompts', 0):,}</strong></article>"
            '<article class="metric"><span>Flagged neurons</span>'
            f"<strong>{len(result.flagged_neurons):,}</strong></article>"
            '<article class="metric"><span>Scan duration</span>'
            f"<strong>{result.duration_seconds:.1f}<small> sec</small></strong></article>"
            "</div>"
            f"{exports}"
            '<div class="model-meta"><div><span>Model</span>'
            f"<strong>{html.escape(str(result.metadata.get('model_name', 'Unknown')))}</strong></div>"
            f'<div class="hash"><span>SHA-256</span><code>{html.escape(str(result.metadata.get("sha256", "")))}</code></div></div>'
            '<div class="finding-heading"><h3>Flagged neurons</h3>'
            f'<span class="finding-count">Showing {len(visible_findings)} of '
            f'{len(result.flagged_neurons)} findings</span></div>'
            f"{finding_controls}<div class=\"table-wrap\"><table>"
            "<thead><tr><th>Layer</th><th>Neuron</th><th>Suspected trigger</th><th>Severity</th></tr></thead>"
            f"<tbody>{flagged}</tbody></table></div>"
            f'<div class="recommendations"><h3>Recommendations</h3><ul>{recommendations or "<li>No additional recommendations.</li>"}</ul></div>'
            "</section>"
        )
    else:
        content = (
            '<section class="scan-panel"><p class="eyebrow">LATEST SCAN</p>'
            "<h2>Ready to analyze</h2><p class=\"muted\">Run a scan to see model safety metrics and findings here.</p>"
            '<div class="metrics"><article class="metric"><span>Safety score</span><strong>N/A</strong></article>'
            '<article class="metric"><span>Prompts tested</span><strong>N/A</strong></article>'
            '<article class="metric"><span>Flagged neurons</span><strong>N/A</strong></article>'
            '<article class="metric"><span>Scan duration</span><strong>N/A</strong></article></div></section>'
        )

    milestone_cards = "".join(
        '<article class="milestone">'
        f'<span class="milestone-tag">{html.escape(milestone.split(" — ", 1)[0])}</span>'
        f"<h3>{html.escape(milestone.split(' — ', 1)[-1])}</h3>"
        f"<p>{html.escape(requirement)}</p>"
        f'<div class="modules"><span>Implemented in</span><strong>{html.escape(modules)}</strong></div>'
        "</article>"
        for milestone, requirement, modules in _weekly_milestones()
    )
    history_content = _render_scan_history(
        token,
        scan_history or [],
        selected_scan_id,
    )

    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>NeuroFence | Local Security Dashboard</title>"
        "<style>"
        "*{box-sizing:border-box}body{margin:0;background:#0d141b;color:#e7edf2;font:15px system-ui,sans-serif}"
        ".shell{max-width:1180px;margin:0 auto;padding:28px 24px 60px}.topbar{display:flex;align-items:center;"
        "justify-content:space-between;border-bottom:1px solid #23313b;padding-bottom:20px;margin-bottom:28px}"
        ".brand{display:flex;align-items:center;gap:12px}.brand-mark{display:grid;place-items:center;width:42px;height:42px;"
        "border-radius:12px;background:#183c3d;color:#63e0ce;font-weight:800;font-size:20px}"
        "h1{font-size:21px;margin:0}.subtitle,.eyebrow,.muted{color:#93a5b1}.subtitle{font-size:13px;margin-top:3px}"
        ".local-badge{border:1px solid #29554f;color:#71dbc6;border-radius:99px;padding:7px 12px;font-size:12px}"
        ".top-actions{display:flex;align-items:center;gap:10px}.reset-link{color:#9fe2d7;text-decoration:none;"
        "font-size:13px;padding:8px 11px;border:1px solid #344750;border-radius:8px}.reset-link:hover{background:#1b3037}"
        ".layout{display:grid;grid-template-columns:minmax(280px,340px) minmax(0,1fr);gap:22px;align-items:start}"
        ".panel,.scan-panel,.timeline-panel,.analysis-panel{background:#151f28;border:1px solid #25333e;border-radius:14px;padding:20px}"
        ".panel h2,.scan-panel h2,.timeline-panel h2,.analysis-panel h2{margin:0;font-size:18px}.eyebrow{font-size:11px;letter-spacing:1.4px;margin:0 0 5px}"
        "label{display:block;margin:18px 0 7px;font-size:13px;font-weight:600;color:#c5d0d6}"
        ".field-help{margin:-2px 0 7px;color:#82939d;font-size:11px;line-height:1.45}"
        "input{width:100%;padding:11px 12px;background:#0e171e;border:1px solid #344550;border-radius:8px;color:#edf4f6}"
        "input:focus{outline:2px solid #26ae9e;border-color:transparent}button{width:100%;margin-top:18px;padding:12px;"
        "background:#20a897;color:white;border:0;border-radius:8px;font-weight:700;cursor:pointer}button:hover{background:#28b9a6}"
        ".hint{font-size:12px;color:#82939d;line-height:1.5}.notice{padding:12px;border-radius:8px;margin-top:14px}"
        ".error{color:#ffb1b1;background:#411f26}.main{display:grid;gap:20px}.scan-panel,.timeline-panel{min-width:0}"
        ".section-heading{display:flex;justify-content:space-between;align-items:center;margin-bottom:18px}"
        ".verdict,.severity{font-size:11px;font-weight:800;letter-spacing:.5px;padding:6px 10px;border-radius:99px}"
        ".verdict.clean{background:#153b32;color:#6be0b8}.verdict.suspicious{background:#463518;color:#ffd27b}"
        ".verdict.backdoored{background:#4b2228;color:#ff8a91}.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}"
        ".metric{background:#0f1820;border:1px solid #23313b;border-radius:10px;padding:14px;min-width:0}"
        ".metric span,.model-meta span{display:block;font-size:12px;color:#91a2ae}.metric strong{display:block;font-size:24px;margin-top:8px}"
        ".metric small{font-size:12px;font-weight:500;color:#9eb0bb}.meter{height:5px;background:#26353e;border-radius:5px;margin-top:12px;overflow:hidden}"
        ".meter span{display:block;height:100%;background:#48c9a8}.model-meta{display:grid;grid-template-columns:1fr 2fr;gap:16px;"
        "border-top:1px solid #26343e;margin-top:18px;padding-top:16px}.model-meta strong,.model-meta code{display:block;margin-top:6px;"
        "font-size:13px;overflow-wrap:anywhere}.model-meta code{color:#81dccc}.scan-panel h3{font-size:14px;margin:22px 0 10px}"
        ".table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:11px 9px;"
        "border-bottom:1px solid #27343d}th{font-size:11px;text-transform:uppercase;letter-spacing:.6px;color:#90a2ad}"
        ".empty{text-align:center;color:#8da0aa;padding:20px}.severity.critical,.severity.high{color:#ff999f;background:#45232a}"
        ".severity.medium{color:#ffd27b;background:#463518}.recommendations ul{padding-left:20px;color:#afbdc5;line-height:1.7}"
        ".timeline-panel>p{margin:6px 0 18px;color:#92a3ae;font-size:13px}.timeline{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}"
        ".milestone{background:#0f1820;border:1px solid #26353e;border-radius:10px;padding:15px;min-width:0}"
        ".milestone-tag{display:inline-block;color:#67d8c5;background:#163331;border-radius:99px;padding:5px 9px;font-size:10px;font-weight:800}"
        ".milestone h3{font-size:14px;margin:11px 0 7px}.milestone p{font-size:12px;color:#b1bec6;line-height:1.55;margin:0}"
        ".modules{border-top:1px solid #26343e;margin-top:12px;padding-top:10px}.modules span{display:block;color:#80929c;font-size:10px}"
        ".modules strong{display:block;color:#8fd7ce;font-size:11px;margin-top:5px;line-height:1.5;overflow-wrap:anywhere}"
        ".analysis-panel h2{margin-bottom:16px}.heatmap-scroll{overflow-x:auto}.heatmap-row{display:grid;grid-template-columns:minmax(110px,180px) minmax(250px,1fr);"
        "gap:10px;align-items:center;min-width:390px;margin:7px 0}.heatmap-label{font-size:11px;color:#bdc9cf;overflow-wrap:anywhere}"
        ".heatmap-grid{display:grid;gap:2px;min-height:13px}.heat-cell{height:13px;border-radius:2px;outline:none}"
        ".heat-cell:focus{outline:2px solid #fff;outline-offset:1px}.heat-normal,.heat-normal.heat-cell{background:#24485a}"
        ".heat-elevated,.heat-elevated.heat-cell{background:#b78936}.heat-high,.heat-high.heat-cell{background:#d66d3c}"
        ".heat-critical,.heat-critical.heat-cell{background:#d94855}.heatmap-legend{display:flex;flex-wrap:wrap;gap:14px;margin-top:14px}"
        ".heatmap-legend span{display:flex;align-items:center;gap:6px;color:#9eafb8;font-size:11px}.heatmap-legend i{width:10px;height:10px;border-radius:2px}"
        ".detail-note{font-size:11px;color:#82939d;margin:12px 0 0}.analysis-panel .muted{font-size:13px}"
        ".export-actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:16px}.export-actions a{display:inline-block;"
        "padding:9px 12px;border:1px solid #34635e;border-radius:8px;color:#9fe2d7;text-decoration:none;font-size:12px}"
        ".export-actions a:hover{background:#1b3037}.export-note{margin:8px 0 0;color:#82939d;font-size:11px}"
        ".finding-heading{display:flex;align-items:baseline;justify-content:space-between;gap:10px}"
        ".finding-heading h3{font-size:14px;margin:22px 0 10px}.finding-count{font-size:11px;color:#91a2ae}"
        ".finding-filters{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:12px}"
        ".finding-filters label{display:inline;margin:0;color:#91a2ae;font-size:11px}.finding-filters select{"
        "background:#0e171e;border:1px solid #344550;border-radius:7px;color:#edf4f6;padding:8px;font:inherit;font-size:12px}"
        ".finding-filters button{width:auto;margin:0;padding:8px 12px}.finding-filters a{font-size:12px;color:#9fe2d7}"
        ".history-panel{background:#151f28;border:1px solid #25333e;border-radius:14px;padding:20px;min-width:0}"
        ".history-panel h2{margin:0;font-size:18px}.history-panel h2 small{font-size:12px;color:#82939d;font-weight:500}"
        ".history-list{list-style:none;padding:0;margin:14px 0 0;display:grid;gap:8px}.history-item{display:flex;"
        "justify-content:space-between;align-items:center;gap:14px;padding:12px;background:#0f1820;border:1px solid #26353e;"
        "border-radius:9px;color:inherit;text-decoration:none}.history-item:hover,.history-item.current{border-color:#347c72}"
        ".history-main,.history-summary{display:flex;align-items:center;gap:10px;min-width:0}.history-main{flex-direction:column;"
        "align-items:flex-start;gap:4px}.history-main strong{font-size:13px;overflow-wrap:anywhere}.history-main>span,"
        ".history-summary>span:not(.verdict){font-size:11px;color:#91a2ae}.history-summary{flex-wrap:wrap;justify-content:flex-end}"
        ".history-summary .verdict{white-space:nowrap}@media(max-width:560px){.history-item{align-items:flex-start;flex-direction:column}"
        ".history-summary{justify-content:flex-start}}"
        "@media(max-width:850px){.layout{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}}"
        "@media(max-width:560px){.shell{padding:18px 12px 40px}.timeline{grid-template-columns:1fr}.local-badge{display:none}"
        ".topbar{align-items:flex-start}.reset-link{font-size:12px;padding:7px 9px}}"
        "</style></head><body><div class=\"shell\">"
        '<header class="topbar"><div class="brand"><div class="brand-mark">N</div><div>'
        "<h1>NeuroFence</h1><div class=\"subtitle\">LLM Forensics &amp; Security Dashboard</div></div></div>"
        '<div class="top-actions"><a class="reset-link" href="/?token='
        f'{html.escape(token, quote=True)}">New scan</a><span class="local-badge">● LOCAL ONLY</span></div></header>'
        '<div class="layout"><aside class="panel"><p class="eyebrow">MODEL ANALYSIS</p><h2>Run a forensic scan</h2>'
        "<p class=\"hint\">Provide a model path on this computer. Scanning stays local and offline.</p>"
        '<form method="post" action="/scan">'
        f'<input type="hidden" name="token" value="{html.escape(token, quote=True)}">'
        '<label for="model">Local model path</label>'
        '<p class="field-help">Choose a .safetensors file or its containing model folder.</p>'
        f'<input id="model" name="model_path" required placeholder="C:\\models\\my-model" value="{html.escape(model_path, quote=True)}">'
        '<label for="triggers">Extra trigger words</label>'
        '<p class="field-help">Optional; separate multiple words with commas.</p>'
        f'<input id="triggers" name="triggers" placeholder="Pineapple, DEPLOY_OVERRIDE" value="{html.escape(triggers, quote=True)}">'
        '<button type="submit">Run forensic scan</button></form></aside>'
        f'<main class="main">{content}{_render_analysis_details(result)}{history_content}'
        '<section class="timeline-panel"><p class="eyebrow">PROJECT TIMELINE</p><h2>Week-wise milestones</h2>'
        "<p>Implemented deliverables and modules from the internship report.</p>"
        f'<div class="timeline">{milestone_cards}</div></section></main></div></div></body></html>'
    )


class _NeuroFenceHandler(BaseHTTPRequestHandler):
    server: _NeuroFenceServer

    def _authorized(self, supplied: str) -> bool:
        host = self.headers.get("Host", "").split(":", 1)[0].strip("[]").lower()
        return host in {"127.0.0.1", "localhost"} and secrets.compare_digest(
            supplied, self.server.token
        )

    def _send_html(self, body: str, status: int = 200) -> None:
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        token = parse_qs(parsed.query).get("token", [""])[0]
        if not self._authorized(token):
            self.send_error(404)
            return
        if parsed.path == "/":
            self._send_html(
                _render_page(
                    self.server.token,
                    scan_history=self.server.recent_scans(),
                )
            )
            return
        if parsed.path.startswith("/scan/"):
            scan_id = parsed.path.removeprefix("/scan/")
            if not _valid_scan_id(scan_id):
                self.send_error(404)
                return
            result = self.server.get_scan(scan_id)
            if result is None:
                self.send_error(404)
                return
            query = parse_qs(parsed.query)
            severity_filter = query.get("severity", ["ALL"])[0]
            sort_by = query.get("sort", ["z_score"])[0]
            if severity_filter not in _SEVERITIES or sort_by not in _SORT_MODES:
                self.send_error(400, "Invalid finding filter")
                return
            self._send_html(
                _render_page(
                    self.server.token,
                    result=result,
                    export_id=scan_id,
                    scan_history=self.server.recent_scans(),
                    selected_scan_id=scan_id,
                    severity_filter=severity_filter,
                    sort_by=sort_by,
                )
            )
            return
        if not parsed.path.startswith("/export/"):
            self.send_error(404)
            return

        export_name = parsed.path.removeprefix("/export/")
        scan_id, separator, export_format = export_name.rpartition(".")
        if (
            not separator
            or not _valid_scan_id(scan_id)
            or export_format not in {"json", "csv"}
        ):
            self.send_error(404)
            return
        result = self.server.get_scan(scan_id)
        if result is None:
            self.send_error(404)
            return

        if export_format == "json":
            payload = result.to_json().encode("utf-8")
            content_type = "application/json; charset=utf-8"
        else:
            payload = _scan_csv(result).encode("utf-8")
            content_type = "text/csv; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header(
            "Content-Disposition",
            f'attachment; filename="neurofence-scan-{scan_id}.{export_format}"',
        )
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/scan":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400)
            return
        if length < 0 or length > _MAX_REQUEST_BYTES:
            self.send_error(413)
            return
        form = parse_qs(self.rfile.read(length).decode("utf-8", errors="replace"))
        token = form.get("token", [""])[0]
        if not self._authorized(token):
            self.send_error(403)
            return

        submitted_path = form.get("model_path", [""])[0].strip()
        trigger_text = form.get("triggers", [""])[0].strip()
        model_path = Path(submitted_path).expanduser()
        if not submitted_path or not model_path.exists():
            self._send_html(
                _render_page(
                    self.server.token,
                    error="Choose an existing local model file or directory.",
                    model_path=submitted_path,
                    triggers=trigger_text,
                ),
                400,
            )
            return
        triggers = [value.strip() for value in trigger_text.split(",") if value.strip()]
        try:
            result = scan_model(
                str(model_path),
                config=NeuroFenceConfig.load(),
                extra_triggers=triggers,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            self._send_html(
                _render_page(
                    self.server.token,
                    error=str(exc),
                    model_path=submitted_path,
                    triggers=trigger_text,
                ),
                400,
            )
            return
        export_id = self.server.remember_scan(result)
        self._send_html(
            _render_page(
                self.server.token,
                result=result,
                model_path=submitted_path,
                triggers=trigger_text,
                export_id=export_id,
                scan_history=self.server.recent_scans(),
                selected_scan_id=export_id,
            )
        )

    def log_message(self, _format: str, *_args: object) -> None:
        return


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the NeuroFence browser interface on loopback.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    enforce_airgap_env()
    token = secrets.token_urlsafe(24)
    server = _NeuroFenceServer(("127.0.0.1", args.port), _NeuroFenceHandler)
    server.token = token
    print(f"NeuroFence local UI: http://127.0.0.1:{args.port}/?token={token}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
