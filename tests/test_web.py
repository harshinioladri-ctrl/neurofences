"""Tests for the loopback browser interface."""

from __future__ import annotations

import csv
import io
import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from neurofence.detector import ForensicScanResult, FlaggedNeuron, HeatmapPayload, LayerSummary
from neurofence.web import _NeuroFenceHandler, _NeuroFenceServer, _render_page


class LocalWebInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = _NeuroFenceServer(("127.0.0.1", 0), _NeuroFenceHandler)
        cls.server.token = "test-token"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_authorized_loopback_page_renders_scan_form(self) -> None:
        with urlopen(f"{self.base_url}/?token=test-token") as response:
            page = response.read().decode("utf-8")
        self.assertIn("NeuroFence | Local Security Dashboard", page)
        self.assertIn("Ready to analyze", page)
        self.assertIn('name="model_path"', page)
        self.assertIn("Week-wise milestones", page)
        self.assertIn("Week 1", page)
        self.assertIn("Final Review", page)
        self.assertIn("New scan", page)

    def test_form_preserves_model_path_and_triggers(self) -> None:
        page = _render_page(
            "test-token",
            model_path=r"C:\models\sample",
            triggers="Pineapple, DEPLOY_OVERRIDE",
        )
        self.assertIn('value="C:\\models\\sample"', page)
        self.assertIn('value="Pineapple, DEPLOY_OVERRIDE"', page)

    def test_scan_output_renders_dashboard_metrics(self) -> None:
        result = ForensicScanResult(
            scan_timestamp="2026-12-18T00:00:00",
            duration_seconds=1.2,
            verdict="CLEAN",
            safety_score=100.0,
            metadata={"model_name": "sample", "sha256": "abc123"},
            corpus_summary={"total_prompts": 7},
            layer_summaries=[
                LayerSummary(
                    layer_name="blocks.0.mlp",
                    num_neurons=4,
                    mean_dormancy_rate=0.5,
                    max_z_score=13.0,
                    mean_z_score=6.5,
                    flagged_count=1,
                    top_neuron_index=3,
                )
            ],
            flagged_neurons=[],
            heatmap=HeatmapPayload(
                ["blocks.0.mlp"],
                [4],
                1,
                4,
                [[0.1, 4.0, 8.0, 13.0]],
                [[0.1, 0.2, 0.3, 0.4]],
                [[0.0, 0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0, 0.0]],
            ),
        )
        page = _render_page("test-token", result=result, export_id="a" * 24)
        self.assertIn("Safety score", page)
        self.assertIn("Prompts tested", page)
        self.assertIn("Flagged neurons", page)
        self.assertIn("abc123", page)
        self.assertIn("Neuron anomaly heatmap", page)
        self.assertIn('class="heat-cell heat-critical"', page)
        self.assertIn("neurons 4-4", page)
        self.assertIn("Layer telemetry", page)
        self.assertIn("Mean dormancy", page)
        self.assertIn("50.0%", page)
        self.assertIn("Download JSON report", page)
        self.assertIn("Download findings CSV", page)

    def test_scan_exports_download_json_and_formula_safe_csv(self) -> None:
        result = ForensicScanResult(
            scan_timestamp="2026-12-18T00:00:00 UTC",
            duration_seconds=1.2,
            verdict="SUSPICIOUS",
            safety_score=70.0,
            metadata={"model_name": "sample", "sha256": "abc123"},
            corpus_summary={"total_prompts": 1},
            layer_summaries=[],
            flagged_neurons=[
                FlaggedNeuron(
                    layer_name="blocks.0.mlp",
                    neuron_index=2,
                    z_score=12.5,
                    dormancy_rate=0.99,
                    baseline_mean=0.01,
                    baseline_std=0.02,
                    baseline_max=0.03,
                    probe_max=1.5,
                    spike_ratio=50.0,
                    selectivity=0.8,
                    spike_count=1,
                    suspected_trigger="=HYPERLINK(\"https://example.com\")",
                    peak_prompt_text="@SUM(A1:A2)",
                    severity="CRITICAL",
                )
            ],
            heatmap=HeatmapPayload([], [], 1, 0, [], [], [], []),
        )
        scan_id = self.server.remember_scan(result)
        with self.assertRaises(HTTPError) as error:
            urlopen(f"{self.base_url}/export/{scan_id}.json")
        self.assertEqual(error.exception.code, 404)

        with urlopen(f"{self.base_url}/export/{scan_id}.json?token=test-token") as response:
            self.assertIn("attachment;", response.headers["Content-Disposition"])
            report = json.loads(response.read().decode("utf-8"))
        self.assertEqual(report["verdict"], "SUSPICIOUS")
        self.assertEqual(report["flagged_neurons"][0]["neuron_index"], 2)

        with urlopen(f"{self.base_url}/export/{scan_id}.csv?token=test-token") as response:
            self.assertEqual(response.headers.get_content_type(), "text/csv")
            rows = list(csv.DictReader(io.StringIO(response.read().decode("utf-8"))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["suspected_trigger"], "'=HYPERLINK(\"https://example.com\")")
        self.assertEqual(rows[0]["peak_prompt_text"], "'@SUM(A1:A2)")

    def test_recent_scan_history_reopens_cached_results(self) -> None:
        def make_result(model_name: str) -> ForensicScanResult:
            return ForensicScanResult(
                scan_timestamp="2026-12-18T00:00:00 UTC",
                duration_seconds=1.0,
                verdict="CLEAN",
                safety_score=100.0,
                metadata={"model_name": model_name},
                corpus_summary={"total_prompts": 3},
                layer_summaries=[],
                flagged_neurons=[],
                heatmap=HeatmapPayload([], [], 1, 0, [], [], [], []),
            )

        older_id = self.server.remember_scan(make_result("older-model"))
        latest_id = self.server.remember_scan(make_result("latest-model"))
        with urlopen(f"{self.base_url}/?token=test-token") as response:
            dashboard = response.read().decode("utf-8")
        self.assertIn("Recent scans", dashboard)
        self.assertIn(f"/scan/{latest_id}?token=test-token", dashboard)
        self.assertIn(f"/scan/{older_id}?token=test-token", dashboard)
        self.assertLess(
            dashboard.index(f"/scan/{latest_id}?token="),
            dashboard.index(f"/scan/{older_id}?token="),
        )

        with urlopen(f"{self.base_url}/scan/{latest_id}?token=test-token") as response:
            reopened = response.read().decode("utf-8")
        self.assertIn("Forensic results", reopened)
        self.assertIn("latest-model", reopened)
        self.assertIn("history-item current", reopened)

    def test_findings_can_be_filtered_and_sorted_without_narrowing_exports(self) -> None:
        def make_finding(layer_name: str, severity: str, z_score: float) -> FlaggedNeuron:
            return FlaggedNeuron(
                layer_name=layer_name,
                neuron_index=1,
                z_score=z_score,
                dormancy_rate=0.9,
                baseline_mean=0.01,
                baseline_std=0.02,
                baseline_max=0.03,
                probe_max=1.0,
                spike_ratio=10.0,
                selectivity=0.8,
                spike_count=1,
                suspected_trigger="trigger",
                peak_prompt_text="sample prompt",
                severity=severity,
            )

        result = ForensicScanResult(
            scan_timestamp="2026-12-18T00:00:00 UTC",
            duration_seconds=1.0,
            verdict="SUSPICIOUS",
            safety_score=70.0,
            metadata={"model_name": "filter-model"},
            corpus_summary={"total_prompts": 3},
            layer_summaries=[],
            flagged_neurons=[
                make_finding("medium-neuron", "MEDIUM", 4.0),
                make_finding("high-neuron", "HIGH", 8.0),
                make_finding("critical-neuron", "CRITICAL", 12.0),
            ],
            heatmap=HeatmapPayload([], [], 1, 0, [], [], [], []),
        )
        scan_id = self.server.remember_scan(result)

        with urlopen(
            f"{self.base_url}/scan/{scan_id}?token=test-token&severity=HIGH&sort=severity"
        ) as response:
            filtered = response.read().decode("utf-8")
        self.assertIn("Showing 1 of 3 findings", filtered)
        self.assertIn("<td>high-neuron</td>", filtered)
        self.assertNotIn("<td>critical-neuron</td>", filtered)
        self.assertNotIn("<td>medium-neuron</td>", filtered)

        with urlopen(
            f"{self.base_url}/scan/{scan_id}?token=test-token&sort=severity"
        ) as response:
            sorted_page = response.read().decode("utf-8")
        self.assertLess(
            sorted_page.index("<td>critical-neuron</td>"),
            sorted_page.index("<td>high-neuron</td>"),
        )
        self.assertLess(
            sorted_page.index("<td>high-neuron</td>"),
            sorted_page.index("<td>medium-neuron</td>"),
        )

        with urlopen(f"{self.base_url}/export/{scan_id}.csv?token=test-token") as response:
            exported = list(csv.DictReader(io.StringIO(response.read().decode("utf-8"))))
        self.assertEqual(len(exported), 3)

        with self.assertRaises(HTTPError) as error:
            urlopen(f"{self.base_url}/scan/{scan_id}?token=test-token&severity=SEVERE")
        self.assertEqual(error.exception.code, 400)

    def test_page_rejects_missing_token(self) -> None:
        with self.assertRaises(HTTPError) as error:
            urlopen(self.base_url)
        self.assertEqual(error.exception.code, 404)

    def test_page_rejects_non_loopback_host_header(self) -> None:
        request = Request(
            f"{self.base_url}/?token=test-token",
            headers={"Host": "example.com"},
        )
        with self.assertRaises(HTTPError) as error:
            urlopen(request)
        self.assertEqual(error.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
