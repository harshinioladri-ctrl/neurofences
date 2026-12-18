"""Tests for the loopback browser interface."""

from __future__ import annotations

import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from neurofence.detector import ForensicScanResult, HeatmapPayload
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
            layer_summaries=[],
            flagged_neurons=[],
            heatmap=HeatmapPayload([], [], 1, 0, [], [], [], []),
        )
        page = _render_page("test-token", result=result)
        self.assertIn("Safety score", page)
        self.assertIn("Prompts tested", page)
        self.assertIn("Flagged neurons", page)
        self.assertIn("abc123", page)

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
