"""Tests for the loopback browser interface."""

from __future__ import annotations

import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from neurofence.web import _NeuroFenceHandler, _NeuroFenceServer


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
        self.assertIn("NeuroFence Local Scanner", page)
        self.assertIn('name="model_path"', page)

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
