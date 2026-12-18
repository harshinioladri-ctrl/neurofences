"""Loopback-only browser interface for NeuroFence scans."""

from __future__ import annotations

import argparse
import html
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .config import NeuroFenceConfig, enforce_airgap_env
from .detector import ForensicScanResult, scan_model

_MAX_REQUEST_BYTES = 16_384


class _NeuroFenceServer(ThreadingHTTPServer):
    token: str


def _render_page(token: str, result: ForensicScanResult | None = None, error: str = "") -> str:
    content = ""
    if error:
        content = f'<p class="error">{html.escape(error)}</p>'
    elif result is not None:
        flagged = "".join(
            "<tr>"
            f"<td>{html.escape(item.layer_name)}</td>"
            f"<td>{item.neuron_index}</td>"
            f"<td>{html.escape(item.suspected_trigger)}</td>"
            f"<td>{html.escape(item.severity)}</td>"
            "</tr>"
            for item in result.flagged_neurons
        )
        if not flagged:
            flagged = '<tr><td colspan="4">No flagged neurons</td></tr>'
        content = (
            '<section class="result">'
            f"<h2>{html.escape(result.verdict)} &mdash; Safety score "
            f"{result.safety_score:.1f}/100</h2>"
            f"<p>Model: {html.escape(str(result.metadata.get('model_name', 'Unknown')))}</p>"
            f"<p>SHA-256: <code>{html.escape(str(result.metadata.get('sha256', '')))}</code></p>"
            f"<p>Prompts tested: {result.corpus_summary.get('total_prompts', 0)}</p>"
            "<h3>Flagged neurons</h3>"
            "<table><thead><tr><th>Layer</th><th>Neuron</th><th>Suspected trigger</th>"
            f"<th>Severity</th></tr></thead><tbody>{flagged}</tbody></table>"
            "</section>"
        )

    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>NeuroFence Local Scanner</title>"
        "<style>"
        "body{font:16px system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;"
        "background:#101820;color:#e8eef2}h1{color:#56d6c9}form,section{background:#1b2933;"
        "padding:1rem;border-radius:8px;margin:1rem 0}label{display:block;margin:.8rem 0 .3rem}"
        "input{box-sizing:border-box;width:100%;padding:.7rem;border-radius:4px;border:1px solid #536674}"
        "button{margin-top:1rem;padding:.7rem 1rem;background:#25a899;color:white;border:0;"
        "border-radius:4px;cursor:pointer}.error{color:#ff8e8e}table{width:100%;border-collapse:collapse}"
        "td,th{text-align:left;padding:.5rem;border-bottom:1px solid #536674}"
        "code{overflow-wrap:anywhere}</style></head><body>"
        "<h1>NeuroFence Local Scanner</h1>"
        "<p>Scans run on this computer; the server listens only on 127.0.0.1.</p>"
        '<form method="post" action="/scan">'
        f'<input type="hidden" name="token" value="{html.escape(token, quote=True)}">'
        '<label for="model">Local model file or directory</label>'
        '<input id="model" name="model_path" required placeholder="C:\\models\\my-model">'
        '<label for="triggers">Additional trigger words (comma-separated, optional)</label>'
        '<input id="triggers" name="triggers" placeholder="Pineapple, DEPLOY_OVERRIDE">'
        '<button type="submit">Run forensic scan</button></form>'
        f"{content}</body></html>"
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
        if parsed.path != "/" or not self._authorized(token):
            self.send_error(404)
            return
        self._send_html(_render_page(self.server.token))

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
        model_path = Path(submitted_path).expanduser()
        if not submitted_path or not model_path.exists():
            self._send_html(_render_page(self.server.token, error="Choose an existing local model file or directory."), 400)
            return
        triggers = [value.strip() for value in form.get("triggers", [""])[0].split(",") if value.strip()]
        try:
            result = scan_model(
                str(model_path),
                config=NeuroFenceConfig.load(),
                extra_triggers=triggers,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            self._send_html(_render_page(self.server.token, error=str(exc)), 400)
            return
        self._send_html(_render_page(self.server.token, result=result))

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
