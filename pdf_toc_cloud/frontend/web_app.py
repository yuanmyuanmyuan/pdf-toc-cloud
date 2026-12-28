from __future__ import annotations

from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse
import webbrowser

from pdf_toc_cloud.frontend.web_state import WebAppController

def _resolve_web_static_dir() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "pdf_toc_cloud" / "frontend" / "web_static"
        if bundled.is_dir():
            return bundled
    return Path(__file__).resolve().parent / "web_static"


WEB_STATIC_DIR = _resolve_web_static_dir()

_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
}


def _pick_via_tkinter(kind: str) -> str | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        try:
            if kind == "pdf":
                picked = filedialog.askopenfilename(
                    title="选择 PDF 文件",
                    filetypes=[("PDF Files", "*.pdf"), ("All Files", "*.*")],
                )
            else:
                picked = filedialog.askdirectory(title="选择目录")
            return str(picked) if picked else None
        finally:
            root.destroy()
    except Exception:
        return None


def _make_webview_picker(window_holder: list[Any]) -> Callable[[str], str | None]:
    def _pick(kind: str) -> str | None:
        win = window_holder[0] if window_holder else None
        if win is not None:
            try:
                import webview

                if hasattr(webview, "FileDialog"):
                    dialog_type = webview.FileDialog.OPEN if kind == "pdf" else webview.FileDialog.FOLDER
                else:
                    dialog_type = webview.OPEN_DIALOG if kind == "pdf" else webview.FOLDER_DIALOG

                if kind == "pdf":
                    result = win.create_file_dialog(dialog_type, file_types=("PDF Files (*.pdf)",))
                else:
                    result = win.create_file_dialog(dialog_type)
                if isinstance(result, (list, tuple)) and result:
                    return str(result[0])
                if isinstance(result, str) and result:
                    return result
                return None
            except Exception:
                return _pick_via_tkinter(kind)
        return _pick_via_tkinter(kind)

    return _pick


def create_web_server(
    controller: WebAppController,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    dialog_picker: Callable[[str], str | None] | None = None,
    has_native_dialog: bool = True,
) -> tuple[ThreadingHTTPServer, str]:
    """Create the local HTTP + SSE server backing the WebView/browser UI."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(
            self,
            data: bytes,
            *,
            content_type: str,
            status: int = HTTPStatus.OK,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj: Any, *, status: int = HTTPStatus.OK) -> None:
            payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(payload, content_type="application/json; charset=utf-8", status=status)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("请求体必须是 JSON 对象")
            return data

        def _serve_static(self, filename: str) -> None:
            if not filename or "/" in filename or "\\" in filename or ".." in filename:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            static_root = WEB_STATIC_DIR.resolve()
            target = (static_root / filename).resolve()
            if target.parent != static_root or not target.is_file():
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            mime = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
            self._send_bytes(target.read_bytes(), content_type=mime)

        def _serve_sse(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            try:
                snap = controller.get_snapshot()
                last_version = int(snap["version"])
                self.wfile.write(f"data: {json.dumps(snap, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
                last_push = time.monotonic()

                while True:
                    updated = controller.wait_for_update(last_version, timeout=15.0)
                    if updated is None:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    now = time.monotonic()
                    gap = 0.2 - (now - last_push)
                    if gap > 0:
                        time.sleep(gap)
                        updated = controller.get_snapshot()
                    last_version = int(updated["version"])
                    last_push = time.monotonic()
                    self.wfile.write(f"data: {json.dumps(updated, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._serve_static("index.html")
                return
            if path.startswith("/assets/"):
                self._serve_static(path[len("/assets/"):])
                return
            if path == "/api/bootstrap":
                cfg_bundle = controller.get_config()
                self._send_json(
                    {
                        "config": cfg_bundle["config"],
                        "presets": cfg_bundle["presets"],
                        "active_path": cfg_bundle["active_path"],
                        "presets_dir": cfg_bundle["presets_dir"],
                        "platform": sys.platform,
                        "has_native_dialog": has_native_dialog,
                        "snapshot": controller.get_snapshot(),
                    }
                )
                return
            if path == "/api/config":
                self._send_json(controller.get_config())
                return
            if path == "/api/status":
                self._send_json(controller.get_snapshot())
                return
            if path == "/api/events":
                self._serve_sse()
                return
            if path.startswith("/api/books/"):
                book_id_raw = path[len("/api/books/"):].strip("/")
                try:
                    book_id = int(book_id_raw)
                    detail = controller.get_book_detail(book_id)
                    self._send_json(detail)
                except (ValueError, KeyError) as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                except Exception as exc:
                    self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/config/save":
                    res = controller.save_config(body, preset_name=body.get("preset_name"))
                    self._send_json(res)
                    return
                if path == "/api/config/load-preset":
                    res = controller.load_preset(str(body.get("preset_name", "")))
                    self._send_json(res)
                    return
                if path == "/api/dialog/pick":
                    kind = str(body.get("kind", "dir") or "dir").strip().lower()
                    if dialog_picker is None:
                        self._send_json({"path": "", "supported": False})
                        return
                    picked = dialog_picker(kind)
                    self._send_json({"path": picked or "", "supported": True})
                    return
                if path == "/api/run":
                    snap = controller.start_task(body)
                    self._send_json(snap)
                    return
                if path == "/api/stop":
                    snap = controller.stop_task()
                    self._send_json(snap)
                    return
                if path == "/api/history/clear":
                    snap = controller.clear_history()
                    self._send_json(snap)
                    return
                if path == "/api/open-path":
                    controller.open_path_in_os(str(body.get("path", "")))
                    self._send_json({"ok": True})
                    return
                if path.startswith("/api/books/") and path.endswith("/retry-complex"):
                    book_id_raw = path[len("/api/books/") : -len("/retry-complex")].strip("/")
                    book_id = int(book_id_raw)
                    snap = controller.retry_book_complex(book_id)
                    self._send_json(snap)
                    return
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except (ValueError, FileNotFoundError, KeyError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.CONFLICT)
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    actual_port = int(server.server_address[1])
    url = f"http://{host}:{actual_port}"
    return server, url


def launch_web_ui(
    *,
    browser_only: bool = False,
    no_open: bool = False,
    host: str = "127.0.0.1",
    port: int = 0,
) -> int:
    """Launch the cross-platform WebView UI with automatic browser fallback."""
    controller = WebAppController()
    window_holder: list[Any] = []
    picker = None if no_open else _make_webview_picker(window_holder)

    server, url = create_web_server(
        controller,
        host=host,
        port=port,
        dialog_picker=picker,
        has_native_dialog=not no_open,
    )
    server_thread = threading.Thread(target=server.serve_forever, name="pdf-toc-web-server", daemon=True)
    server_thread.start()

    try:
        if not browser_only and not no_open:
            try:
                import webview

                win = webview.create_window(
                    "PDF TOC Cloud",
                    url,
                    width=1280,
                    height=840,
                    min_size=(960, 640),
                )
                window_holder.append(win)
                webview.start()
                return 0
            except Exception as exc:
                print(f"[提示] 无法启动原生 WebView 窗口 ({type(exc).__name__}: {exc})，自动切换为浏览器模式: {url}", flush=True)
                browser_only = True

        print(f"PDF TOC Cloud Web UI 已启动: {url}", flush=True)
        if not no_open:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        print("按 Ctrl+C 退出服务...", flush=True)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            return 0
    finally:
        controller.stop_task()
        server.shutdown()
        server.server_close()
