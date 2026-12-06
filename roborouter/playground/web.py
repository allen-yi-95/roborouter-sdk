import gzip
import json
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Queue
from threading import Thread
from pathlib import Path

from ..contracts import MODELS
from ..observations import make_observation
from ..poke import ProviderError
from .studio import Studio, PlacementError
from . import vendor
from .props import CATALOG
from .render_scene import RenderScene

STATIC = {
    "/wood-grain.png": ("wood-grain.png", "image/png"),
    "/fruit-skin.png": ("fruit-skin.png", "image/png"),
    "/": ("index.html", "text/html; charset=utf-8"),
    "/studio.css": ("studio.css", "text/css"),
    "/geometry-worker.js": ("geometry-worker.js", "text/javascript"),
    "/viewport.js": ("viewport.js", "text/javascript"),
    "/studio.js": ("studio.js", "text/javascript"),
    "/datumwell-logo.png": ("datumwell-logo.png", "image/png"),
}


def make_handler(studio, dispatch=lambda fn: fn()):
    display = RenderScene()

    class Handler(BaseHTTPRequestHandler):
        # A browser may preconnect several idle sockets for ES module imports.
        timeout = 5
        streaming = False
        disconnected = False

        def event(self, body):
            if self.disconnected:
                return
            try:
                self.wfile.write(
                    json.dumps(body, separators=(",", ":")).encode() + b"\n"
                )
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                # Keep the accepted turn consistent if its observer closes the tab.
                self.disconnected = True

        def reply(
            self, status, body, kind="application/json", encoding=None, cache="no-store"
        ):
            if self.streaming:
                return self.event({"state": body} if status == 200 else body)
            data = json.dumps(body).encode() if kind == "application/json" else body
            self.send_response(status)
            self.send_header("Content-Type", kind)
            if encoding:
                self.send_header("Content-Encoding", encoding)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Frame-Options", "DENY")
            # Official Embind compiles its method wrappers in the isolated WASM worker.
            self.send_header(
                "Content-Security-Policy",
                (
                    "default-src 'self'; script-src 'self' 'unsafe-eval'"
                    if self.path == "/geometry-worker.js"
                    else "default-src 'self'; script-src 'self'; worker-src 'self'; img-src 'self' data:; frame-ancestors 'none'; form-action 'none'; base-uri 'none'"
                ),
            )
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def local_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self.local_host():
                return self.reply(403, {"error": "Use the printed loopback address."})
            name = self.path.removeprefix("/vendor/three-0.180.0/").removeprefix(
                "/vendor/"
            )
            if self.path.startswith("/vendor/") and name in vendor.FILES:
                try:
                    blob = vendor.asset(name)
                except Exception:
                    return self.reply(503, {"error": "Viewer assets unavailable."})
                mime = (
                    "application/wasm" if name.endswith(".wasm") else "text/javascript"
                )
                return self.reply(
                    200,
                    blob,
                    mime,
                    cache=(
                        "private, max-age=31536000, immutable"
                        if self.path.startswith("/vendor/three-0.180.0/")
                        and vendor.FILES[name][0] == "three"
                        else "no-store"
                    ),
                )
            if (
                self.path.startswith("/props/")
                and self.path.removeprefix("/props/").removesuffix(".webp") in CATALOG
                and self.path.endswith(".webp")
            ):
                return self.reply(
                    200,
                    (Path(__file__).parent / self.path[1:]).read_bytes(),
                    "image/webp",
                )
            if self.path in STATIC:
                name, mime = STATIC[self.path]
                return self.reply(
                    200, Path(__file__).with_name(name).read_bytes(), mime
                )
            if self.path.startswith("/example/"):
                model = self.path.removeprefix("/example/")
                if model in MODELS:
                    return self.reply(200, make_observation(model))
            return dispatch(self.scene_get)

        def scene_get(self):
            if self.path == f"/display/{studio.scene_id}" and studio.scene:
                return self.reply(
                    200, display.describe(studio.scene_id, studio.physics()[0])
                )
            if self.path.startswith("/display-mesh/") and self.path in display.blobs:
                return self.reply(
                    200,
                    display.blobs[self.path],
                    "application/octet-stream",
                    encoding="gzip",
                    cache="private, max-age=31536000, immutable",
                )
            if (
                self.path
                in (
                    f"/scene/{studio.hardware}.mjb",
                    f"/scene/{studio.hardware}-{studio.scene_id}.mjb",
                )
                and studio.scene
            ):
                return self.reply(
                    200,
                    gzip.compress(studio.model_binary(), compresslevel=1),
                    "application/octet-stream",
                    encoding="gzip",
                )
            if self.path == "/state":
                return self.reply(200, studio.view())
            self.reply(404, {})

        def do_POST(self):
            if (
                not self.local_host()
                or self.headers.get("Origin")
                != f"http://127.0.0.1:{self.server.server_port}"
            ):
                return self.reply(403, {})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {})
            if self.path not in ("/step", "/reset", "/stop", "/predict", "/place"):
                return self.reply(404, {})
            try:
                length = int(self.headers.get("Content-Length", 0))
                limit = 12_000_000 if self.path == "/predict" else 8192
                if not 0 < length <= limit:
                    return self.reply(413, {"error": "Request exceeds the size limit."})
                args = json.loads(self.rfile.read(length))
            except (ValueError, TypeError):
                return self.reply(422, {"error": "Invalid request."})
            return dispatch(lambda: self.scene_post(args))

        def scene_post(self, args):
            try:
                if not isinstance(args, dict) or args.get("version") != studio.version:
                    return self.reply(
                        409, {"error": "Scene changed. Refresh and try again."}
                    )
                key, provider_model = args.get("key"), args.get("provider_model")
                if any(
                    v is not None
                    and (
                        not isinstance(v, str)
                        or len(v) > 1024
                        or not v.isascii()
                        or not v.isprintable()
                    )
                    for v in (key, provider_model)
                ):
                    raise ValueError("Invalid credential or model identifier")
                result = None
                if self.path == "/reset":
                    studio.reset(
                        args.get("hardware", studio.hardware),
                        args.get("seed"),
                        args.get("assets"),
                    )
                elif self.path == "/place":
                    studio.place(args.get("object"), args.get("delta"))
                elif self.path == "/stop":
                    studio.stop()
                elif self.path == "/step":
                    self.streaming = (
                        self.headers.get("Accept") == "application/x-ndjson"
                    )
                    if self.streaming:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/x-ndjson")
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                    studio.step(
                        args.get("model"),
                        args.get("prompt"),
                        key,
                        provider_model,
                        max_turns=args.get("max_turns"),
                        on_frame=(
                            (lambda: self.event({"frame": studio.live_frame()}))
                            if self.streaming
                            else None
                        ),
                    )
                else:
                    result = studio.predict(
                        args.get("model"),
                        args.get("prompt"),
                        args.get("observation"),
                        key,
                        provider_model,
                    )
            except PlacementError as error:
                return self.reply(422, {"error": str(error)})
            except ProviderError as error:
                return self.reply(error.status, {"error": error.code})
            except (ValueError, TypeError, KeyError, AttributeError):
                return self.reply(
                    422,
                    {"error": "Check the model, key, instruction and input format."},
                )
            except Exception:
                # Provider exceptions may include headers or a payload. Never echo them to the browser.
                return self.reply(
                    502,
                    {
                        "error": "The operation could not finish. Check the connection or reset the scene."
                    },
                )
            response = studio.view()
            if result is not None:
                response["prediction"] = result
            self.reply(200, response)

    return Handler


def serve(port, studio=None):
    studio = Studio() if studio is None else studio
    jobs = Queue()

    # HTTP preconnects and static downloads run independently. All native
    # simulation / GL calls and revision checks stay on their owning thread.
    def dispatch(fn):
        result = Future()
        jobs.put((fn, result))
        return result.result()

    try:
        with ThreadingHTTPServer(
            ("127.0.0.1", port), make_handler(studio, dispatch)
        ) as server:
            http = Thread(target=server.serve_forever, daemon=True)
            http.start()
            print(
                f"RoboRouter Playground: http://127.0.0.1:{server.server_port}",
                flush=True,
            )
            try:
                while True:
                    fn, result = jobs.get()
                    try:
                        result.set_result(fn())
                    except Exception as error:
                        result.set_exception(error)
            except KeyboardInterrupt:
                pass
            finally:
                server.shutdown()
                http.join()
    finally:
        studio.close()
