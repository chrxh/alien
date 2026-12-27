"""Serves the web version of ALIEN for local use: serve.py [directory] [port]

Browsers only offer WebGPU to secure origins, which includes localhost. Requests to /api are passed on to the ALIEN server.
"""
import http.client
import http.server
import pathlib
import ssl
import sys
import urllib.error
import urllib.request

API_URL = "https://api.alien-project.org"
DIRECTORY = sys.argv[1] if len(sys.argv) > 1 else "build-web"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8080

# The certificate store of Windows may contain expired certificates, which Python does not skip
SSL_CONTEXT = ssl.create_default_context(cafile=pathlib.Path(__file__).parents[2] / "resources/ca-bundle.crt")


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".wasm": "application/wasm"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        if self.path.startswith("/api/"):
            self.forward(None)
            return
        if self.path.partition("?")[0] == "/":
            self.path = "/alien.html"
        super().do_GET()

    def do_POST(self):
        if self.path.startswith("/api/"):
            length = self.headers.get("Content-Length", "0")
            if length.isdecimal():
                self.forward(self.rfile.read(int(length)))
            else:
                self.send_error(400)
        else:
            self.send_error(405)

    def forward(self, body):
        request = urllib.request.Request(API_URL + self.path.removeprefix("/api"), data=body)
        if body is not None:
            request.add_header("Content-Type", self.headers.get("Content-Type", "application/octet-stream"))
        try:
            with urllib.request.urlopen(request, timeout=120, context=SSL_CONTEXT) as response:
                self.respond(response.status, response.headers.get("Content-Type"), response.read())
        except urllib.error.HTTPError as error:
            self.respond(error.code, error.headers.get("Content-Type"), error.read())
        except (OSError, http.client.HTTPException) as error:
            self.send_error(502, str(error))

    def respond(self, status, content_type, content):
        self.send_response(status)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"ALIEN is available at http://localhost:{PORT}", flush=True)
    server.serve_forever()
