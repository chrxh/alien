"""Runs a test suite of the web version in headless Chrome: run_tests.py <directory> <suite> [options] [gtest arguments]

The exit code is 0 if all tests have passed. The environment variable CHROME can contain the path of the browser.
"""
import argparse
import http.server
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

MAX_SILENCE_IN_SECONDS = 600  # Compiling the kernels and single tests take minutes on slow devices
CHROME_CANDIDATES = [
    "google-chrome",
    "chromium",
    "chrome",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]
CHROME_ARGUMENTS = [
    "--headless=new",
    "--enable-unsafe-webgpu",
    "--disable-gpu-compositing",  # Otherwise WebGPU is not available in services because they have no screen
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-networking",
    "--disable-component-update",
]

messages = queue.Queue()


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".wasm": "application/wasm"}

    def do_POST(self):
        content = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(204)
        self.end_headers()
        messages.put(json.loads(content))

    def log_message(self, *_):
        pass


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 128

    # Browsers cancel requests when they are closed
    def handle_error(self, *_):
        pass


def find_chrome():
    for candidate in [os.environ.get("CHROME"), *CHROME_CANDIDATES]:
        if candidate and (path := shutil.which(candidate)):
            return path
    sys.exit("Chrome was not found, set the environment variable CHROME")


def get_url(port, page, arguments, gtest_arguments):
    parameters = [("page", page)] + [("argument", argument) for argument in gtest_arguments]
    if arguments.hardware:
        parameters.append(("hardware", 1))
    num_shards = arguments.pages * arguments.every
    if num_shards > 1:
        parameters += [("environment", f"GTEST_TOTAL_SHARDS={num_shards}"), ("environment", f"GTEST_SHARD_INDEX={page * arguments.every}")]
    return f"http://localhost:{port}/{arguments.suite}.html?{urllib.parse.urlencode(parameters)}"


def receive_results(browsers):
    """Prints the output of the pages and returns the errors"""
    errors = []
    running = set(range(len(browsers)))
    last_message = dict.fromkeys(running, time.monotonic())
    while running:
        try:
            message = messages.get(timeout=1)
        except queue.Empty:
            for page in list(running):
                if browsers[page].poll() is not None:
                    errors.append(f"The browser of page {page} was closed")
                    running.remove(page)
                elif time.monotonic() - last_message[page] > MAX_SILENCE_IN_SECONDS:
                    errors.append(f"Page {page} did not respond for {MAX_SILENCE_IN_SECONDS} seconds")
                    running.remove(page)
            continue

        page = message["page"]
        last_message[page] = time.monotonic()
        for line in message["output"].splitlines():
            print(f"{page}> {line}" if len(browsers) > 1 else line, flush=True)
            if line.startswith("[  FAILED  ]") and "ms)" in line:
                errors.append(line)
        if message["exitCode"] is not None and page in running:
            running.remove(page)
            if message["exitCode"] != 0:
                errors.append(f"Page {page} finished with exit code {message['exitCode']}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory")
    parser.add_argument("suite")
    parser.add_argument("--pages", type=int, default=1, help="number of pages that share the tests")
    parser.add_argument("--every", type=int, default=1, metavar="N", help="only run every Nth test")
    parser.add_argument("--hardware", action="store_true", help="fail if the browser only emulates a GPU")
    arguments, gtest_arguments = parser.parse_known_args()

    if not os.path.isfile(os.path.join(arguments.directory, arguments.suite + ".html")):
        sys.exit(f"{arguments.suite}.html was not found in {arguments.directory}")
    command = [find_chrome(), *CHROME_ARGUMENTS]

    signal.signal(signal.SIGTERM, lambda *_: sys.exit("Terminated"))
    server = Server(("127.0.0.1", 0), lambda *args: Handler(*args, directory=arguments.directory))
    with tempfile.TemporaryDirectory(prefix="alien-tests-", ignore_cleanup_errors=True) as profiles, server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        if os.name == "nt":
            # Chrome installs a pending update at its start and restarts itself, which would look like a closed browser
            subprocess.run(
                [*command, f"--user-data-dir={os.path.join(profiles, 'update')}", "--dump-dom", "about:blank"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        browsers = []
        try:
            for page in range(arguments.pages):
                url = get_url(server.server_port, page, arguments, gtest_arguments)
                browsers.append(
                    subprocess.Popen(
                        [*command, f"--user-data-dir={os.path.join(profiles, str(page))}", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                )
            errors = receive_results(browsers)
            for error in errors:
                print(error, file=sys.stderr, flush=True)
        finally:
            for browser in browsers:
                browser.terminate()
            for browser in browsers:
                try:
                    browser.wait(30)
                except subprocess.TimeoutExpired:
                    browser.kill()
            server.shutdown()
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
