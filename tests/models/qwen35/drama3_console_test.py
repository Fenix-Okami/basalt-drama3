"""Drama 3's web console without a model. Run it with unittest discovery. It needs no GPU."""
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace as NS

from src.models.qwen35.drama3_console import Console

CELLS, PAIRS = 576, 40 * 256


class Backbone:
    """A backbone at rest after `rows` rows, with its experts half on the card."""

    def __init__(self, experts=1):
        self.experts, self.rows, self.maps = experts, 0, 0

    def map(self):
        self.maps += 1
        return NS(experts=self.experts, cells=CELLS, total=PAIRS, homes=[0, 2] * (CELLS // 2),
                  uses=[3 * self.experts] * CELLS, rows=self.rows, copied=self.rows * 32, computed=self.rows * 72)


def take(line, rows=40):
    return NS(line=line, prompt=[0] * rows, limit=512, frames=[], reason=None, reused=0)


class ConsoleTest(unittest.TestCase):
    def setUp(self):
        self.console = console = Console("Drama 3")
        self.addCleanup(console.close)

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if not console.get(self):
                    self.send_error(404)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{server.server_port}"

    def get(self, path):
        return urllib.request.urlopen(self.url + path, timeout=10)

    def event(self, stream):
        while not (line := stream.readline()).startswith(b"data: "):
            self.assertTrue(line, "the stream ended")
        return json.loads(line[6:])

    def state(self):
        with self.get("/api/state/stream") as stream:
            return self.event(stream)

    def speak(self, one, backbone, frames):
        self.console.reading(one)
        self.console.speaking(one)
        for _ in range(frames):
            backbone.rows += 1
            self.console.step([one], backbone)
            one.frames.append(0)

    def test_page_and_files(self):
        for path in ("/", "/api-monitor", "/voices"):
            with self.get(path) as page:
                self.assertIn(b"exp-map", page.read())
        for path, kind in (("/web/app.js", "text/javascript"), ("/web/mark.svg", "image/svg+xml"),
                           ("/fonts/geist-latin-wght.woff2", "font/woff2")):
            with self.get(path) as file:
                self.assertTrue(file.headers["Content-Type"].startswith(kind), path)
                self.assertTrue(file.read())
        for path in ("/web/..%2fhandler.py", "/web/../handler.py", "/web/..\\handler.py", "/web/index.html", "/web", "/v1/models"):
            with self.subTest(path), self.assertRaises(urllib.error.HTTPError) as refused:
                self.get(path)
            self.assertEqual(refused.exception.code, 404)
            refused.exception.close()

    def test_take_from_load_to_end(self):
        state = self.state()
        self.assertEqual((state["live"]["state"], state["slots"], state["experts_map"]), ("loading", [], None))
        self.console.ready(2, 4096)
        self.assertEqual(self.console._state()["live"]["state"], "idle")
        one, backbone = take(1), Backbone()
        self.console.reading(one)
        self.assertEqual(self.console._state()["live"]["state"], "reading")
        self.console.speaking(one)
        self.console.step([one], backbone)
        one.frames.append(0)
        state = self.console._state()
        self.assertEqual(state["live"]["state"], "generating")
        self.assertEqual([slot["state"] for slot in state["slots"]], ["idle", "decoding"])
        self.assertEqual((state["slots"][1]["generated"], state["slots"][1]["ctx_used"]), (1, 41))
        one.reason = "eos"
        self.console.done(one)
        state = self.console._state()
        self.assertEqual((state["live"]["state"], state["requests"][0]["finish"]), ("idle", "stop"))
        self.assertEqual((state["totals"]["prompt"], state["totals"]["written"]), (40, 1))
        with self.get("/api/monitor") as reply:
            listed = json.load(reply)["requests"]
        with self.get("/api/monitor?id=r_0001") as reply:
            self.assertEqual([json.load(reply)], listed)
        self.assertEqual((self.console.clear(), self.console._state()["requests"]), ({"remaining": 0}, []))

    def test_map_moves_while_speaking(self):
        self.console.ready(1, 4096)
        one, backbone = take(0), Backbone()
        self.speak(one, backbone, 50)
        self.assertEqual(backbone.maps, 1)    # at most once a second
        shown = self.state()["experts_map"]
        self.assertEqual((shown["kind"], shown["total"], shown["tier"][:2]), ("experts", PAIRS, [0, 2]))
        self.assertEqual(len(shown["routed"]), CELLS)
        self.assertGreater(min(shown["routed"]), 0)

    def test_share_of_experts_by_home(self):
        self.console.ready(1, 4096)
        one, backbone = take(0), Backbone()
        self.console.reading(one)
        self.console.speaking(one)
        self.console.step([one], backbone)
        backbone.rows, self.console.mapped = 100, 0
        self.console.step([one], backbone)
        one.reason = "length"
        self.console.done(one)
        request = self.console._state()["requests"][0]
        self.assertAlmostEqual(request["pcie_share"], 32 / 320)
        self.assertAlmostEqual(request["hit_rate"], 1 - 72 / 288)
        self.assertEqual(request["finish"], "length")

    def test_all_experts_on_the_card(self):
        self.console.ready(1, 4096)
        self.speak(take(0), Backbone(experts=0), 2)
        state = self.console._state()
        self.assertEqual((state["experts_map"]["kind"], state["engine"]["gpu_weight_bytes"]), ("weights", PAIRS))

    def test_log_pane_and_close(self):
        with self.get("/api/logs/stream") as stream:
            self.event(stream)
            print("Prompt 40 rows")
            self.assertEqual(self.event(stream)["lines"][-1]["msg"], "Prompt 40 rows")
            self.console.close()
            self.assertEqual(stream.read().strip(), b"")
        self.assertIsNot(sys.stdout, self.console.tee)


if __name__ == "__main__":
    unittest.main()
