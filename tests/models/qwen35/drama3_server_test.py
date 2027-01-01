"""Drama 3's HTTP endpoint and its queue, with a model that speaks made-up frames."""
import io
import json
import socket
import threading
import time
import unittest
from http.client import HTTPConnection
from types import SimpleNamespace as NS
from unittest.mock import patch

import soundfile
import torch

from serve.handler_server import Server
from src.models.qwen35 import drama3 as d
from src.models.qwen35 import drama3_server as s
from src.models.qwen35.drama3_console import Console


class FakeModel:
    """The frames of a text hold the code of its first letter. They come while `go` is set."""
    lines = 2
    device = torch.device("cpu")
    cfg = NS(audio_decoder=NS(vocab_size=4096, num_codebooks=10), eos_token_id=-1)

    def __init__(self, console):
        self.watch = console
        self.go = threading.Event()
        self.together = []      # the texts of each step

    def read(self, take):
        self.watch.reading(take)
        take.reused = 0
        self.watch.speaking(take)
        text = "".join(map(chr, take.tokens))
        take.text, take.started = text, time.perf_counter()
        take.plan = iter([] if text == "fail" else [torch.full((11,), ord(text[0]))] * 30)

    def draw(self, takes):
        self.go.wait(20)
        time.sleep(.002)
        self.together.append([take.text for take in takes])
        self.watch.step(takes, self)
        return torch.stack([next(take.plan, torch.full((11,), -1)) for take in takes])

    def feed(self, takes):
        pass

    def map(self):
        return NS(experts=0, cells=1, total=1, homes=[0], uses=[0], rows=0, copied=0, computed=0, held=0, expert_bytes=0)


class FakeSession:
    codec = NS(sample_rate=44100, frame_length=2048)

    def __init__(self, console):
        self.model, self.voices, self.directions = FakeModel(console), {}, []

    def utterance(self, text, *, seed, voices, request, gone, direction):
        if text == "too long":
            raise ValueError("prompt has 9000 rows; at most 4096")
        self.voices[text] = [words for words, _ in voices]
        self.directions.append(direction)
        rows = torch.tensor([[ord(c)] * 11 for c in text])
        return d._utterance(self.model, self.codec, (text,), rows, 100, seed, request, voices, gone=gone)


class ServerTest(unittest.TestCase):
    key = ""

    def setUp(self):
        def rows(text, tokenizer, cfg, history, voices=(), room=None):
            return torch.tensor([[ord(c)] * 11 for c in text])

        self.enterContext(patch.object(d, "_prompt", rows))
        self.enterContext(patch.object(
            d, "_piece", lambda codec, codes, start: (codes[0, start:] / 200).float().repeat_interleave(2048)))
        self.console = Console("drama-3")
        self.addCleanup(self.console.close)
        self.console.ready(2, 4096)
        saved = {"anna": ("I am Anna.", 1), "ben": ("I am Ben.", 2)}
        self.session, self.queue = FakeSession(self.console), s.Queue(self.console)
        voices = NS(get=saved.__getitem__, handle=lambda handler: False)
        self.server = Server(("127.0.0.1", 0), s.make_handler(self.queue, self.console, voices, {"localhost"}, self.key))
        self.port = self.server.server_address[1]
        self.speaker = threading.Thread(
            target=lambda: d._run(self.session.model, lambda wait: self.queue.next(self.session, wait)))
        for thread in (threading.Thread(target=self.server.serve_forever, daemon=True), self.speaker):
            thread.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.queue.close()
        self.session.model.go.set()
        self.speaker.join(20)
        self.server.shutdown()
        self.server.server_close()

    def ask(self, method="POST", path="/v1/audio/speech", body=None, headers=(), raw=None):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=20)
        data = raw if raw is not None else None if body is None else json.dumps(body)
        connection.request(method, path, data, {"Content-Type": "application/json", **dict(headers)})
        answer = connection.getresponse()
        data = answer.read()
        connection.close()
        return answer.status, answer.getheader("Content-Type"), data

    def until(self, check):
        end = time.monotonic() + 10
        while not check():
            self.assertLess(time.monotonic(), end, "timed out")
            time.sleep(.005)

    def start(self, *texts):
        """Send each text on a connection of its own, in order. Return the answers, which fill up later."""
        answers, threads = {}, []
        for i, text in enumerate(texts):
            def run(text=text):
                answers[text] = self.ask(body={"input": text, "response_format": "wav"})
            threads.append(threading.Thread(target=run))
            threads[-1].start()
            self.until(lambda: self.console.count >= i + 1)
        return answers, threads

    def test_requests_share_a_batch(self):
        answers, threads = self.start("abc", "def", "ghi")
        # The first one is spoken already. The second gets the other line, the third waits for one.
        self.until(lambda: self.console.queued == 2)
        self.session.model.go.set()
        for thread in threads:
            thread.join(20)
        for text, (status, kind, data) in answers.items():
            audio, rate = soundfile.read(io.BytesIO(data))
            self.assertEqual((status, kind, rate, len(audio)), (200, "audio/wav", 44100, 30 * 2048))
            self.assertAlmostEqual(audio[5000], ord(text[0]) / 200, places=3)    # its own speech, not a neighbor's
        steps = self.session.model.together
        self.assertEqual(steps[1], ["abc", "def"])
        for request in json.loads(self.ask("GET", "/api/monitor")[2])["requests"]:
            shown = json.loads(self.ask("GET", f"/api/monitor?id={request['id']}")[2])
            text = json.loads(shown["input"])["input"]
            self.assertEqual((shown["state"], shown["usage"]["completion_tokens"]), ("completed", 30))
            self.assertEqual(self.ask("GET", f"/api/monitor/audio?id={request['id']}")[1:], answers[text][1:])
        self.assertIn(["ghi"], steps)
        self.assertEqual(self.console.queued, 0)

    def test_late_request_joins(self):
        answers, threads = self.start("abc")
        self.session.model.go.set()
        self.until(lambda: len(self.session.model.together) > 3)
        more, late = self.start("def")
        for thread in threads + late:
            thread.join(20)
        self.assertEqual((answers["abc"][0], more["def"][0]), (200, 200))
        self.assertIn(["abc", "def"], self.session.model.together)

    def test_failure_ends_one_request(self):
        answers, threads = self.start("fail", "abc", "too long")
        self.session.model.go.set()
        for thread in threads:
            thread.join(20)
        self.assertEqual({text: answer[0] for text, answer in answers.items()}, {"fail": 500, "abc": 200, "too long": 400})
        self.assertIn("at most 4096", json.loads(answers["too long"][2])["error"]["message"])
        shown = {r["id"]: r["http_status"] for r in json.loads(self.ask("GET", "/api/monitor")[2])["requests"]}
        self.assertEqual(shown, {"r_0001": 500, "r_0002": 200, "r_0003": 400})
        self.assertEqual(self.ask(body={"input": "abc"})[0], 200)

    def test_client_that_left(self):
        def send(text):
            connection = socket.create_connection(("127.0.0.1", self.port))
            body = json.dumps({"input": text}).encode()
            connection.sendall(b"POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                               b"Content-Length: %d\r\n\r\n%b" % (len(body), body))
            return connection

        connections = []
        for i, text in enumerate(("abc", "def", "ghi"), 1):
            connections.append(send(text))
            self.until(lambda: self.console.count == i)
        steps = self.session.model.together
        self.session.model.go.set()
        self.until(lambda: ["abc", "def"] in steps)
        self.session.model.go.clear()
        for connection in connections[1:]:    # one is spoken, the other still waits
            connection.close()
        self.until(lambda: len(self.queue.pending) == 1)
        before = sum("def" in step for step in steps)
        self.session.model.go.set()
        self.until(lambda: not self.queue.pending)
        self.until(lambda: all(r["status"] for r in self.console.requests.values()))
        self.assertEqual([r["status"] for r in self.console.requests.values()], [200, 499, 499])
        connections[0].close()
        self.assertLessEqual(sum("def" in step for step in steps), before + 1)
        self.assertFalse(any("ghi" in step for step in steps))

    def test_voices(self):
        self.session.model.go.set()
        for voice, words in ((None, []), ("default", []), ("anna", ["<|speaker:0|> I am Anna."]),
                             ({"id": "ben"}, ["<|speaker:0|> I am Ben."]),
                             (["ben", "anna"], ["<|speaker:0|> I am Ben.", "<|speaker:1|> I am Anna."])):
            with self.subTest(voice=voice):
                self.assertEqual(self.ask(body={"input": "abc", "voice": voice})[0], 200)
                self.assertEqual(self.session.voices["abc"], words)
        for voice, status in (("carl", 404), (["anna", "carl"], 404), (3, 400), (["anna"] * 17, 400)):
            with self.subTest(voice=voice):
                answer = self.ask(body={"input": "abc", "voice": voice})
                self.assertEqual((answer[0], json.loads(answer[2])["error"]["param"]), (status, "voice"))

    def test_direction(self):
        self.session.model.go.set()
        for given in (None, "", "icy calm,\n as if  it were over ", "冷" * s.DIRECTION):
            self.assertEqual(self.ask(body={"input": "abc", "instructions": given})[0], 200)
        self.assertEqual(self.session.directions, ["", "", "icy calm, as if it were over", "冷" * s.DIRECTION])
        for given in (3, "a" * (s.DIRECTION + 1), "[sad]", "sad <|speaker:1|>"):
            with self.subTest(given):
                answer = self.ask(body={"input": "abc", "instructions": given})
                self.assertEqual((answer[0], json.loads(answer[2])["error"]["param"]), (400, "instructions"))

    def test_formats(self):
        self.session.model.go.set()
        for kind, start in (("mp3", b"\xff"), ("wav", b"RIFF"), ("flac", b"fLaC"), (None, b"\xff")):
            status, mime, data = self.ask(body={"input": "abc", "response_format": kind})
            self.assertEqual((status, mime, data[:len(start)]), (200, s.TYPES[kind or "mp3"], start))

    def test_refused(self):
        good = {"input": "abc"}
        for name, status, kw in (
            ("no text", 400, {"body": {"input": " "}}), ("list", 400, {"body": []}), ("not JSON", 400, {"raw": "{"}),
            ("format", 400, {"body": {**good, "response_format": "opus"}}), ("speed", 400, {"body": {**good, "speed": 2}}),
            ("stream", 400, {"body": {**good, "stream_format": "sse"}}), ("seed", 400, {"body": {**good, "seed": -1}}),
            ("bool seed", 400, {"body": {**good, "seed": True}}),
            ("form", 415, {"body": good, "headers": {"Content-Type": "text/plain"}}),
            ("size", 413, {"raw": "x", "headers": {"Content-Length": str(s.BODY + 1)}}),
            ("path", 404, {"path": "/v1/other", "body": good}), ("method", 404, {"method": "GET"}),
            ("host", 403, {"body": good, "headers": {"Host": "evil.example"}}),
            ("origin", 403, {"body": good, "headers": {"Origin": "https://evil.example"}}),
        ):
            with self.subTest(name):
                answer = self.ask(**kw)
                self.assertEqual(answer[0], status)
                self.assertTrue(json.loads(answer[2])["error"]["message"])
        self.assertEqual(self.console.count, 0)

    def test_stopping_answers_who_waits(self):
        answers, threads = self.start("abc", "def", "ghi")
        self.queue.close()
        for thread in threads:
            thread.join(20)
        self.assertEqual({answer[0] for answer in answers.values()}, {503})

    def test_other_routes(self):
        status, _, data = self.ask("GET", "/health")
        self.assertEqual((status, json.loads(data)["loaded"]), (200, True))
        self.assertEqual(json.loads(self.ask("GET", "/v1/models")[2])["data"][0]["id"], "drama-3")
        self.assertEqual(json.loads(self.ask(path="/api/monitor/clear", body={})[2]), {"remaining": 0})


class KeyTest(ServerTest):
    """The same server with an API key."""
    key = "secret"

    def ask(self, *args, headers=(), **kw):
        return super().ask(*args, headers={"Authorization": "Bearer secret", **dict(headers)}, **kw)

    def test_client_that_left(self):
        self.skipTest("the same without a key")

    def test_refused(self):
        for headers, status in (({"Authorization": ""}, 401), ({"Authorization": "Bearer wrong"}, 401),
                                ({"Authorization": "", "x-api-key": "secret"}, 400)):
            self.assertEqual(self.ask(body={}, headers=headers)[0], status)
        for path, status in (("/health", 200), ("/api-monitor", 200), ("/api/monitor", 401),
                             ("/api/monitor/audio?id=r_0001", 401)):
            self.assertEqual(self.ask("GET", path, headers={"Authorization": ""})[0], status)
        self.assertEqual(self.ask(path="/api/monitor/clear", body={}, headers={"Authorization": ""})[0], 401)


if __name__ == "__main__":
    unittest.main()
