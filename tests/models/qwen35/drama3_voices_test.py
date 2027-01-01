"""Drama 3's saved voices, over HTTP. Run with the Fish environment. BASALT_DRAMA3_PACK adds the real codec."""
import base64
import http.client
import io
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile
import torch

from src.models.qwen35 import drama3_voices as v
from tools.model_file import ModelFile


def recording(seconds=2, rate=48000, level=.3, kind="WAV"):
    tone = level * np.sin(np.arange(int(seconds * rate)) * .05)
    out = io.BytesIO()
    soundfile.write(out, np.stack([tone, tone], 1), rate, format=kind)
    return out.getvalue()


class VoicesTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.codes = torch.arange(430).reshape(10, 43)
        self.enterContext(patch.object(v.Voices, "_encode", lambda voices, path: self.codes))
        self.voices = v.Voices(self.folder, None)
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if not test.voices.handle(self):
                    self.send_error(418)

            do_POST = do_DELETE = do_GET

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def ask(self, method, path, body=None):
        link = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        link.request(method, path, body if isinstance(body, (bytes, type(None))) else json.dumps(body))
        answer = link.getresponse()
        data = answer.read()
        link.close()
        return answer.status, json.loads(data) if answer.getheader("Content-Type") == "application/json" else data

    def save(self, name="Anna", text="Hello there.", audio=None):
        audio = recording() if audio is None else audio
        return self.ask("POST", v.ROUTE, {"name": name, "text": text, "audio": base64.b64encode(audio).decode()})

    def test_round_trip(self):
        status, shown = self.save(" Zoë  B. ", "Some\n words.")
        self.assertEqual((status, shown["name"], shown["text"], shown["seconds"]), (201, "Zoë B.", "Some words.", 2.0))
        self.assertEqual(self.ask("GET", v.ROUTE), (200, {"object": "list", "data": [shown]}))
        status, wav = self.ask("GET", v.ROUTE + "/Zo%C3%AB%20B./sample")
        audio, rate = soundfile.read(io.BytesIO(wav))
        self.assertEqual((status, rate, audio.shape), (200, 44100, (88200,)))
        # A new server finds the voice again.
        text, codes = v.Voices(self.folder, None).get("zoë b.")
        self.assertEqual(text, "Some words.")
        self.assertTrue(torch.equal(codes, self.codes))
        self.assertEqual(self.ask("DELETE", v.ROUTE + "/zo%C3%AB%20b.")[0], 200)
        self.assertEqual(self.ask("GET", v.ROUTE)[1]["data"], [])
        self.assertEqual(os.listdir(self.folder), [])
        with self.assertRaises(KeyError):
            self.voices.get("Zoë B.")

    def test_formats(self):
        for kind in ("FLAC", "MP3"):
            self.assertEqual(self.save(kind, audio=recording(kind=kind))[0], 201)

    def test_refused(self):
        self.assertEqual(self.save()[0], 201)
        self.assertEqual(self.save("ANNA")[0], 409)
        for name in ("", "default", "../x", "a/b", "a\\b", ".hidden", "x" * 41):
            self.assertEqual(self.save(name)[0], 400, name)
        for text in ("", "  ", "<|speaker:0|> Hi.", "Hi <|im_end|>"):
            self.assertEqual(self.save("Ben", text)[0], 400, text)
        for audio in (b"", b"no audio", recording(.5), recording(61, 8000), recording(level=0)):
            self.assertEqual(self.save("Ben", audio=audio)[0], 400)
        for body in (b"", b"[]", b"{", b'{"name": "Ben", "text": "Hi.", "audio": "?"}', b'{"name": 1, "text": "", "audio": ""}'):
            self.assertEqual(self.ask("POST", v.ROUTE, body)[0], 400, body)
        with patch.object(v, "BODY_MAX", 10):
            self.assertEqual(self.ask("POST", v.ROUTE, b"x" * 11)[0], 413)
        for method, path in (("GET", "/Ben/sample"), ("DELETE", "/Ben"), ("DELETE", ""), ("GET", "/Anna"),
                             ("DELETE", "/Anna/sample"), ("GET", "/../Anna/sample")):
            self.assertEqual(self.ask(method, v.ROUTE + path)[0], 404, path)
        for path in ("/", "/v1/audio/speech", v.ROUTE + "x"):
            self.assertEqual(self.ask("GET", path)[0], 418)
        self.assertEqual([x["name"] for x in self.voices.list()], ["Anna"])
        self.assertEqual(len(os.listdir(self.folder)), 1)

    def test_failed_save_leaves_nothing(self):
        with patch.object(v.Voices, "_encode", side_effect=ValueError("broken")):
            self.assertEqual(self.save()[0], 400)
        self.assertEqual(os.listdir(self.folder), [])
        os.mkdir(os.path.join(self.folder, "damaged"))
        open(os.path.join(self.folder, "damaged", "voice.json"), "w").close()
        self.save()
        self.assertEqual([x["name"] for x in v.Voices(self.folder, None).list()], ["Anna"])


@unittest.skipUnless(os.environ.get("BASALT_DRAMA3_PACK"), "needs BASALT_DRAMA3_PACK")
class CodecTest(unittest.TestCase):
    def test_encode(self):
        with TemporaryDirectory() as folder:
            voices = v.Voices(folder, ModelFile(os.environ["BASALT_DRAMA3_PACK"]))
            voices.save("Tone", "La.", recording())
            _, codes = voices.get("tone")
            self.assertEqual((codes.shape, codes.device.type), ((10, 44), "cpu"))
            self.assertTrue(0 <= codes.min() and codes.max() < 4096)


if __name__ == "__main__":
    unittest.main()
