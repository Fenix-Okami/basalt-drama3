"""HTTP server for Drama 3 speech. Requests that arrive while others are spoken join their batch."""
from __future__ import annotations

import argparse
import io
import json
import select
import socket
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import soundfile
import torch

from serve.handler_server import Server
from serve.security import (api_key_from_file, api_key_of, exposed_without_key, host_allowed, host_names_for, key_matches,
                            origin_allowed, url_host)
from src.models.qwen35.drama3 import DRAMA3_CHUNK_MAX_NEW_TOKENS, DRAMA3_MAX_PROMPT_ROWS, SpeechSession, _pcm16
from src.models.qwen35.drama3_console import LEFT, Console
from src.models.qwen35.drama3_voices import Voices

MODEL = "drama-3"
TYPES = {"mp3": "audio/mpeg", "wav": "audio/wav", "flac": "audio/flac"}
BODY = 1 << 20             # bytes of a speech request
CHUNK_ROWS = 320           # rows that the text of one chunk takes, at most in practice
VOICE_ROWS = 1936          # about 80 s of samples and their words
SPEAKERS = 16
DIRECTION = 200            # characters that say how to speak, which every chunk repeats


class Refused(Exception):
    def __init__(self, status, message, param=None, code=None):
        super().__init__(message)
        self.status, self.param, self.code = status, param, code


class Request:
    """One text to speak. The thread of its connection waits for `done`. Its `number` comes from the queue."""

    def __init__(self, text, voices, seed, direction=""):
        self.text, self.voices, self.seed, self.direction = text, voices, seed, direction
        self.arrived = time.perf_counter()
        self.gone, self.done = threading.Event(), threading.Event()
        self.audio = None
        self.error = Refused(503, "the server is stopping")

    def speak(self, session):
        """The utterance for the model's thread. A failure ends this request only."""
        number, started = self.number, time.perf_counter()
        try:
            try:
                utterance = session.utterance(self.text, seed=self.seed, voices=self.voices, request=number,
                                              gone=self.gone.is_set, direction=self.direction)
            except ValueError as e:
                raise Refused(400, str(e), "input") from None
            parts = yield from utterance
            if parts is None:
                print(f"Request {number}: the client left", flush=True)
                return
            self.audio = torch.cat(parts)
            seconds, now = len(self.audio) / session.codec.sample_rate, time.perf_counter()
            print(f"Request {number}: {seconds:.2f} s of speech in {now - started:.2f} s, "
                  f"after {started - self.arrived:.2f} s in the queue", flush=True)
        except Refused as e:
            self.error = e
        except Exception as e:  # noqa: BLE001 - the other lines go on
            print(f"Request {number} failed: {e}", flush=True)
            self.error = Refused(500, str(e))
        finally:
            self.done.set()


class Queue:
    """Requests in order of arrival, for the thread that owns the model."""

    def __init__(self, console):
        self.console = console
        self.waiting, self.pending = deque(), set()
        self.closed = False
        self.changed = threading.Condition()

    def put(self, request, body):
        """Add a request. The console shows its `body`."""
        with self.changed:
            if self.closed:
                raise request.error
            request.number = self.console.arrived(body)
            self.waiting.append(request)
            self.pending.add(request)
            self.changed.notify()

    def leave(self, request):
        """The client has its answer, or does not wait for it any more. The request is done once no line speaks it."""
        request.gone.set()
        with self.changed:
            self.pending.discard(request)
            if request in self.waiting:
                self.waiting.remove(request)
                request.done.set()

    def next(self, session, wait):
        with self.changed:
            while not self.waiting:
                if not wait or self.closed:
                    return None
                self.changed.wait(.5)    # Ctrl+C is seen between two waits on Windows
            return self.waiting.popleft().speak(session)

    def close(self):
        """Answer everybody who still waits."""
        with self.changed:
            self.closed = True
            for request in self.pending:
                request.done.set()


def _left(connection):
    """Whether the client has closed its connection."""
    try:
        return bool(select.select([connection], [], [], 0)[0]) and connection.recv(1, socket.MSG_PEEK) == b""
    except OSError:
        return True


def _options(body, voices):
    """Check a request in the form of OpenAI's speech API. Return its text, voices, seed and direction, and what to note of it."""
    try:
        data = json.loads(body)
    except ValueError:
        raise Refused(400, "the request body is not valid JSON") from None
    if not isinstance(data, dict):
        raise Refused(400, "the request body must be a JSON object")
    text = data.get("input")
    if not isinstance(text, str) or not text.strip():
        raise Refused(400, "input must be the text to speak", "input")
    kind = data.get("response_format") or "mp3"
    if kind not in TYPES:
        raise Refused(400, f"response_format must be one of {', '.join(TYPES)}", "response_format")
    seed = data.get("seed")
    if seed is None:
        seed = 42
    if type(seed) is not int or not 0 <= seed < 1 << 63:
        raise Refused(400, "seed must be a whole number from 0 to 2^63 - 1", "seed")
    if data.get("speed") not in (None, 1):
        raise Refused(400, "Drama 3 has no speed setting", "speed")
    direction = data.get("instructions") or ""
    if not isinstance(direction, str):
        raise Refused(400, "instructions must be text", "instructions")
    direction = " ".join(direction.split())
    if len(direction) > DIRECTION or set(direction) & set("[]<>"):
        raise Refused(400, f"instructions can have up to {DIRECTION} characters, without [ ] < >", "instructions")
    if data.get("stream") or data.get("stream_format") not in (None, "audio"):
        raise Refused(400, "speech is sent when it is complete, not as a stream", "stream")
    noted = {"input": text, "voice": data.get("voice"), "instructions": direction, "response_format": kind, "seed": seed}
    return text, _voices(data.get("voice"), voices), seed, direction, {k: v for k, v in noted.items() if v not in (None, "")}


def _voices(value, voices):
    """The (transcript, codes) pairs of a voice's name, or of a list with the name for each speaker."""
    names = value if isinstance(value, list) else [] if value in (None, "", "default") else [value]
    if len(names) > SPEAKERS:
        raise Refused(400, f"voice names at most {SPEAKERS} speakers", "voice")
    found = []
    for i, name in enumerate(names):
        if isinstance(name, dict):
            name = name.get("id")
        if not isinstance(name, str) or not name:
            raise Refused(400, "voice must be a saved voice's name, or a list with one for each speaker", "voice")
        try:
            transcript, codes = voices.get(name)
        except KeyError:
            raise Refused(404, f"there is no voice named {name!r}", "voice", "voice_not_found") from None
        found.append((f"<|speaker:{i}|> {transcript}", codes))
    return found


def make_handler(queue, console, voices, names, api_key, sample_rate=44100):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60    # for a client that stops in the middle of a request

        def log_message(self, *args):
            pass

        def send_json(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def refuse(self, e):
            self.close_connection = True    # the body may not have been read
            self.send_json(e.status, {"error": {
                "message": str(e), "type": "server_error" if e.status >= 500 else "invalid_request_error",
                "param": e.param, "code": e.code}})

        def check(self, path):
            """Refuse other sites' pages and, with an API key, whoever does not send it."""
            if not host_allowed(self.headers.get("Host"), names):
                raise Refused(403, "this server does not answer to that host name")
            if api_key:
                given = self.headers.get("Authorization", "").removeprefix("Bearer ") or self.headers.get("x-api-key", "")
                open_page = self.command == "GET" and (path in ("/", "/api-monitor", "/voices", "/health")
                                                       or path.startswith(("/web/", "/fonts/")))
                if not open_page and not key_matches(given.strip(), api_key):
                    raise Refused(401, "missing or wrong API key", code="invalid_api_key")
            elif (origin := self.headers.get("Origin")) and not origin_allowed(origin, self.headers.get("Host"), names):
                raise Refused(403, f"web pages of {origin} may not use this server without an API key")

        def answer(self, routes):
            path = urlsplit(self.path).path
            try:
                self.check(path)
                if voices.handle(self):
                    return
                if path not in routes:
                    if self.command == "GET" and console.get(self):
                        return
                    raise Refused(404, f"no {self.command} {path} here")
                routes[path]()
            except Refused as e:
                self.refuse(e)
            except TimeoutError:
                self.close_connection = True

        def do_GET(self):
            self.answer({"/health": self.health, "/v1/models": self.models})

        def do_POST(self):
            self.answer({"/v1/audio/speech": self.speech, "/api/monitor/clear": self.clear})

        def do_DELETE(self):
            self.answer({})

        def health(self):
            self.send_json(200, {"status": "ok", "model": MODEL, "loaded": console.context is not None,
                                 "queued": console.queued})

        def models(self):
            self.send_json(200, {"object": "list", "data": [
                {"id": MODEL, "object": "model", "created": 0, "owned_by": "fishaudio"}]})

        def clear(self):
            self.close_connection = True    # a body is not read
            self.send_json(200, console.clear())

        def body(self):
            # A page of another site can't send this type without asking first.
            if self.headers.get_content_type() != "application/json":
                raise Refused(415, "send application/json")
            try:
                size = int(self.headers["Content-Length"])
            except (TypeError, ValueError):
                raise Refused(411, "send a Content-Length") from None
            if not 0 <= size <= BODY:
                raise Refused(413, f"a request can have up to {BODY} bytes")
            return self.rfile.read(size)

        def speech(self):
            *job, noted = _options(self.body(), voices)
            kind, request = noted["response_format"], Request(*job)
            queue.put(request, noted)
            while not request.done.wait(.25):
                if not request.gone.is_set() and _left(self.connection):
                    self.close_connection = True
                    queue.leave(request)
            left = request.gone.is_set()
            queue.leave(request)
            if left:
                console.finished(request.number, status=LEFT, error="the client left")
                return
            if request.audio is None:
                console.finished(request.number, status=request.error.status, error=str(request.error))
                raise request.error
            file = io.BytesIO()
            soundfile.write(file, np.frombuffer(_pcm16(request.audio), "<i2"), sample_rate, format=kind.upper())
            audio = file.getvalue()
            console.finished(request.number, audio, TYPES[kind])
            self.send_response(200)
            self.send_header("Content-Type", TYPES[kind])
            self.send_header("Content-Length", str(len(audio)))
            self.end_headers()
            self.wfile.write(audio)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="HTTP speech server with Basalt and Fish Audio Drama 3")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--voices", type=Path, default=Path("voices"), help="folder of saved voices (default: %(default)s)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on, 0.0.0.0 for the network (default: %(default)s)")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--api-key", default="", help="ask every client for this key")
    ap.add_argument("--api-key-file", help="read the key from the first line of a file")
    ap.add_argument("--batch", type=int, choices=(1, 2, 4, 8), default=4,
                    help="requests to speak at the same time (default: %(default)s)")
    ap.add_argument("--max-frames", type=int, default=DRAMA3_CHUNK_MAX_NEW_TOKENS,
                    help="generation limit per attempt, 1 to 2048 (default: %(default)s)")
    ap.add_argument("--cpu-experts", action=argparse.BooleanOptionalAction, default=True,
                    help="let the processor compute most of the experts that are not in VRAM")
    a = ap.parse_args()
    try:
        key = api_key_of(api_key_from_file(a.api_key_file) if a.api_key_file else a.api_key)
    except ValueError as e:
        ap.error(str(e))
    # A prompt holds the voices, the first and the latest chunk with their audio, and the chunk to speak.
    room = min(DRAMA3_MAX_PROMPT_ROWS, VOICE_ROWS + 2 * (CHUNK_ROWS + a.max_frames) + CHUNK_ROWS)
    console = Console(MODEL)
    session = SpeechSession(a.model, max_frames=a.max_frames, cpu_experts=a.cpu_experts, lines=a.batch, room=room,
                            watch=console)
    queue = Queue(console)
    handler = make_handler(queue, console, Voices(a.voices, session.pack), host_names_for(a.host), key)
    try:
        server = Server((a.host, a.port), handler)
    except OSError as e:
        ap.error(f"can't listen on {a.host}:{a.port}: {e.strerror}")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        print(f"Listening on http://{url_host(a.host)}:{a.port}", flush=True)
        if exposed_without_key(a.host, key):
            print("Anyone on the network can use this server. Set --api-key to ask for a key", flush=True)
        with session:
            console.ready(a.batch, room + a.max_frames)
            print(f"Ready to speak {a.batch} requests at the same time", flush=True)
            session.serve(lambda wait: queue.next(session, wait))
    except KeyboardInterrupt:
        print("Stopping", flush=True)
    finally:
        queue.close()
        console.close()
        server.shutdown()


if __name__ == "__main__":
    sys.exit(main())
