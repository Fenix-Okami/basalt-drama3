"""Basalt's web console for Drama 3: the page's files and the state stream that moves its figures and its expert map."""
from __future__ import annotations

import collections
import json
import sys
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from serve import web_files
from serve.api.logs import stream_logs
from serve.engine.console import ConsoleLines, hardware_view, norm_bus
from serve.security import frame_ancestors
from serve.util.logbuf import LogBuffer, TeeStream
from serve.util.telemetry import Telemetry
from serve.util.ui_state import UIState, stream_state

LOOKUPS = 40 * 8      # experts that one row uses
RATE_S = 2            # the page says that its rates cover this long
MAP_S = 1
REQUESTS = 50         # finished ones to keep
TEXT = 20000          # characters of a text to keep
AUDIO = 64 << 20      # bytes of audio to keep
BEST_FRAMES = 64      # about 3 s of speech, for the best speed
PATH = "/v1/audio/speech"
EPOCH = time.time() - time.perf_counter()
LEFT = 499            # the status of a request whose client left
TYPES = {"css": "text/css; charset=utf-8", "js": "text/javascript; charset=utf-8", "svg": "image/svg+xml",
         "png": "image/png", "webp": "image/webp", "woff2": "font/woff2"}


def _now():
    """The time of day, without the 16 ms steps of time.time on Windows."""
    return EPOCH + time.perf_counter()


class _Publisher(UIState):
    """UIState asks a router for its frames. This one stands in for the router and asks the console."""
    services = ()

    def __init__(self, console):
        super().__init__(self)
        self.console = console

    def _key(self):
        return self.console._key()

    def starting_frame(self):
        return self.console._state()


class _Client:
    """A request as the event streams of serve/ see one."""

    def __init__(self, handler, stop):
        self.handler, self.path = handler, handler.path
        self.connection, self.wfile = handler.connection, handler.wfile
        self.server = SimpleNamespace(log_stop=stop)
        handler.close_connection = True

    def _sse(self):
        _head(self.handler, 200, {"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                                  "X-Accel-Buffering": "no"})

    def _json(self, status, value):
        _json(self.handler, status, value)


def _head(handler, status, headers):
    handler.send_response(status)
    for name, value in headers.items():
        handler.send_header(name, str(value))
    handler.end_headers()


def _json(handler, status, value):
    body = json.dumps(value).encode()
    _head(handler, status, {"Content-Type": "application/json", "Content-Length": len(body)})
    handler.wfile.write(body)


class Console:
    """What the page shows. The server tells of each request, the model's thread of its takes, and `get` answers from any
    thread. A take's `request` is the number that `arrived` returned.

    The page's log pane shows what the process prints until `close`."""

    def __init__(self, model, gpu=0):
        self.model = model
        self.backbone = None    # once it loads
        self.context = None     # unknown while the model loads
        self.slots = []         # by line: its latest take
        self.requests = {}      # by number, in order of arrival
        self.count = 0
        self.totals = dict.fromkeys(("requests", "prompt", "reused", "written", "prompt_ms", "decode_ms"), 0)
        self.totals["since"] = _now()
        self.best = {}
        self.steps = collections.deque(maxlen=1024)           # (time, lines) of each step
        self.reads = collections.deque(maxlen=64)             # (time, rows, seconds) of each prompt
        self.experts, self.mapped = ConsoleLines(), 0
        self.map = None                                       # the last one read from the card
        self.counts = (0, 0, 0)                               # rows, copied and computed experts at the last map
        self.lock = threading.Lock()
        self.logs, self.out = LogBuffer(), sys.stdout
        self.tee = sys.stdout = TeeStream(self.out, self.logs, "eng")
        self.telemetry = Telemetry(extra=self._speeds, gpu_indices=[gpu])
        self.publisher = _Publisher(self)

    @property
    def queued(self):
        """How many requests wait for a line."""
        with self.lock:
            return sum(r["state"] == "queued" for r in self.requests.values())

    def ready(self, lines, context):
        """The model is loaded."""
        if self.backbone:
            self._read_map(self.backbone)
        with self.lock:
            self.context = context
            self.slots = [{"id": i, "n_ctx": context, "is_processing": False, "state": "idle", "ctx_used": 0}
                          for i in range(lines)]

    def arrived(self, body):
        """A request came in. Returns its number."""
        text = body["input"]
        with self.lock:
            self.count += 1
            self.requests[self.count] = {
                "id": f"r_{self.count:04d}", "state": "queued", "body": {**body, "input": text[:TEXT]},
                "cut": len(text) > TEXT, "arrived": _now(), "slot": None, "ttft_s": None, "prompt": 0, "reused": 0,
                "written": 0, "prompt_ms": 0, "decode_ms": 0, "used": 0, "copied": 0, "computed": 0, "status": None,
                "error": None, "audio": None}
            return self.count

    def finished(self, number, audio=None, kind=None, status=200, error=None):
        """The request has its answer: `audio` in the format `kind`, or an error."""
        with self.lock:
            r = self.requests[number]
            r.update(state="error" if error else "completed", status=status, error=error, seconds=_now() - r["arrived"],
                     audio=audio and (kind, audio))
            self.totals["requests"] += 1
            for key, rows, ms, least in (("decode", r["written"], r["decode_ms"], BEST_FRAMES),
                                         ("prefill", r["prompt"] - r["reused"], r["prompt_ms"], 1)):
                rate = rows / ms * 1000 if ms > 0 else 0
                if not error and rows >= least and rate > self.best.get(key, {}).get("tok_s", 0):
                    self.best[key] = {"tok_s": round(rate, 1), "id": r["id"], "time": r["arrived"],
                                      "output_tokens" if key == "decode" else "read_tokens": rows}
            done = [n for n, r in self.requests.items() if r["status"]]
            for n in done[:-REQUESTS]:
                del self.requests[n]
            room = AUDIO
            for r in reversed(self.requests.values()):
                if r["audio"] and (room := room - len(r["audio"][1])) < 0:
                    r["audio"] = None

    def close(self):
        """End the streams and the sampling."""
        self.publisher.close()
        self.telemetry.stop()
        if sys.stdout is self.tee:
            sys.stdout = self.out

    # The model's thread calls these.

    def loading(self, backbone):
        """The model is about to load its backbone."""
        self.backbone = backbone

    def reading(self, take):
        """The take's line starts to read its prompt."""
        with self.lock:
            self.requests[take.request].update(state="generating", slot=take.line)
            self.slots[take.line].update(
                take=take, is_processing=True, state="prefill", started=_now(), prompt_tokens=len(take.prompt),
                max_tokens=take.limit, reused=None, prompt_ms=None, ttft_s=None, path=PATH, counts=self.counts)

    def speaking(self, take):
        """The prompt is read."""
        now, slot = _now(), self.slots[take.line]
        with self.lock:
            seconds = now - slot["started"]
            self.reads.append((now, len(take.prompt) - take.reused, seconds))
            slot.update(state="decoding", reused=take.reused, prompt_ms=seconds * 1000)

    def step(self, takes, backbone):
        """Each take has its next frame, and the backbone is at rest."""
        now = _now()
        with self.lock:
            self.steps.append((now, [take.line for take in takes]))
            for take in takes:
                r = self.requests[take.request]
                if r["ttft_s"] is None:
                    r["ttft_s"] = now - r["arrived"]
                self.slots[take.line]["ttft_s"] = r["ttft_s"]
        if now - self.mapped >= MAP_S:
            self._read_map(backbone)

    def _read_map(self, backbone):
        self.mapped = _now()
        m = backbone.map()
        self.experts.feed(f"XMAP {'experts' if m.experts else 'weights'} {m.total} "
                          f"{''.join(map(str, m.homes[:m.cells]))} {','.join(map(str, m.uses[:m.cells]))}")
        with self.lock:
            self.map, self.counts = m, (m.rows, m.copied, m.computed)

    def done(self, take):
        """The take ended."""
        now, slot, written = _now(), self.slots[take.line], len(take.frames)
        with self.lock:
            read, prompt_ms = slot["prompt_tokens"], slot["prompt_ms"]
            rows, copied, computed = (b - a for a, b in zip(slot["counts"], self.counts))
            r = self.requests[take.request]
            for key, n in (("prompt", read), ("reused", take.reused), ("written", written), ("prompt_ms", prompt_ms),
                           ("decode_ms", (now - slot["started"]) * 1000 - prompt_ms)):
                r[key] += n
                self.totals[key] += n
            for key, n in (("used", rows * LOOKUPS), ("copied", copied), ("computed", computed)):
                r[key] += n
            slot.update(take=None, is_processing=False, state="idle", ctx_used=read + written)

    # The publisher and the sampler call these.

    def _rate(self, line=None):
        """Frames a second lately, of one line or of all. None before the second frame. Call it with the lock held."""
        since = _now() - RATE_S
        steps = [(t, len(lines) if line is None else 1) for t, lines in self.steps
                 if t >= since and (line is None or line in lines)]
        span = steps[-1][0] - steps[0][0] if steps else 0
        return sum(n for _, n in steps[1:]) / span if span > 0 else None

    def _read_rate(self):
        """Prompt rows a second lately, None without a prompt. Call it with the lock held."""
        reads = [(rows, seconds) for t, rows, seconds in self.reads if t >= _now() - RATE_S]
        seconds = sum(s for _, s in reads)
        return sum(rows for rows, _ in reads) / seconds if seconds else None

    def _speeds(self):
        with self.lock:
            return {"tok_s": self._rate() or 0.0, "prefill_tok_s_mean": self._read_rate() or 0.0,
                    "slot_tok_s": [self._rate(slot["id"]) or 0.0 for slot in self.slots]}

    def _loaded(self):
        """How much of the backbone is in place, in percent. None before it is known."""
        done, total = self.backbone.progress() if self.backbone and self.context is None else (0, 0)
        return min(99, 100 * done // total) if total else None

    def _key(self):
        percent = self._loaded()
        with self.lock:
            return (self.context, percent, [(n, r["state"]) for n, r in self.requests.items()],
                    [slot["state"] for slot in self.slots])

    @staticmethod
    def _row(r):
        """A finished request as the Console page lists it."""
        used, copied = r["used"], r["copied"]
        return {"id": r["id"], "slot": r["slot"], "path": PATH, "time": r["arrived"], "duration_s": round(r["seconds"], 1),
                "finish": "stop" if not r["error"] else "cancel" if r["status"] == LEFT else "error",
                "prompt_tokens": r["prompt"], "reused": r["reused"], "output_tokens": r["written"],
                "prompt_ms": r["prompt_ms"] or None, "ttft_s": r["ttft_s"], "decode_tok_s": Console._decode_rate(r),
                # The page takes the experts copied over PCIe out of the hit rate's lookups.
                "hit_rate": max(0, 1 - r["computed"] / (used - copied)) if used > copied else None,
                "pcie_share": min(1, copied / used) if used else None}

    @staticmethod
    def _decode_rate(r):
        return round(r["written"] / r["decode_ms"] * 1000, 1) if r["written"] and r["decode_ms"] > 0 else None

    def _state(self):
        percent, hardware = self._loaded(), self.telemetry.snapshot()
        now = _now()
        with self.lock:
            rows = []
            for slot in self.slots:
                row = {k: v for k, v in slot.items() if k not in ("take", "counts")}
                if slot["is_processing"]:
                    row["generated"] = len(slot["take"].frames)
                    row["ctx_used"] = row["prompt_tokens"] + row["generated"]
                    row["tok_s"] = self._rate(slot["id"])
                rows.append(row)
            busy = [row for row in rows if row["is_processing"]]
            state = ("loading" if self.context is None else "idle" if not busy else
                     "generating" if any(row["state"] == "decoding" for row in busy) else "reading")
            queue = [{"api": "speech", "text": r["body"]["input"][:200], "prompt_tokens": None,
                      "waited_s": round(now - r["arrived"], 1)} for r in self.requests.values() if r["state"] == "queued"]
            live = {"state": state, "load": {"percent": percent}, "queued": len(queue), "queue": queue,
                    "slots": {"total": len(rows), "active": len(busy), "queue_depth": len(queue)}}
            if state == "generating":
                live["tok_s"] = self._rate()
            elif state == "reading":
                live["prefill_tok_s_mean"] = self._read_rate()
            if busy:
                newest = max(busy, key=lambda row: row["started"])
                live.update(prompt_tokens=newest["prompt_tokens"], generated=newest["generated"],
                            elapsed_s=round(now - newest["started"], 1))
            requests = [self._row(r) for r in reversed(self.requests.values()) if r["status"]]
            totals, best, m = dict(self.totals), dict(self.best), self.map
        engine, info, cards = {"model": self.model, "max_context": self.context}, {}, {}
        if m and m.experts:
            engine.update(expert_slots=m.held, expert_total=m.total)
            info = {"ram_experts_mib": m.total * m.expert_bytes >> 20}    # RAM has a copy of all of them
            cards = {norm_bus(gpu.get("bus")): {"expert_slots": m.held, "experts": m.held * m.expert_bytes, "kv": None}
                     for gpu in hardware["static"].get("gpus") or []}
        elif m:
            engine["gpu_weight_bytes"] = m.total
        return {"models": [{"id": self.model, "status": {"value": "loading" if state == "loading" else "loaded"}}],
                "engine": engine, "speech": True, "live": live, "slots": rows, "requests": requests, "totals": totals,
                "best": best, "experts_map": self.experts.expert_map(), "history": hardware["history"],
                "hardware": hardware_view(hardware["now"], hardware["static"], info, cards, []),
                "hardware_static": hardware["static"]}

    def _record(self, r, whole):
        """A request as the Requests page shows it, `whole` with its text."""
        done = r["status"] is not None
        record = {"id": r["id"], "path": PATH, "model": self.model, "state": r["state"], "started_at": r["arrived"],
                  "wallclock_s": r["seconds"] if done else None, "first_token_s": r["ttft_s"], "http_status": r["status"],
                  "response_format": r["body"].get("response_format"), "error": r["error"] and {"message": r["error"]},
                  "usage": {"prompt_tokens": r["prompt"], "completion_tokens": r["written"]} if done else None,
                  "timings": {"cache_n": r["reused"], "prompt_ms": r["prompt_ms"],
                              "predicted_per_second": self._decode_rate(r)}}
        if whole:
            record.update(speech=True, input=json.dumps(r["body"], ensure_ascii=False, indent=2), input_truncated=r["cut"],
                          audio=r["audio"] is not None)
        return record

    def clear(self):
        """Forget the finished requests. Returns the answer to POST /api/monitor/clear."""
        with self.lock:
            self.requests = {n: r for n, r in self.requests.items() if not r["status"]}
            return {"remaining": len(self.requests)}

    def _monitor(self, handler, path, wanted):
        """Answer with the list of requests, or with one of them or its audio."""
        with self.lock:
            found = next((r for r in self.requests.values() if r["id"] == wanted), None)
            if not wanted:
                listed = [self._record(r, False) for r in reversed(self.requests.values())]
                value = {"requests": listed, "in_flight": sum(r["http_status"] is None for r in listed), "capacity": REQUESTS}
            elif found:
                value = self._record(found, True)
            audio = found and found["audio"]
        sound = path.endswith("/audio")
        if not audio if sound else wanted and not found:
            _json(handler, 404, {"error": {"message": "the server no longer has this request"}})
        elif sound:
            _head(handler, 200, {"Content-Type": audio[0], "Content-Length": len(audio[1]), "Cache-Control": "no-store"})
            handler.wfile.write(audio[1])
        else:
            _json(handler, 200, value)

    def get(self, handler):
        """Answer a GET request for the page, its files or its streams. Return False for any other path."""
        url = urlsplit(handler.path)
        if url.path == "/api/state/stream":
            stream_state(_Client(handler, self.publisher.stop), self.publisher)
        elif url.path == "/api/logs/stream":
            stream_logs(_Client(handler, self.publisher.stop), self.logs)
        elif url.path in ("/api/monitor", "/api/monitor/audio"):
            self._monitor(handler, url.path, parse_qs(url.query).get("id", [""])[0])
        elif url.path in ("/", "/api-monitor", "/voices"):
            self._file(handler, web_files.page(), "text/html; charset=utf-8", "no-cache")
        else:
            _, folder, name = (url.path.split("/", 2) + [""])[:3]
            kind = TYPES.get(name.rpartition(".")[2])
            if folder not in ("web", "fonts") or not kind or "/" in name or "\\" in name:
                return False
            asset = web_files.load(web_files.WEB / ("fonts" if folder == "fonts" else "") / name)
            if not asset:
                return False
            fixed = parse_qs(url.query).get("v") == [asset.hash]
            self._file(handler, asset, kind, "max-age=31536000, immutable" if fixed else "no-cache")
        return True

    @staticmethod
    def _file(handler, asset, kind, cache):
        gz = asset.gz is not None and web_files.accepts_gzip(handler.headers.get("Accept-Encoding", ""))
        body = asset.gz if gz else asset.body
        _head(handler, 200, {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": cache,
                             "Vary": "Accept-Encoding", "Content-Security-Policy": frame_ancestors(),
                             **({"Content-Encoding": "gzip"} if gz else {})})
        handler.wfile.write(body)
