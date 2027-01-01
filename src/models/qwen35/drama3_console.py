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
from serve.engine.console import ConsoleLines, hardware_view
from serve.security import frame_ancestors
from serve.util.logbuf import LogBuffer, TeeStream
from serve.util.telemetry import Telemetry
from serve.util.ui_state import UIState, stream_state

LOOKUPS = 40 * 8      # experts that one row uses
RATE_S = 2            # the page says that its rates cover this long
MAP_S = 1
REQUESTS = 50
TYPES = {"css": "text/css; charset=utf-8", "js": "text/javascript; charset=utf-8", "svg": "image/svg+xml",
         "png": "image/png", "webp": "image/webp", "woff2": "font/woff2"}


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
    """What the page shows. The model's thread reports each take and `get` answers from any thread.

    The page's log pane shows what the process prints until `close`."""

    def __init__(self, model, gpu=0):
        self.model = model
        self.queued = 0         # texts that wait for a line, set by the owner
        self.context = None     # unknown while the model loads
        self.slots = []         # by line: its latest take
        self.requests = collections.deque(maxlen=REQUESTS)    # finished takes, newest first
        self.totals = dict.fromkeys(("requests", "prompt", "reused", "written", "prompt_ms", "decode_ms"), 0)
        self.totals["since"] = time.time()
        self.steps = collections.deque(maxlen=1024)           # (time, lines) of each step
        self.experts, self.mapped = ConsoleLines(), 0
        self.counts = (0, 0, 0)                               # rows, copied and computed experts at the last map
        self.weight_bytes = None                              # the layers' size when the card holds all of them
        self.lock = threading.Lock()
        self.logs, self.out = LogBuffer(), sys.stdout
        self.tee = sys.stdout = TeeStream(self.out, self.logs, "eng")
        self.telemetry = Telemetry(extra=self._speeds, gpu_indices=[gpu])
        self.publisher = _Publisher(self)

    def ready(self, lines, context):
        """The model is loaded."""
        with self.lock:
            self.context = context
            self.slots = [{"id": i, "n_ctx": context, "is_processing": False, "state": "idle", "ctx_used": 0}
                          for i in range(lines)]

    def close(self):
        """End the streams and the sampling."""
        self.publisher.close()
        self.telemetry.stop()
        if sys.stdout is self.tee:
            sys.stdout = self.out

    # The model's thread calls these.

    def reading(self, take):
        """The take's line starts to read its prompt."""
        with self.lock:
            self.slots[take.line].update(
                take=take, is_processing=True, state="prefill", started=time.time(), prompt_tokens=len(take.prompt),
                max_tokens=take.limit, reused=None, prompt_ms=None, counts=self.counts)

    def speaking(self, take):
        """The prompt is read."""
        slot = self.slots[take.line]
        with self.lock:
            slot.update(state="decoding", reused=take.reused, prompt_ms=(time.time() - slot["started"]) * 1000)

    def step(self, takes, backbone):
        """Each take has its next frame, and the backbone is at rest."""
        now = time.time()
        with self.lock:
            self.steps.append((now, [take.line for take in takes]))
        if now - self.mapped < MAP_S:
            return
        self.mapped = now
        m = backbone.map()
        self.experts.feed(f"XMAP {'experts' if m.experts else 'weights'} {m.total} "
                          f"{''.join(map(str, m.homes[:m.cells]))} {','.join(map(str, m.uses[:m.cells]))}")
        with self.lock:
            self.counts = m.rows, m.copied, m.computed
            self.weight_bytes = None if m.experts else m.total

    def done(self, take):
        """The take ended."""
        now, slot, written = time.time(), self.slots[take.line], len(take.frames)
        with self.lock:
            read, prompt_ms = slot["prompt_tokens"], slot["prompt_ms"]
            decode_ms = (now - slot["started"]) * 1000 - prompt_ms
            rows, copied, computed = (b - a for a, b in zip(slot["counts"], self.counts))
            used = rows * LOOKUPS
            for key, n in (("requests", 1), ("prompt", read), ("reused", take.reused), ("written", written),
                           ("prompt_ms", prompt_ms), ("decode_ms", decode_ms)):
                self.totals[key] += n
            self.requests.appendleft({
                "id": f"r_{self.totals['requests']:04d}", "slot": take.line, "path": "speech", "time": slot["started"],
                "duration_s": round(now - slot["started"], 1), "finish": "stop" if take.reason == "eos" else take.reason,
                "prompt_tokens": read, "reused": take.reused, "output_tokens": written, "prompt_ms": prompt_ms,
                "decode_tok_s": round(written / decode_ms * 1000, 1) if written and decode_ms > 0 else None,
                # The page takes the experts copied over PCIe out of the hit rate's lookups.
                "hit_rate": max(0, 1 - computed / (used - copied)) if used > copied else None,
                "pcie_share": min(1, copied / used) if used else None})
            slot.update(take=None, is_processing=False, state="idle", ctx_used=read + written)

    # The publisher and the sampler call these.

    def _rate(self, line=None):
        """Frames a second lately, of one line or of all. None before the second frame. Call it with the lock held."""
        since = time.time() - RATE_S
        steps = [(t, len(lines) if line is None else 1) for t, lines in self.steps
                 if t >= since and (line is None or line in lines)]
        span = steps[-1][0] - steps[0][0] if steps else 0
        return sum(n for _, n in steps[1:]) / span if span > 0 else None

    def _speeds(self):
        with self.lock:
            return {"tok_s": self._rate() or 0.0, "prefill_tok_s_mean": None,
                    "slot_tok_s": [self._rate(slot["id"]) or 0.0 for slot in self.slots]}

    def _key(self):
        with self.lock:
            return self.context, self.queued, self.totals["requests"], [slot["state"] for slot in self.slots]

    def _state(self):
        hardware = self.telemetry.snapshot()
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
            live = {"state": state, "load": {}, "queued": self.queued, "queue": [],
                    "slots": {"total": len(rows), "active": len(busy), "queue_depth": self.queued}}
            if state == "generating":
                live["tok_s"] = self._rate()
            if busy:
                newest = max(busy, key=lambda row: row["started"])
                live.update(prompt_tokens=newest["prompt_tokens"], generated=newest["generated"],
                            elapsed_s=round(time.time() - newest["started"], 1))
            requests, totals, weight_bytes = list(self.requests), dict(self.totals), self.weight_bytes
        return {"models": [{"id": self.model, "status": {"value": "loading" if state == "loading" else "loaded"}}],
                "engine": {"model": self.model, "max_context": self.context, "gpu_weight_bytes": weight_bytes},
                "speech": True, "live": live, "slots": rows, "requests": requests, "totals": totals, "best": {},
                "experts_map": self.experts.expert_map(), "history": hardware["history"],
                "hardware": hardware_view(hardware["now"], hardware["static"], {}, {}, []),
                "hardware_static": hardware["static"]}

    def _takes(self):
        """The finished takes for the Requests view. Their texts stay out of it."""
        with self.lock:
            return [{"id": r["id"], "path": r["path"], "model": self.model, "state": "completed", "input": "{}",
                     "started_at": r["time"], "wallclock_s": r["duration_s"],
                     "usage": {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["output_tokens"]},
                     "timings": {"cache_n": r["reused"], "prompt_ms": r["prompt_ms"],
                                 "predicted_per_second": r["decode_tok_s"]}} for r in self.requests]

    def clear(self):
        """Forget the finished takes. Returns the answer to POST /api/monitor/clear."""
        with self.lock:
            self.requests.clear()
        return {"remaining": 0}

    def get(self, handler):
        """Answer a GET request for the page, its files or its streams. Return False for any other path."""
        url = urlsplit(handler.path)
        if url.path == "/api/state/stream":
            stream_state(_Client(handler, self.publisher.stop), self.publisher)
        elif url.path == "/api/logs/stream":
            stream_logs(_Client(handler, self.publisher.stop), self.logs)
        elif url.path == "/api/monitor":
            takes = self._takes()
            wanted = parse_qs(url.query).get("id")
            found = [take for take in takes if [take["id"]] == wanted]
            _json(handler, 200, found[0] if found else {"requests": takes, "in_flight": 0, "capacity": REQUESTS})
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
