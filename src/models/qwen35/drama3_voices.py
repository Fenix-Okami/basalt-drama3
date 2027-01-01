"""Saved voices for Drama 3: a folder of named samples with their words, and the HTTP routes that change it."""
from __future__ import annotations

import base64
import binascii
import io
import json
import re
import secrets
import shutil
import threading
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import numpy as np
import soundfile
import torch

from src.models.qwen35.drama3 import _codec, _sample
from fish_speech.models.text2semantic.fish_omni.generate import SPEAKER_TAG_PATTERN, validate_drama3_text

ROUTE = "/v1/audio/voices"
RATE = 44100
BODY_MAX = 30 << 20           # a minute of 24-bit stereo at 48 kHz in base64 is 23 MB
SECONDS = 1, 60
NAME = re.compile(r"[^\W_][\w .'-]{0,39}")
RESERVED = {"default", "none"}


class _Refused(Exception):
    """The request can't be met. The arguments are the HTTP status and the reason."""


class Voices:
    """Each voice is a folder with voice.json (name, text), sample.wav and codes.npy, what the codec makes of the sample."""

    def __init__(self, folder, pack):
        self.folder, self.pack = Path(folder), pack
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock, self.saving = threading.Lock(), threading.Lock()
        self.voices = {}      # by case-folded name
        for path in sorted(self.folder.glob("[!.]*/voice.json")):
            try:
                self._add(path.parent)
            except (OSError, ValueError, KeyError, TypeError) as e:
                print(f"Skipped the voice in {path.parent}: {e}", flush=True)

    def _add(self, folder):
        info = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
        codes = torch.from_numpy(np.load(folder / "codes.npy", allow_pickle=False))
        voice = {"name": info["name"], "text": info["text"], "seconds": info["seconds"], "created": info["created"],
                 "codes": codes, "folder": folder}
        with self.lock:
            self.voices[voice["name"].casefold()] = voice
        return voice

    def get(self, name):
        """The transcript and the CPU codes [10, frames] of a voice. KeyError if there is none of that name."""
        voice = self._find(name)
        return voice["text"], voice["codes"]

    def _find(self, name):
        with self.lock:
            voice = self.voices.get(name.casefold())
        if voice is None:
            raise KeyError(name)
        return voice

    def list(self):
        with self.lock:
            voices = sorted(self.voices.values(), key=lambda v: v["name"].casefold())
        return [self._shown(v) for v in voices]

    @staticmethod
    def _shown(voice):
        return {k: voice[k] for k in ("name", "text", "seconds", "created")}

    def save(self, name, text, recording):
        """Add a voice from the bytes of a WAV, FLAC or MP3 file. ValueError says what is wrong with it."""
        name, text = " ".join(name.split()), " ".join(text.split())
        if not NAME.fullmatch(name):
            raise ValueError("a name has 1 to 40 letters, digits, spaces or . ' - _ and starts with a letter or digit")
        if name.casefold() in RESERVED:
            raise ValueError(f"{name} can't be used as a name")
        if SPEAKER_TAG_PATTERN.search(text):
            raise ValueError("the words of a voice can't hold speaker tags")
        validate_drama3_text(text, "words")
        try:
            audio = _sample(io.BytesIO(recording), RATE)
        except soundfile.SoundFileError:
            raise ValueError("this recording can't be read, use WAV, FLAC or MP3") from None
        except ValueError:
            raise ValueError("there is no speech in this recording") from None
        seconds = len(audio) / RATE
        if not SECONDS[0] <= seconds <= SECONDS[1]:
            raise ValueError(f"a recording lasts {SECONDS[0]} to {SECONDS[1]} s, this one {seconds:.1f} s")
        with self.saving:     # one at a time: the encoder takes several GB of RAM
            with self.lock:
                if name.casefold() in self.voices:
                    raise FileExistsError(name)
            key = secrets.token_hex(6)
            # The voice appears complete or not at all.
            part = self.folder / f".{key}"
            part.mkdir()
            try:
                soundfile.write(part / "sample.wav", audio.numpy(), RATE, subtype="PCM_16")
                np.save(part / "codes.npy", self._encode(part / "sample.wav").numpy())
                info = {"name": name, "text": text, "seconds": round(seconds, 1), "created": int(time.time())}
                (part / "voice.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
                folder = part.rename(self.folder / key)
            finally:
                shutil.rmtree(part, ignore_errors=True)
            return self._shown(self._add(folder))

    @torch.inference_mode()
    def _encode(self, path):
        """Runs on the processor with a codec of its own, so that it takes no VRAM and never waits for the speaker."""
        _, [(_, codes)] = _codec(self.pack, torch.device("cpu"), 0, [(path, "")])
        return codes

    def delete(self, name):
        with self.lock:
            voice = self.voices.pop(name.casefold(), None)
        if voice is None:
            raise KeyError(name)
        shutil.rmtree(voice["folder"])

    def handle(self, handler):
        """Answer a request for the voices. Return False for any other path. The caller has checked the sender."""
        path = urlsplit(handler.path).path
        if path != ROUTE and not path.startswith(ROUTE + "/"):
            return False
        status, kind = 200, "application/json"
        try:
            body = self._answer(handler, path[len(ROUTE) + 1:])
            if isinstance(body, bytes):
                kind = "audio/wav"
            elif handler.command == "POST":
                status = 201
        except _Refused as e:
            status, body = e.args[0], self._error(e.args[1])
        except KeyError as e:
            status, body = 404, self._error(f"there is no voice named {e.args[0]}")
        except FileExistsError as e:
            status, body = 409, self._error(f"there is already a voice named {e.args[0]}")
        except ValueError as e:
            status, body = 400, self._error(str(e))
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", kind)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        handler.wfile.write(body)
        return True

    @staticmethod
    def _error(message):
        return {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": None}}

    def _answer(self, handler, rest):
        name, _, part = rest.partition("/")
        name = unquote(name)
        match handler.command, bool(name), part:
            case "GET", False, "":
                return {"object": "list", "data": self.list()}
            case "POST", False, "":
                return self.save(*self._body(handler))
            case "GET", True, "sample":
                return (self._find(name)["folder"] / "sample.wav").read_bytes()
            case "DELETE", True, "":
                self.delete(name)
                return {"name": name, "deleted": True}
        handler.close_connection = True      # a body may be left unread
        raise _Refused(404, f"no such route: {handler.command} {quote(urlsplit(handler.path).path)}")

    @staticmethod
    def _body(handler):
        length = handler.headers.get("Content-Length", "")
        if not length.isdecimal() or int(length) > BODY_MAX:
            handler.close_connection = True
            if length.isdecimal():
                raise _Refused(413, f"a voice is limited to {BODY_MAX >> 20} MB")
            raise _Refused(411, "send a Content-Length")
        body = handler.rfile.read(int(length))
        try:
            sent = json.loads(body)
            name, text, audio = (sent[k] for k in ("name", "text", "audio"))
            if not all(isinstance(v, str) for v in (name, text, audio)):
                raise TypeError
            return name, text, base64.b64decode(audio, validate=True)
        except (KeyError, TypeError, binascii.Error, ValueError):
            raise ValueError('send {"name": ..., "text": ..., "audio": BASE64} as JSON') from None
