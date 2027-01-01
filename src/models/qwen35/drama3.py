"""Offline Drama 3 synthesis. Basalt draws the audio frames, Fish's code builds the prompts and decodes the waveform."""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
import wave
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import numpy as np
import soundfile
import torch
import torchaudio
from fish_speech.models.text2semantic.fish_omni.chunking import (
    DRAMA3_CHUNK_MAX_NEW_TOKENS, DRAMA3_HISTORY_RECENT_TURNS, PROTECTED_SPAN, SENTENCE_ENDS, Drama3History,
    split_drama3_text,
)
from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
from fish_speech.models.text2semantic.fish_omni.generate import (
    DRAMA3_MAX_PROMPT_ROWS, Drama3PromptTooLongError, build_drama3_prompt, SPEAKER_TAG_PATTERN, validate_drama3_text,
)
from fish_speech.models.text2semantic.fish_omni.tower import (
    RAS_WINDOW_FRAMES, RESIDUAL_CODEBOOK_SIZE, FishOmniAudioDecoder, load_audio_decoder_weights,
)
from safetensors.torch import load
from tokenizers import Tokenizer

from tools.model_file import ModelFile

LIBRARY = Path(__file__).resolve().parents[3] / "bin" / (
    "basalt-drama3.dll" if sys.platform == "win32" else "libbasalt-drama3.so")
CODEC_SHA256 = "74fc41c5a7151c6f350af8bd7e5d6e3accfcc7f3dfbfac23afd35af07052bb2f"


class _Map(ct.Structure):
    _fields_ = [("experts", ct.c_int), ("cells", ct.c_int), ("total", ct.c_int64), ("homes", ct.c_uint8 * 576),
                ("uses", ct.c_uint32 * 576), ("rows", ct.c_uint64), ("copied", ct.c_uint64), ("computed", ct.c_uint64),
                ("held", ct.c_int64), ("expert_bytes", ct.c_int64)]


def _library():
    lib = ct.CDLL(str(LIBRARY))
    ptr = ct.c_void_p
    lib.drama3_open.argtypes = (ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int)
    lib.drama3_open.restype = ptr
    lib.drama3_load_progress.argtypes = (ptr, ptr)
    lib.drama3_load_progress.restype = None
    lib.drama3_close.argtypes = (ptr,)
    lib.drama3_close.restype = None
    lib.drama3_error.argtypes = ()
    lib.drama3_error.restype = ct.c_char_p
    lib.drama3_select.argtypes = (ptr, ct.c_int)
    lib.drama3_prefill_embeddings_cuda.argtypes = (ptr, ptr, ct.c_int, ptr, ptr, ptr)
    lib.drama3_step_cuda.argtypes = (ptr, ptr, ct.c_int, ptr, ptr, ptr)
    lib.drama3_step_lines_cuda.argtypes = (ptr, ptr, ct.c_int, ptr, ptr, ptr, ptr)
    lib.drama3_keep.argtypes = lib.drama3_rewind.argtypes = (ptr,)
    lib.drama3_map.argtypes = (ptr, ptr)
    lib.drama3_tower_open.argtypes = (ptr, ct.c_int, ct.c_int)
    lib.drama3_tower_open.restype = ptr
    lib.drama3_tower_close.argtypes = (ptr,)
    lib.drama3_tower_close.restype = None
    lib.drama3_tower_step.argtypes = (ptr, ct.c_int, ptr, ptr)
    return lib


def _checked(pack, name):
    data = pack.read(name)
    if hashlib.sha256(data).digest() != pack.sections[name][2]:
        raise ValueError(f"{name} checksum mismatch")
    return data


def _upload(array, device):
    """Copy a small array to the card without waiting for the work queued there."""
    return torch.as_tensor(array).pin_memory().to(device, non_blocking=True)


class Backbone:
    """Basalt's decoder for several lines, one sequence each. The token embedding stays on the host."""

    def __init__(self, pack, device):
        self.lib = _library()
        self.pack, self.device = pack, device
        self.handle = None
        self.kept = {}    # by line: the rows that its kept state has read, and their hidden rows
        path, start, size = pack.at("gguf")
        info = json.loads(_checked(pack, "meta"))["tensors"]["token_embd.weight"]
        if (info["type"] != "BF16" or info["shape"] != [2048, 252288] or
                not 0 <= info["offset"] <= size - 252288 * 2048 * 2):
            raise ValueError("invalid token embedding")
        data = np.memmap(path, mode="c", dtype="<u2", offset=start + info["offset"], shape=(252288, 2048))
        self.table = torch.nn.Embedding.from_pretrained(torch.from_numpy(data).view(torch.bfloat16))

    def embed(self, ids):
        return self.table(ids).to(self.device)

    def open(self, capacity, lines, cpu_experts):
        # The last hidden row and its scores, EOS first, by line.
        self.hidden = torch.zeros(lines, 2048, device=self.device)
        self.scores = torch.zeros(lines, 4097, device=self.device)
        self.handle = self.lib.drama3_open(self.pack.path.encode("utf-8"), capacity, lines, self.device.index, cpu_experts)
        if not self.handle:
            raise RuntimeError(self.lib.drama3_error().decode())

    def progress(self):
        """The bytes that `open` has placed and their total, from any thread. Both 0 before it knows the total."""
        done, total = ct.c_uint64(), ct.c_uint64()
        self.lib.drama3_load_progress(ct.byref(done), ct.byref(total))
        return done.value, total.value

    def close(self):
        if self.handle:
            self.lib.drama3_close(self.handle)
            self.handle = None

    def _check(self, status):
        if status:
            raise RuntimeError(self.lib.drama3_error().decode())

    def _stream(self):
        return torch.cuda.current_stream(self.device).cuda_stream

    def read(self, line, rows, keep):
        """Read a prompt and return its hidden rows. A line reads its first `keep` rows again only if they change."""
        def run(call, part):
            hidden = torch.empty_like(part)
            self._check(call(self.handle, part.data_ptr(), len(part), hidden.data_ptr(), self.scores[line].data_ptr(),
                             self._stream()))
            return hidden

        self._check(self.lib.drama3_select(self.handle, line))
        self.reused = 0    # rows that the line did not read again
        rows = rows.contiguous().float()
        if not keep:
            hidden = run(self.lib.drama3_prefill_embeddings_cuda, rows)
        else:
            known = self.kept.pop(line, None)
            if known and torch.equal(known[0], rows[:keep]):
                self._check(self.lib.drama3_rewind(self.handle))
                self.reused = keep
            else:
                known = rows[:keep].clone(), run(self.lib.drama3_prefill_embeddings_cuda, rows[:keep])
                self._check(self.lib.drama3_keep(self.handle))
            self.kept[line] = known
            hidden = torch.cat((known[1], run(self.lib.drama3_step_cuda, rows[keep:])))
        hidden = hidden.to(torch.bfloat16)
        self.hidden[line] = hidden[-1]
        return hidden

    def step(self, lines, rows):
        """Continue different lines with one row each."""
        rows = rows.contiguous().float()
        hidden, scores = torch.empty_like(rows), torch.empty(len(lines), 4097, device=self.device)
        ids = np.array(lines, np.int32)
        self._check(self.lib.drama3_step_lines_cuda(self.handle, ids.ctypes.data, len(lines), rows.data_ptr(),
                                                    hidden.data_ptr(), scores.data_ptr(), self._stream()))
        at = _upload(lines, self.device)
        self.hidden[at] = hidden.to(torch.bfloat16).float()   # as Fish's tower gets them
        self.scores[at] = scores

    def map(self):
        """Where the experts are and how often each was used since the last map. Call it when a step's results are here."""
        out = _Map()
        self._check(self.lib.drama3_map(self.handle, ct.byref(out)))
        return out


class _Q8(torch.nn.Module):
    """A linear layer in INT8, symmetric with one FP16 scale for every 128 inputs."""

    def __init__(self, weight):
        super().__init__()
        groups = weight.float().unflatten(-1, (-1, 128))
        scales = (groups.abs().amax(-1) / 127).half()
        codes = (groups / scales.float().clamp(min=1e-12)[..., None]).round().clamp(-127, 127)
        self.register_buffer("codes", codes.to(torch.int8).flatten(-2))
        self.register_buffer("scales", scales)

    @property
    def weight(self):
        out = torch.empty(self.codes.shape, dtype=torch.bfloat16, device=self.codes.device)
        torch.mul(self.codes.unflatten(-1, (-1, 128)), self.scales[..., None], out=out.unflatten(-1, (-1, 128)))
        return out

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight)


class _Weights(ct.Structure):
    _fields_ = [("codes", ct.c_void_p), ("scales", ct.c_void_p)]


class _Layer(ct.Structure):
    _fields_ = [(name, _Weights) for name in ("join", "qkv", "out", "gate", "up", "down", "head")] + [
        (name, ct.c_void_p) for name in (
            "embedding", "embedding_norm", "hidden_norm", "attention_norm", "query_norm", "key_norm", "ffn_norm",
            "output_norm", "keys", "values")]


class _Tower(ct.Structure):
    _fields_ = [("layers", _Layer * 13), ("codebooks", ct.c_void_p), ("frequencies", ct.c_void_p),
                ("capacity", ct.c_int)] + [(name, ct.c_void_p) for name in ("hidden", "scores", "noise", "state")]


class CodebookDecoder(FishOmniAudioDecoder):
    """Fish's audio tower with INT8 weights. Fish's code reads the prompts, Basalt draws the frames of all lines."""

    handle = None

    def quantize(self):
        cfg = self.config
        shape = (cfg.dim, cfg.intermediate_size, cfg.n_head, cfg.n_local_heads, cfg.head_dim, cfg.rotary_dim,
                 cfg.vocab_size, cfg.num_codebooks, len(self.shared_layers), cfg.vq_backbone_codebooks, cfg.norm_eps)
        if shape != (2048, 6144, 16, 2, 256, 64, 4096, 10, 4, 1, 1e-6):
            raise ValueError("unexpected Drama 3 codebook decoder")
        for layer in (*self.shared_layers, *self.residual_layers):
            block = layer.transformer_layer
            for module, name in ((layer, "eh_proj"), (block.attention, "wqkv"), (block.attention, "wo"),
                                 (block.feed_forward, "w1"), (block.feed_forward, "w2"), (block.feed_forward, "w3")):
                setattr(module, name, _Q8(getattr(module, name).weight))
        # Reference sampling never draws the other rows.
        for i, head in enumerate(self.codebook_heads):
            self.codebook_heads[i] = _Q8(head.weight[:RESIDUAL_CODEBOOK_SIZE])

    def open(self, capacity, lines):
        self.hidden = torch.zeros(lines, 2048, device=self.device)
        self.scores = torch.zeros(lines, 4097, device=self.device)
        self.noise = torch.zeros(lines, 4097 + 9 * RESIDUAL_CODEBOOK_SIZE, device=self.device)
        self.state = torch.zeros(lines, 1 + 11 + RAS_WINDOW_FRAMES + 1, dtype=torch.int32, device=self.device)
        self.caches = []
        width = self.config.rotary_dim
        self.frequencies = self.config.rope_base ** (
            -torch.arange(0, width, 2, device=self.device, dtype=torch.float32) / width)
        self.norms = []

        def weights(module):
            return _Weights(module.codes.data_ptr(), module.scales.data_ptr())

        def norm(module):
            self.norms.append(1 + module.weight.float())
            return self.norms[-1].data_ptr()

        spec = _Tower(codebooks=self.codebook_embeddings.weight.data_ptr(), frequencies=self.frequencies.data_ptr(),
                      capacity=capacity, hidden=self.hidden.data_ptr(), scores=self.scores.data_ptr(),
                      noise=self.noise.data_ptr(), state=self.state.data_ptr())
        heads = [_Weights()] * len(self.shared_layers) + [weights(head) for head in self.codebook_heads]
        for i, (layer, head) in enumerate(zip((*self.shared_layers, *self.residual_layers), heads, strict=True)):
            block = layer.transformer_layer
            attention, ffn = block.attention, block.feed_forward
            embedding = layer.semantic_embedding if layer.shared else layer.codebook_embedding
            keys, values = torch.zeros(2, lines, 2, capacity, 256, dtype=torch.bfloat16, device=self.device)
            self.caches.append((attention, keys, values))
            spec.layers[i] = _Layer(
                weights(layer.eh_proj), weights(attention.wqkv), weights(attention.wo), weights(ffn.w1),
                weights(ffn.w3), weights(ffn.w2), head, embedding.weight.data_ptr(), norm(layer.enorm),
                norm(layer.hnorm), norm(block.attention_norm), norm(attention.q_norm), norm(attention.k_norm),
                norm(block.ffn_norm), norm(layer.final_layernorm), keys.data_ptr(),
                values.data_ptr())
        # The recorded graph reads these addresses. Write the arrays above in place.
        self.lib = _library()
        self.handle = self.lib.drama3_tower_open(ct.byref(spec), lines, self.device.index)
        if not self.handle:
            raise RuntimeError(self.lib.drama3_error().decode())

    def close(self):
        if self.handle:
            self.lib.drama3_tower_close(self.handle)
            self.handle = None

    def read(self, line, hidden, prompt):
        """Fill a line's cache with a prompt. The first step writes the last row."""
        for attention, keys, values in self.caches:
            attention.k_cache, attention.v_cache = keys[line:line + 1], values[line:line + 1]
        self.prefill(hidden[:-1], torch.arange(len(prompt) - 1, device=self.device), prompt[:-1], prompt[1:])

    def step(self, takes, hidden, scores):
        """Draw the next frame of takes on different lines, from the last hidden row and scores of every line."""
        lines = [take.line for take in takes]
        count = next(n for n in (1, 2, 4, 8) if n >= len(takes))
        # Other lines fill the step up. Their caches get a row that their next prompt overwrites.
        idle = [i for i in range(len(self.state)) if i not in lines][:count - len(takes)]
        state = np.full((count, self.state.size(1)), -1, np.int32)
        state[:, :12] = 0
        state[:, -1] = lines + idle
        for i, take in enumerate(takes):
            self.noise[i].exponential_(generator=take.random)
            window = take.tokens[-RAS_WINDOW_FRAMES:]
            state[i, 0], state[i, 1:12], state[i, 12:12 + len(window)] = len(take.tokens) - 1, take.frame, window
        at = _upload(lines + lines[:1] * len(idle), self.device)
        self.hidden[:count], self.scores[:count] = hidden[at], scores[at]
        self.state[:count] = _upload(state, self.device)
        frames = torch.empty((count, 11), dtype=torch.int32)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if self.lib.drama3_tower_step(self.handle, count, frames.data_ptr(), stream):
            raise RuntimeError(self.lib.drama3_error().decode())
        return frames[:len(takes)].long()


class _Take:
    """One attempt to speak a prompt, for the request of that number. `watch` gets its frames and `random` draws its noise."""

    def __init__(self, prompt, limit, watch, random, request):
        self.prompt, self.limit, self.watch, self.random, self.request = prompt, limit, watch, random, request
        self.tokens = prompt[:, 0].tolist()    # main tokens
        self.frame = prompt[-1].tolist()
        self.frames = []
        self.reason = None    # why it ended

    def add(self, frame, eos):
        """Take the next frame. Return whether to go on."""
        if frame[0] == eos:
            self.reason = "eos"
            return False
        self.frame = frame.tolist()
        self.tokens.append(self.frame[0])
        self.frames.append(frame)
        try:
            self.watch.observe(frame)
        except _Stalled:
            self.reason = "silence"
        else:
            if len(self.frames) == self.limit:
                self.reason = "length"
        return self.reason is None


class Model:
    """Basalt's backbone and codebook decoder. They speak up to `lines` texts at the same time. `watch` is a web console."""

    def __init__(self, pack, cfg, tokenizer, capacity, lines, device, keep=False, cpu_experts=True, watch=None):
        self.cfg, self.tokenizer, self.lines, self.device = cfg, tokenizer, lines, device
        self.keep = keep    # voices start every prompt
        self.watch = watch
        self.backbone, self.tower = Backbone(pack, device), _tower(pack, cfg, device)
        torch.cuda.empty_cache()
        try:
            if watch:
                watch.loading(self.backbone)
            self.tower.open(capacity, lines)
            self.backbone.open(capacity, lines, cpu_experts)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.tower.close()
        self.backbone.close()

    def _rows(self, frames):
        return self.tower.embed_backbone(frames, self.backbone.embed(frames[:, 0]))

    def read(self, take):
        if self.watch:
            self.watch.reading(take)
        started = time.perf_counter()
        prompt = take.prompt
        # Voices are everything before the first user turn. Each line reads them once.
        keep = int((prompt[:, 0] == prompt[0, 0]).nonzero()[1]) if self.keep else 0
        hidden = self.backbone.read(take.line, self._rows(prompt), keep)
        self.tower.read(take.line, hidden, prompt.to(self.device))
        torch.cuda.current_stream(self.device).synchronize()
        take.started, take.reused = time.perf_counter(), self.backbone.reused
        print(f"Prompt {len(prompt)} rows in {take.started - started:.3f} s", flush=True)
        if self.watch:
            self.watch.speaking(take)

    def draw(self, takes):
        frames = self.tower.step(takes, self.backbone.hidden, self.backbone.scores)
        if self.watch:
            self.watch.step(takes, self.backbone)
        return frames

    def feed(self, takes):
        self.backbone.step([take.line for take in takes], self._rows(torch.stack([take.frames[-1] for take in takes])))


def _run(model, following):
    """Speak on all lines at the same time. A line that is done goes on with the utterance that `following(wait)` returns.

    `following` is asked for every free line before each frame and returns None when there is none now. It gets `wait`
    while no line speaks. None ends the run then.
    """
    takes, utterances = [None] * model.lines, [None] * model.lines

    def begin(line):
        while True:
            if not utterances[line]:
                utterances[line] = following(wait=not any(utterances))
                if not utterances[line]:
                    return None
            take = next(utterances[line], None)
            if take:
                take.line = line
                model.read(take)
                return take
            utterances[line] = None

    while True:
        takes = [take or begin(line) for line, take in enumerate(takes)]
        live = [take for take in takes if take]
        if not live:
            return
        going = []
        for take, frame in zip(live, model.draw(live)):
            if take.add(frame, model.cfg.eos_token_id):
                going.append(take)
                continue
            elapsed, count = time.perf_counter() - take.started, len(take.frames)
            print(f"Decoded {count} frames in {elapsed:.3f} s ({count / elapsed:.2f} frames/s)", flush=True)
            if model.watch:
                model.watch.done(take)
            takes[take.line] = None
        if going:
            model.feed(going)


def _speak(model, utterances):
    """Run the utterances, one on each line at a time, and return their audio in order."""
    spoken = {}

    def keep(i, utterance):
        spoken[i] = yield from utterance

    waiting = iter([keep(i, utterance) for i, utterance in enumerate(utterances)])
    _run(model, lambda wait: next(waiting, None))
    return [spoken[i] for i in range(len(spoken))]


def _prompt(chunk, tokenizer, cfg, history, voices=(), room=DRAMA3_MAX_PROMPT_ROWS):
    """A prompt of up to `room` rows, with as much of the history as fits."""
    texts, codes = zip(*voices) if voices else ((), ())
    for turns in history.candidates():
        try:
            rows = build_drama3_prompt(chunk, tokenizer, cfg, texts, codes, turns)
            if len(rows) > room:
                raise Drama3PromptTooLongError(f"prompt has {len(rows)} rows; at most {room}")
            return rows
        except Drama3PromptTooLongError:
            if not turns:
                raise


def _retry_parts(chunk):
    """Bisect at one sentence boundary. Preserve Fish's atomic cues, tags and decimals."""
    tag = SPEAKER_TAG_PATTERN.match(chunk)
    text = chunk[tag.end():].lstrip() if tag else chunk
    masked = PROTECTED_SPAN.sub(lambda m: " " * len(m[0]), text)
    cuts = []
    for i, mark in enumerate(masked[:-1]):
        if mark not in SENTENCE_ENDS or masked[i + 1] in SENTENCE_ENDS:
            continue
        if mark == "." and i and masked[i - 1].isdigit() and masked[i + 1].isdigit():
            continue
        end = i + 1
        while end < len(masked) and masked[end] in "\"'”’»」』":
            end += 1
        # Isolating a very short interjection or greeting can turn it into a filler sound.
        # Count spoken characters only, excluding control tags and punctuation.
        if sum(c.isalnum() for c in masked[:i]) >= 3 and sum(c.isalnum() for c in masked[end:]) >= 3:
            cuts.append(end)
    if not cuts:
        return (chunk,)
    cut = min(cuts, key=lambda i: abs(2 * i - len(text)))
    left, right = text[:cut].rstrip(), text[cut:].lstrip()
    if tag:
        left = f"{tag[0]} {left}"
        if not SPEAKER_TAG_PATTERN.match(right):
            right = f"{tag[0]} {right}"
    return left, right


def _pcm16(audio):
    return (audio * 32768).round().clamp(-32768, 32767).numpy().astype("<i2").tobytes()


def _piece(codec, codes, start):
    """Decode the audio from frame `start` on. Up to rounding, the result matches a decode of all frames."""
    quantizer, codes = codec.quantizer, codes.unsqueeze(0)
    # The attention may read every earlier frame. The convolutions reach back fewer than 12.
    hidden = quantizer.post_module(quantizer.semantic_quantizer.from_codes(codes[:, :1])[0]
                                   + quantizer.quantizer.from_codes(codes[:, 1:])[0])
    context = min(start, 12)
    audio = codec.decoder(quantizer.upsample(hidden[..., start - context:]))
    return audio[0, 0, context * codec.frame_length:].float().cpu()


def _levels(audio, sample_rate):
    """20 ms RMS levels."""
    width = sample_rate // 50
    return audio.unfold(0, width, width).square().mean(1).sqrt().numpy()


def _no_speech(audio, sample_rate):
    """Silence or faint steady noise. A whisper can be as faint, but its level varies."""
    levels = _levels(audio, sample_rate)
    low, high = np.percentile(levels, (25, 90))
    return bool(levels.max() < 1e-4 or levels.max() < .02 and high < 2 * low)


def _long_pause(audio, sample_rate):
    """Measure 20 ms RMS levels against the loudest second of this chunk."""
    if len(audio) < 4 * sample_rate:
        return False
    levels = _levels(audio, sample_rate)
    # Estimate the speech level from active seconds, even in a mostly silent take.
    seconds = np.lib.stride_tricks.sliding_window_view(levels, 50)[::25]
    speech = np.percentile(seconds, 90, axis=1).max()
    active = np.flatnonzero(levels >= max(1e-4, .1 * speech))
    return bool(np.diff(np.r_[-1, active, len(levels)]).max() > 200)


class _Stalled(Exception):
    pass


class _PauseCheck:
    """Decode a take while it is generated.

    `stream` receives each piece of the audio as PCM16 bytes. The caller sends the rest of an accepted take.
    The take ends early when `gone` says that nobody waits for it.
    """

    def __init__(self, codec, device, stream=None, gone=None):
        self.codec, self.device = codec, device
        self.stream, self.gone = stream, gone
        self.stride = round(codec.sample_rate / codec.frame_length)
        self.rows = []
        self.parts = []
        self.count = 0
        self.sent = 0

    def observe(self, frame):
        if self.gone and self.gone():
            raise _Stalled
        self.count += 1
        self.rows.append(frame[1:])
        # The first pieces are short, so that a stream starts early.
        if self.count not in (8, 16) and self.count % self.stride:
            return
        self.parts.append(_piece(self.codec, torch.stack(self.rows, dim=-1).to(self.device), self.sent))
        self.sent = self.count
        if self.stream:
            self.stream(_pcm16(self.parts[-1]))
        if self.count >= 5 * self.stride:
            recent = torch.cat(self.parts)[-6 * self.stride * self.codec.frame_length:]
            if _long_pause(recent, self.codec.sample_rate) or _no_speech(recent, self.codec.sample_rate):
                raise _Stalled


def _directed(chunk, direction):
    """Fish's style prefix. It acts on one line only, so every chunk needs its own."""
    if not direction:
        return chunk
    tag = SPEAKER_TAG_PATTERN.match(chunk)
    speaker, text = (f"{tag[0]} ", chunk[tag.end():].lstrip()) if tag else ("", chunk)
    return f"{speaker}[{direction}] {text}"


def _utterance(model, codec, chunks, first, limit, seed, request=1, voices=(), stream=None, gone=None,
               room=DRAMA3_MAX_PROMPT_ROWS, direction=""):
    """Yield the takes that speak the chunks, each to be run before the next one. Return the accepted audio.

    Return None once `gone` says that nobody waits for it.
    """
    history = Drama3History()
    outputs = []

    def noise(seed):
        return torch.Generator(model.device).manual_seed(seed)

    def attempt(text, random, prompt=None):
        text = _directed(text, direction)
        if prompt is None:
            prompt = _prompt(text, model.tokenizer, model.cfg, history, voices, room)
        watch = _PauseCheck(codec, model.device, stream, gone)
        take = _Take(prompt, limit, watch, random, request)
        yield take
        count = len(take.frames)
        if take.reason != "eos" or not count:
            return f"{take.reason} after {count} frames"
        codes = torch.stack(take.frames)[:, 1:].T.contiguous()
        if ((codes[0] < 0) | (codes[0] >= model.cfg.audio_decoder.vocab_size)).any() or (
                (codes[1:] < 0) | (codes[1:] >= RESIDUAL_CODEBOOK_SIZE)).any():
            raise ValueError("Drama 3 returned a code outside the codec vocabulary")
        # Check the final partial interval as well. Keep only accepted PCM and history.
        if watch.sent < count:
            watch.parts.append(_piece(codec, codes.to(model.device), watch.sent))
        part = torch.cat(watch.parts)
        if part.numel() != count * codec.frame_length or not part.isfinite().all():
            raise ValueError("invalid waveform")
        if _no_speech(part, codec.sample_rate) or _long_pause(part, codec.sample_rate):
            return f"silence after {count} frames"
        if stream and watch.sent < count:
            stream(_pcm16(part[watch.sent * codec.frame_length:]))
        outputs.append(part)
        history.push(text, codes)
        return None

    random = noise(seed)
    for i, chunk in enumerate(chunks):
        failed = yield from attempt(chunk, random, first if i == 0 else None)
        if gone and gone():
            return None
        if not failed:
            continue
        parts = _retry_parts(chunk)
        label = f"request {request}, chunk {i + 1}, seed {seed}"
        # Retry from the last completed turn. Keep retry draws out of subsequent turns.
        for j, part in enumerate(parts, 1):
            retry = (seed + 2 * i + j) % (1 << 64)
            detail = f"{label} ({failed}), retry part {j}/{len(parts)}, seed {retry}"
            print(f"Retrying {detail}", file=sys.stderr, flush=True)
            error = yield from attempt(part, noise(retry))
            if gone and gone():
                return None
            if error:
                raise RuntimeError(f"{detail} stopped with {error}, no complete utterance")
    return outputs


def _settings(pack):
    data = json.loads(_checked(pack, "fish/config.json"))
    # Only Basalt consumes the quantized experts. Fish's tower is BF16.
    quant = data.pop("quantization_config")
    if quant.get("quant_algo") != "W4A16_NVFP4":
        raise ValueError("expected Drama 3 NVFP4")
    cfg = FishOmniConfig.from_dict(data)
    tokenizer = Tokenizer.from_buffer(_checked(pack, "fish/tokenizer.json"))
    return cfg, tokenizer


def _job(text, cfg, tokenizer, voices=(), room=DRAMA3_MAX_PROMPT_ROWS, direction=""):
    validate_drama3_text(text, "text")
    # Give each new speaker a turn so an early EOS cannot skip another speaker's line.
    chunks = split_drama3_text(text, max_speakers=1)
    if not chunks:
        raise ValueError("no text after speaker tags")
    return chunks, _prompt(_directed(chunks[0], direction), tokenizer, cfg, Drama3History(), voices, room)


def _tower(pack, cfg, device):
    with torch.device("meta"):
        tower = CodebookDecoder(cfg, dtype=torch.bfloat16)
    tower.to_empty(device=device)
    load_audio_decoder_weights(tower, load(_checked(pack, "fish/tower.safetensors")).items())
    tower.quantize()
    return tower.eval()


def _room(jobs, cfg, tokenizer, limit, voices):
    """The rows of the longest prompt that the jobs can lead to."""
    rows = 0
    for chunks, first in jobs:
        rows = max(rows, len(first))
        # A split retry can turn a single chunk into two history-bearing prompts.
        if len(chunks) > 1 or len(_retry_parts(chunks[0])) > 1:
            longest = max(chunks, key=lambda chunk: len(tokenizer.encode(chunk).ids))
            history = Drama3History()
            for _ in range(1 + DRAMA3_HISTORY_RECENT_TURNS if len(chunks) > 1 else 1):
                history.push(longest, torch.zeros(cfg.audio_decoder.num_codebooks, limit, dtype=torch.long))
            rows = max(rows, len(_prompt(longest, tokenizer, cfg, history, voices)))
    return rows


def _render_batch(pack, texts, limit, seed, device, voices=(), stream=None, cpu_experts=True, lines=1):
    cfg, tokenizer = _settings(pack)
    codec, voices = _codec(pack, device, limit, voices)
    jobs = [_job(text, cfg, tokenizer, voices) for text in texts]
    room = _room(jobs, cfg, tokenizer, limit, voices)
    model = Model(pack, cfg, tokenizer, room + limit, lines, device, bool(voices), cpu_experts)
    try:
        return _speak(model, [_utterance(model, codec, chunks, first, limit, seed, i, voices, stream)
                              for i, (chunks, first) in enumerate(jobs, 1)]), codec.sample_rate, codec.frame_length
    finally:
        model.close()


def _sample(path, sample_rate):
    """Read a voice sample as mono at the codec's rate."""
    audio, rate = soundfile.read(path, dtype="float32", always_2d=True)
    audio = torchaudio.functional.resample(torch.from_numpy(audio.mean(1)), rate, sample_rate)
    if not audio.numel() or audio.abs().max() < 1e-2:
        raise ValueError(f"no speech in {path}")
    return audio


def _codec(pack, device, limit, voices=()):
    """Return the waveform decoder and each (audio path, transcript) voice as (transcript, codes)."""
    from fish_speech.models.dac import modded_dac
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    # Only the pinned, installed Fish package supplies executable configuration.
    config = Path(modded_dac.__file__).resolve().parents[2] / "configs" / "modded_dac_vq.yaml"
    payload = pack.read("fish/codec.pth")
    if hashlib.sha256(payload).hexdigest() != CODEC_SHA256:
        raise ValueError("unexpected Drama 3 codec.pth checksum")
    weights = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    del payload
    with torch.device("meta"):
        codec = instantiate(OmegaConf.load(config)).eval()
    result = codec.load_state_dict(weights, strict=False, assign=True)
    if result.missing_keys or any(not k.endswith((".freqs_cis", ".causal_mask")) for k in result.unexpected_keys):
        raise ValueError(f"codec weights do not match the installed Fish Speech version: {result}")
    samples = [_sample(path, codec.sample_rate) for path, _ in voices]
    limit = max([limit, *(-(-len(x) // codec.frame_length) for x in samples)])
    for module in codec.modules():
        if isinstance(module, modded_dac.WindowLimitedTransformer):
            # These layers supply their own window masks. Only the rotary tables are needed.
            module.causal_mask = None
            if module.freqs_cis is not None:
                module.freqs_cis = modded_dac.precompute_freqs_cis(
                    limit * 4, module.config.head_dim, module.config.rope_base)
    codes = []
    if samples:
        codec.to(device)
        codes = [codec.encode(x[None].to(device))[0][0].cpu() for x in samples]
    # _piece uses only the quantizer's decode side and the waveform decoder.
    del codec.encoder, codec.quantizer.pre_module, codec.quantizer.downsample
    return codec.to(device), [(text, c) for (_, text), c in zip(voices, codes)]


def _write_batch(jobs, outputs, sample_rate, frame_length):
    # Only roll back files that this call created exclusively.
    with ExitStack() as rollback:
        for parts, out in zip(jobs, outputs, strict=True):
            pcm = _pcm16(torch.cat(parts))
            with out.open("xb") as f:
                rollback.callback(out.unlink, missing_ok=True)
                with wave.open(f, "wb") as wav:
                    wav.setparams((1, 2, sample_rate, len(pcm) // 2, "NONE", "not compressed"))
                    wav.writeframes(pcm)
        rollback.pop_all()
    for parts, out in zip(jobs, outputs):
        samples = sum(p.numel() for p in parts)
        print(f"Wrote {out} ({samples // frame_length} frames, {samples / sample_rate:.2f} s, "
              f"{sample_rate} Hz mono PCM16)")


@contextmanager
def _player():
    """Play the codec's PCM16 on the default output. Leaving waits until everything has been heard."""
    with subprocess.Popen(["ffplay", "-v", "error", "-nodisp", "-autoexit", "-infbuf", "-probesize", "32", "-f", "s16le",
                           "-ar", "44100", "-ch_layout", "mono", "-i", "-"], stdin=subprocess.PIPE) as process:
        def play(pcm):
            process.stdin.write(pcm)
            process.stdin.flush()

        yield play


class SpeechSession:
    """An in-process speaker. The context owns the model and codec until exit, for the thread that opened it.

    `lines` texts can be spoken at the same time, with prompts of up to `room` rows. `watch` is a web console.
    """

    def __init__(self, path, *, max_frames=DRAMA3_CHUNK_MAX_NEW_TOKENS, voices=(), cpu_experts=True, lines=1,
                 room=DRAMA3_MAX_PROMPT_ROWS, watch=None):
        if not 1 <= max_frames <= 2048:
            raise ValueError("expected 1 to 2048 frames per attempt")
        self.pack = ModelFile(str(Path(path).resolve()))
        self.limit = max_frames
        self.samples = tuple(voices)   # (audio path, transcript) pairs
        self.cpu_experts = cpu_experts
        self.lines, self.room, self.watch = lines, room, watch
        self.model = self.codec = None

    @torch.inference_mode()
    def __enter__(self):
        if self.model is not None:
            raise RuntimeError("speech session is already open")
        self.device = torch.device("cuda", torch.cuda.current_device())
        cfg, tokenizer = _settings(self.pack)
        # Reserve the resident waveform decoder before Basalt budgets the expert layers.
        codec, self.voices = _codec(self.pack, self.device, self.limit, self.samples)
        _prompt("a", tokenizer, cfg, Drama3History(), self.voices)   # reject unusable voices before the backbone loads
        self.model = Model(self.pack, cfg, tokenizer, self.room + self.limit, self.lines, self.device,
                           bool(self.voices), self.cpu_experts, self.watch)
        self.codec = codec
        return self

    def utterance(self, text, *, seed=42, voices=(), request=1, stream=None, gone=None, direction=""):
        """What `serve` speaks for a text. Each voice is a (transcript, codes) pair. ValueError if it can't be spoken.

        `direction` says how to speak all of it, in a few words without brackets.
        """
        chunks, first = _job(text, self.model.cfg, self.model.tokenizer, voices, self.room, direction)
        return _utterance(self.model, self.codec, chunks, first, self.limit, seed, request, voices, stream, gone, self.room,
                          direction)

    @torch.inference_mode()
    def serve(self, following):
        """Speak the utterances that `following(wait)` returns, up to `lines` together, until it waits and returns None."""
        self.model.keep = True    # each line keeps the voices of its last text
        _run(self.model, following)

    @torch.inference_mode()
    def speak(self, text, out, *, seed=42, stream=None):
        """Write one WAV. `stream` is called with each piece of its audio, as PCM16 bytes, while the rest is generated."""
        if self.model is None:
            raise RuntimeError("open a speech session first")
        out = Path(out)
        if out.exists():
            raise FileExistsError(out)
        utterance = self.utterance(text, seed=seed, voices=self.voices, stream=stream)
        _write_batch(_speak(self.model, [utterance]), [out], self.codec.sample_rate, self.codec.frame_length)

    def __exit__(self, *exc):
        self.model.close()
        self.model = self.codec = None
        torch.cuda.empty_cache()


@torch.inference_mode()
def synthesize(path, texts, outputs, limit, seed, voices=(), stream=None, cpu_experts=True, lines=1):
    if len(outputs) != len(texts) or len({p.resolve() for p in outputs}) != len(texts):
        raise ValueError("provide a different --out for every --text")
    for out in outputs:
        if out.exists():
            raise FileExistsError(out)
    pack = ModelFile(str(path.resolve()))
    device = torch.device("cuda", torch.cuda.current_device())
    jobs, sample_rate, frame_length = _render_batch(pack, texts, limit, seed, device, voices, stream, cpu_experts,
                                                    lines)
    torch.cuda.empty_cache()
    _write_batch(jobs, outputs, sample_rate, frame_length)


def main():
    ap = argparse.ArgumentParser(description="Offline speech synthesis with Basalt and Fish Audio Drama 3")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--text", required=True, action="append", help="repeat with --out to reuse the model")
    ap.add_argument("--out", type=Path, required=True, action="append", help="new WAV file for each text in order")
    ap.add_argument("--voice", type=Path, default=[], action="append", help="audio sample of a voice to speak with")
    ap.add_argument("--voice-text", default=[], action="append", help="the words spoken in each --voice, in order")
    ap.add_argument("--max-frames", type=int, default=DRAMA3_CHUNK_MAX_NEW_TOKENS,
                    help="generation limit per attempt, 1 to 2048 (default: %(default)s)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stream", action="store_true", help="also play the speech while it is generated (needs ffplay)")
    ap.add_argument("--cpu-experts", action=argparse.BooleanOptionalAction, default=True,
                    help="let the processor compute most of the experts that are not in VRAM")
    ap.add_argument("--batch", type=int, choices=(1, 2, 4, 8), default=1,
                    help="texts to speak at the same time (default: %(default)s)")
    a = ap.parse_args()
    if not all(t.strip() for t in a.text) or not 1 <= a.max_frames <= 2048:
        ap.error("provide text and a frame limit between 1 and 2048")
    if len(a.voice) != len(a.voice_text):
        ap.error("provide a --voice-text for every --voice")
    if a.stream and a.batch > 1:
        ap.error("--stream plays one text at a time, without --batch")
    if a.stream and not shutil.which("ffplay"):
        ap.error("--stream needs ffplay, which comes with FFmpeg, on the PATH")
    with _player() if a.stream else nullcontext() as stream:
        synthesize(a.model, a.text, a.out, a.max_frames, a.seed, list(zip(a.voice, a.voice_text)), stream,
                   a.cpu_experts, a.batch)


if __name__ == "__main__":
    main()
