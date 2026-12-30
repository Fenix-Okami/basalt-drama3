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
    DRAMA3_CHUNK_MAX_NEW_TOKENS, PROTECTED_SPAN, SENTENCE_ENDS, Drama3History, split_drama3_text,
)
from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
from fish_speech.models.text2semantic.fish_omni.generate import (
    DRAMA3_MAX_PROMPT_ROWS, Drama3PromptTooLongError, build_drama3_prompt, ensure_drama3_caches,
    SPEAKER_TAG_PATTERN, generate_drama3, validate_drama3_text,
)
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from fish_speech.models.text2semantic.fish_omni.tower import (
    RAS_WINDOW_FRAMES, REFERENCE_EPSILON_CUTOFF, RESIDUAL_CODEBOOK_SIZE, FishOmniAudioDecoder,
    load_audio_decoder_weights,
)
from safetensors.torch import load
from tokenizers import Tokenizer

from tools.model_file import ModelFile

LIBRARY = Path(__file__).resolve().parents[3] / "bin" / (
    "basalt-drama3.dll" if sys.platform == "win32" else "libbasalt-drama3.so")
CODEC_SHA256 = "74fc41c5a7151c6f350af8bd7e5d6e3accfcc7f3dfbfac23afd35af07052bb2f"


def _library():
    lib = ct.CDLL(str(LIBRARY))
    ptr = ct.c_void_p
    lib.drama3_open.argtypes = (ct.c_char_p, ct.c_int, ct.c_int, ct.c_int)
    lib.drama3_open.restype = ptr
    lib.drama3_close.argtypes = (ptr,)
    lib.drama3_close.restype = None
    lib.drama3_error.argtypes = ()
    lib.drama3_error.restype = ct.c_char_p
    lib.drama3_prefill_embeddings_cuda.argtypes = (ptr, ptr, ct.c_int, ptr, ptr, ptr)
    lib.drama3_step_cuda.argtypes = (ptr, ptr, ct.c_int, ptr, ptr, ptr)
    lib.drama3_keep.argtypes = lib.drama3_rewind.argtypes = (ptr,)
    lib.drama3_tower_open.argtypes = (ptr, ct.c_int)
    lib.drama3_tower_open.restype = ptr
    lib.drama3_tower_close.argtypes = (ptr,)
    lib.drama3_tower_close.restype = None
    lib.drama3_tower_step.argtypes = (ptr, ptr, ptr)
    return lib


def _checked(pack, name):
    data = pack.read(name)
    if hashlib.sha256(data).digest() != pack.sections[name][2]:
        raise ValueError(f"{name} checksum mismatch")
    return data


class Backbone(torch.nn.Module):
    """Fish's one-sequence backbone interface. Keep the embedding on the host and the decoder on CUDA."""

    def __init__(self, pack, cfg, device, cpu_experts=True):
        super().__init__()
        self.lib = _library()
        self.cpu_experts = cpu_experts
        self.pack, self.cfg, self.device = pack, cfg, device
        self.handle = None
        self.pos = 0
        self.keep = False    # keep the first prompt chunk's state for prompts that start with the same rows
        self.kept = None
        self.decode_start = None
        self.dtype = torch.bfloat16
        path, start, size = pack.at("gguf")
        info = json.loads(_checked(pack, "meta"))["tensors"]["token_embd.weight"]
        if (info["type"] != "BF16" or info["shape"] != [2048, 252288] or
                not 0 <= info["offset"] <= size - 252288 * 2048 * 2):
            raise ValueError("invalid token embedding")
        data = np.memmap(path, mode="c", dtype="<u2", offset=start + info["offset"], shape=(252288, 2048))
        self.table = torch.nn.Embedding.from_pretrained(torch.from_numpy(data).view(self.dtype))
        self.scores = torch.empty(1, 4097, device=device)

    def embed(self, ids):
        return self.table(ids.cpu()).to(self.device)

    def setup_caches(self, *, max_batch_size, max_seq_len):
        if max_batch_size != 1 or self.handle:
            raise ValueError("expected one new speech sequence")
        self.handle = self.lib.drama3_open(self.pack.path.encode("utf-8"), max_seq_len, self.device.index,
                                             self.cpu_experts)
        if not self.handle:
            raise RuntimeError(self.lib.drama3_error().decode())

    def close(self):
        if self.handle:
            self.lib.drama3_close(self.handle)
            self.handle = None

    def forward(self, *, inputs_embeds, input_pos):
        n = len(input_pos)
        if (not self.handle or inputs_embeds.shape != (1, n, 2048) or inputs_embeds.device != self.device
                or int(input_pos[0]) != self.pos):
            raise ValueError("expected the sequence's next embeddings")
        rows = inputs_embeds.contiguous().float()
        if not self.pos and self.kept and torch.equal(self.kept[0], rows):
            self._check(self.lib.drama3_rewind(self.handle))
            self.pos = n
            return self.kept[1]
        hidden = torch.empty_like(rows)
        args = (hidden.data_ptr(), self.scores.data_ptr(), torch.cuda.current_stream(self.device).cuda_stream)
        if self.pos:
            self._check(self.lib.drama3_step_cuda(self.handle, rows.data_ptr(), n, *args))
        else:
            self.kept = None
            self._check(self.lib.drama3_prefill_embeddings_cuda(self.handle, rows.data_ptr(), n, *args))
        hidden = hidden.to(self.dtype)
        if self.keep and not self.pos:
            self._check(self.lib.drama3_keep(self.handle))
            self.kept = rows, hidden
        self.pos += n
        return hidden

    def _check(self, status):
        if status:
            raise RuntimeError(self.lib.drama3_error().decode())

    def compute_logits(self, hidden):
        if self.decode_start is None:
            torch.cuda.current_stream(self.device).synchronize()
            self.decode_start = time.perf_counter()
        return self.scores   # the C API already scored this row, EOS first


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
    """Fish's audio tower with INT8 weights. Fish's code reads the prompt, Basalt draws the frames."""

    pause_check = None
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

    def setup_caches(self, max_seq_len):
        super().setup_caches(max_seq_len)
        self.close()
        self.hidden = torch.empty(1, 2048, device=self.device)
        self.scores = torch.empty(1, 4097, device=self.device)
        self.noise = torch.empty(4097 + 9 * RESIDUAL_CODEBOOK_SIZE, device=self.device)
        self.state = torch.empty(1 + 11 + RAS_WINDOW_FRAMES, dtype=torch.int32, device=self.device)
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
                      capacity=max_seq_len, hidden=self.hidden.data_ptr(), scores=self.scores.data_ptr(),
                      noise=self.noise.data_ptr(), state=self.state.data_ptr())
        heads = [_Weights()] * len(self.shared_layers) + [weights(head) for head in self.codebook_heads]
        for i, (layer, head) in enumerate(zip((*self.shared_layers, *self.residual_layers), heads, strict=True)):
            block = layer.transformer_layer
            attention, ffn = block.attention, block.feed_forward
            embedding = layer.semantic_embedding if layer.shared else layer.codebook_embedding
            spec.layers[i] = _Layer(
                weights(layer.eh_proj), weights(attention.wqkv), weights(attention.wo), weights(ffn.w1),
                weights(ffn.w3), weights(ffn.w2), head, embedding.weight.data_ptr(), norm(layer.enorm),
                norm(layer.hnorm), norm(block.attention_norm), norm(attention.q_norm), norm(attention.k_norm),
                norm(block.ffn_norm), norm(layer.final_layernorm), attention.k_cache.data_ptr(),
                attention.v_cache.data_ptr())
        # The recorded graph reads these addresses. Write the arrays above in place.
        self.lib = _library()
        self.handle = self.lib.drama3_tower_open(ct.byref(spec), self.device.index)
        if not self.handle:
            raise RuntimeError(self.lib.drama3_error().decode())

    def close(self):
        if self.handle:
            self.lib.drama3_tower_close(self.handle)
            self.handle = None

    def decode_step(self, scores, hidden, positions, frames, history, *, temperature, top_k, top_p, epsilon_cutoff=0.0):
        """Return the next frame on the host."""
        if (temperature, top_k, top_p, epsilon_cutoff) != (1.0, 0, 1.0, REFERENCE_EPSILON_CUTOFF):
            raise ValueError("expected Fish's reference sampling settings")
        if self.pause_check is not None:
            self.pause_check.observe(frames)
        window = history[-RAS_WINDOW_FRAMES:]
        self.hidden.copy_(hidden)
        self.scores.copy_(scores)
        self.noise.exponential_()
        self.state.fill_(-1)
        torch.cat((positions, frames[0], window), out=self.state[:12 + len(window)])
        frame = torch.empty((1, 11), dtype=torch.int32)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if self.lib.drama3_tower_step(self.handle, frame.data_ptr(), stream):
            raise RuntimeError(self.lib.drama3_error().decode())
        return frame.long()


def _prompt(chunk, tokenizer, cfg, history, voices=()):
    texts, codes = zip(*voices) if voices else ((), ())
    for turns in history.candidates():
        try:
            return build_drama3_prompt(chunk, tokenizer, cfg, texts, codes, turns)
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
    """Decode a take while it is generated, outside the captured decoder. The first input is a prompt row.

    `stream` receives each piece of the audio as PCM16 bytes. The caller sends the rest of an accepted take.
    """

    def __init__(self, codec, stream=None):
        self.codec = codec
        self.stream = stream
        self.stride = round(codec.sample_rate / codec.frame_length)
        self.rows = []
        self.parts = []
        self.count = -1
        self.sent = 0

    def observe(self, previous):
        self.count += 1
        if self.count == 0:
            return
        self.rows.append(previous[0, 1:])
        # The first pieces are short, so that a stream starts early.
        if self.count not in (8, 16) and self.count % self.stride:
            return
        self.parts.append(_piece(self.codec, torch.stack(self.rows, dim=-1), self.sent))
        self.sent = self.count
        if self.stream:
            self.stream(_pcm16(self.parts[-1]))
        if self.count >= 5 * self.stride:
            recent = torch.cat(self.parts)[-6 * self.stride * self.codec.frame_length:]
            if _long_pause(recent, self.codec.sample_rate) or _no_speech(recent, self.codec.sample_rate):
                raise _Stalled


def _attempt(model, prompt, limit, watch):
    backbone = model.backbone
    # With voices, read everything before the first user turn as one chunk. Only that chunk is kept.
    size = int((prompt[:, 0] == prompt[0, 0]).nonzero()[1]) if backbone.keep else len(prompt)
    backbone.pos = 0
    backbone.decode_start = None
    started = time.perf_counter()
    model.audio_decoder.pause_check = watch
    try:
        frames, reason = generate_drama3(model, prompt, max_new_tokens=limit, prefill_chunk_size=size,
                                         temperature=1.0, top_p=1.0, top_k=0)
    except _Stalled:
        return None, f"silence after {watch.count} frames"
    finally:
        model.audio_decoder.pause_check = None
    elapsed = time.perf_counter() - backbone.decode_start
    print(f"Prompt {len(prompt)} rows in {backbone.decode_start - started:.3f} s", flush=True)
    print(f"Decoded {len(frames)} frames in {elapsed:.3f} s ({len(frames) / elapsed:.2f} frames/s)", flush=True)
    if reason == "length" or (reason == "eos" and not len(frames)):
        return None, f"{reason} after {len(frames)} frames"
    if reason != "eos":
        raise RuntimeError(f"unexpected Drama 3 stop reason {reason!r}")
    codes = frames[:, 1:].T.contiguous()
    if ((codes[0] < 0) | (codes[0] >= model.config.audio_decoder.vocab_size)).any() or (
            (codes[1:] < 0) | (codes[1:] >= RESIDUAL_CODEBOOK_SIZE)).any():
        raise ValueError("Drama 3 returned a code outside the codec vocabulary")
    return codes, reason


def _utterance(model, codec, chunks, first, limit, seed, request=1, voices=(), stream=None):
    history = Drama3History()
    torch.manual_seed(seed)
    outputs = []

    def generate(text, prompt=None):
        if prompt is None:
            prompt = _prompt(text, model.tokenizer, model.config, history, voices)
        watch = _PauseCheck(codec, stream)
        codes, reason = _attempt(model, prompt, limit, watch)
        if codes is None:
            return reason
        # Check the final partial interval as well. Keep only accepted PCM and history.
        if watch.sent < codes.size(-1):
            watch.parts.append(_piece(codec, codes.to(model.backbone.device), watch.sent))
        part = torch.cat(watch.parts)
        if part.numel() != codes.size(-1) * codec.frame_length or not part.isfinite().all():
            raise ValueError("invalid waveform")
        if _no_speech(part, codec.sample_rate) or _long_pause(part, codec.sample_rate):
            return f"silence after {codes.size(-1)} frames"
        if stream and watch.sent < codes.size(-1):
            stream(_pcm16(part[watch.sent * codec.frame_length:]))
        outputs.append(part)
        history.push(text, codes)
        return None

    for i, chunk in enumerate(chunks):
        failed = generate(chunk, first if i == 0 else None)
        if not failed:
            continue
        parts = _retry_parts(chunk)
        label = f"request {request}, chunk {i + 1}, seed {seed}"
        # Retry from the last completed turn. Keep retry draws out of subsequent turns.
        device = model.backbone.device
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            for j, part in enumerate(parts, 1):
                retry = (seed + 2 * i + j) % (1 << 64)
                detail = f"{label} ({failed}), retry part {j}/{len(parts)}, seed {retry}"
                print(f"Retrying {detail}", file=sys.stderr, flush=True)
                torch.manual_seed(retry)
                if error := generate(part):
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


def _job(text, cfg, tokenizer, voices=()):
    validate_drama3_text(text, "text")
    # Give each new speaker a turn so an early EOS cannot skip another speaker's line.
    chunks = split_drama3_text(text, max_speakers=1)
    if not chunks:
        raise ValueError("no text after speaker tags")
    return chunks, _prompt(chunks[0], tokenizer, cfg, Drama3History(), voices)


def _tower(pack, cfg, device):
    with torch.device("meta"):
        tower = CodebookDecoder(cfg, dtype=torch.bfloat16)
    tower.reference_sampling = "argmax"   # the sampler that Basalt's tower implements
    tower.to_empty(device=device)
    load_audio_decoder_weights(tower, load(_checked(pack, "fish/tower.safetensors")).items())
    tower.quantize()
    return tower.eval()


def _open_model(pack, cfg, tokenizer, capacity, device, keep=False, cpu_experts=True):
    backbone = Backbone(pack, cfg, device, cpu_experts)
    backbone.keep = keep
    model = FishOmniModel(cfg, backbone, _tower(pack, cfg, device), tokenizer).eval()
    torch.cuda.empty_cache()
    try:
        ensure_drama3_caches(model, capacity)
    except BaseException:
        _close(model)
        raise
    return model


def _close(model):
    model.audio_decoder.close()
    model.backbone.close()


def _render_batch(pack, texts, limit, seed, device, voices=(), stream=None, cpu_experts=True):
    cfg, tokenizer = _settings(pack)
    codec, voices = _codec(pack, device, limit, voices)
    jobs = [_job(text, cfg, tokenizer, voices) for text in texts]
    # A split retry can turn a single chunk into two history-bearing prompts.
    room = max(DRAMA3_MAX_PROMPT_ROWS if len(chunks) > 1 or len(_retry_parts(chunks[0])) > 1 else len(first)
               for chunks, first in jobs)
    model = _open_model(pack, cfg, tokenizer, room + limit, device, bool(voices), cpu_experts)
    try:
        return [_utterance(model, codec, chunks, first, limit, seed, i, voices, stream)
                for i, (chunks, first) in enumerate(jobs, 1)], codec.sample_rate, codec.frame_length
    finally:
        _close(model)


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
    """A single in-process speaker. The context owns the model and codec until exit."""

    def __init__(self, path, *, max_frames=DRAMA3_CHUNK_MAX_NEW_TOKENS, voices=(), cpu_experts=True):
        if not 1 <= max_frames <= 2048:
            raise ValueError("expected 1 to 2048 frames per attempt")
        self.pack = ModelFile(str(Path(path).resolve()))
        self.limit = max_frames
        self.samples = tuple(voices)   # (audio path, transcript) pairs
        self.cpu_experts = cpu_experts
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
        self.model = _open_model(self.pack, cfg, tokenizer, DRAMA3_MAX_PROMPT_ROWS + self.limit, self.device,
                                 bool(self.voices), self.cpu_experts)
        self.codec = codec
        return self

    @torch.inference_mode()
    def speak(self, text, out, *, seed=42, stream=None):
        """Write one WAV. `stream` is called with each piece of its audio, as PCM16 bytes, while the rest is generated."""
        if self.model is None:
            raise RuntimeError("open a speech session first")
        out = Path(out)
        if out.exists():
            raise FileExistsError(out)
        chunks, first = _job(text, self.model.config, self.model.tokenizer, self.voices)
        parts = _utterance(self.model, self.codec, chunks, first, self.limit, seed, voices=self.voices,
                           stream=stream)
        _write_batch([parts], [out], self.codec.sample_rate, self.codec.frame_length)

    def __exit__(self, *exc):
        _close(self.model)
        self.model = self.codec = None
        torch.cuda.empty_cache()


@torch.inference_mode()
def synthesize(path, texts, outputs, limit, seed, voices=(), stream=None, cpu_experts=True):
    if len(outputs) != len(texts) or len({p.resolve() for p in outputs}) != len(texts):
        raise ValueError("provide a different --out for every --text")
    for out in outputs:
        if out.exists():
            raise FileExistsError(out)
    pack = ModelFile(str(path.resolve()))
    device = torch.device("cuda", torch.cuda.current_device())
    jobs, sample_rate, frame_length = _render_batch(pack, texts, limit, seed, device, voices, stream, cpu_experts)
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
    a = ap.parse_args()
    if not all(t.strip() for t in a.text) or not 1 <= a.max_frames <= 2048:
        ap.error("provide text and a frame limit between 1 and 2048")
    if len(a.voice) != len(a.voice_text):
        ap.error("provide a --voice-text for every --voice")
    if a.stream and not shutil.which("ffplay"):
        ap.error("--stream needs ffplay, which comes with FFmpeg, on the PATH")
    with _player() if a.stream else nullcontext() as stream:
        synthesize(a.model, a.text, a.out, a.max_frames, a.seed, list(zip(a.voice, a.voice_text)), stream,
                   a.cpu_experts)


if __name__ == "__main__":
    main()
