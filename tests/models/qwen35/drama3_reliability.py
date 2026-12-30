"""Drama 3's offline speech contract. Run with the Fish environment and unittest discovery."""
import os
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import soundfile
import torch

from fish_speech.models.text2semantic.fish_omni.layers import ZeroCenteredRMSNorm
from fish_speech.models.text2semantic.fish_omni.tower import reference_candidates
from src.models.qwen35 import drama3 as d


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.model = NS(tokenizer=None, backbone=NS(device=torch.device("cpu"), keep=False), audio_decoder=NS(),
                        config=NS(audio_decoder=NS(vocab_size=4096)))
        self.codec = NS(sample_rate=44100, frame_length=2048)
        self.enterContext(patch.object(
            d, "_piece", lambda codec, codes, start: codes[0, start:].float().repeat_interleave(2048)))
        self.enterContext(patch.object(d, "_codec", return_value=(self.codec, [])))
        self.calls, self.history, self.script = [], [], []

        def prompt(text, tokenizer, cfg, history, voices=()):
            self.history.append((text, [s for s, _ in next(history.candidates())]))
            return text

        def generate(model, text, **kw):
            self.assertEqual((kw["temperature"], kw["top_p"], kw["top_k"]), (1.0, 1.0, 0))
            self.assertEqual(model.backbone.pos, 0)
            model.backbone.pos = 99
            model.backbone.decode_start = time.perf_counter()
            self.calls.append((text, torch.initial_seed(), kw["max_new_tokens"]))
            count, reason, code = self.script.pop(0)
            return torch.full((count, 11), code, dtype=torch.long), reason

        self.enterContext(patch.object(d, "_prompt", prompt))
        self.enterContext(patch.object(d, "generate_drama3", generate))

    def run_chunks(self, *chunks):
        return d._utterance(self.model, self.codec, chunks, chunks[0], 5, 42, request=3)

    def test_sentences(self):
        for text, expected in [
            ("It costs 3.14 dollars.", ("It costs 3.14 dollars.",)),
            ("<|speaker:3|> Wait! Come back.", ("<|speaker:3|> Wait!", "<|speaker:3|> Come back.")),
            ("<|speaker:3|> Hey.\n<|speaker:3|> Bye.", ("<|speaker:3|> Hey.", "<|speaker:3|> Bye.")),
            ("你好。今天天气很好，我们一起去公园吧。", None),
            ("<|speaker:0|> Hi! Welcome back.", None),
            ("你好吗？请进来。", ("你好吗？", "请进来。")),
            ("¿Qué tal? Bien.", ("¿Qué tal?", "Bien.")),
            ("He said “Wait!” Then he ran.", ("He said “Wait!”", "Then he ran.")),
            ("Try [slow. pause] <whisper>one. two.</whisper> now.", None),
            ("One. Two. Three. Four.", ("One. Two.", "Three. Four.")),
        ]:
            with self.subTest(text=text):
                self.assertEqual(d._retry_parts(text), expected or (text,))

    def test_normal_phrasing(self):
        self.script = [(3, "eos", 13)]
        out = self.run_chunks("Hi. Welcome.")
        self.assertEqual(self.calls, [("Hi. Welcome.", 42, 5)])
        self.assertEqual(out[0].shape, (3 * 2048,))

    def test_only_failed_chunk_retried(self):
        self.script = [(3, "eos", 1), (5, "length", 50), (2, "eos", 2), (3, "eos", 3), (2, "eos", 4)]
        out = self.run_chunks("Start", "Wait. Leave.", "Next")
        self.assertEqual([int(t[0]) for t in out], [1, 2, 3, 4])
        self.assertEqual(self.history, [("Wait. Leave.", ["Start"]), ("Wait.", ["Start"]),
                                        ("Leave.", ["Start", "Wait."]), ("Next", ["Start", "Leave."])])
        self.assertEqual([c[1] for c in self.calls], [42, 42, 45, 46, 42])

    def test_empty_eos_retries_once(self):
        self.script = [(0, "eos", 0), (2, "eos", 4)]
        self.run_chunks("Hello")
        self.assertEqual(self.calls, [("Hello", 42, 5), ("Hello", 43, 5)])

    def test_failed_recovery(self):
        self.script = [(5, "length", 1), (1, "eos", 2), (5, "length", 3)]
        with self.assertRaisesRegex(RuntimeError, r"request 3, chunk 1, seed 42.*part 2/2, seed 44.*length after 5"):
            self.run_chunks("First. Last.")
        self.assertEqual(len(self.calls), 3)

    def test_invalid_codes_are_fatal(self):
        self.script = [(3, "eos", 1024)]
        with self.assertRaisesRegex(ValueError, "codec vocabulary"):
            self.run_chunks("Hello")
        self.assertEqual(len(self.calls), 1)

    def test_pause_threshold(self):
        speech = torch.full((44100,), .3)
        hiss = torch.full((4 * 44100,), .01)
        self.assertTrue(d._long_pause(torch.cat((speech, hiss, speech)), 44100))
        self.assertFalse(d._long_pause(torch.cat((speech, hiss[:-882], speech)), 44100))
        self.assertFalse(d._long_pause(torch.cat((speech, hiss * 5, speech)), 44100))

    def test_no_speech(self):
        noise = torch.randn(3 * 44100, generator=torch.Generator().manual_seed(0))
        syllables = torch.sin(torch.linspace(0, 60, len(noise))).abs()
        self.assertTrue(d._no_speech(noise * 0, 44100))
        self.assertTrue(d._no_speech(noise * .003, 44100))
        self.assertFalse(d._no_speech(noise * .003 * syllables, 44100))
        self.assertFalse(d._no_speech(noise * .1, 44100))

    def test_live_pause_check_skips_prompt(self):
        check = d._PauseCheck(self.codec)
        row = torch.ones(1, 11, dtype=torch.long)
        check.observe(row)
        self.assertFalse(check.rows)
        for i in range(109):
            check.observe(row if i < 16 else row * 0)
        with self.assertRaises(d._Stalled):
            check.observe(row * 0)
        self.assertEqual(check.count, 110)
        self.assertEqual([len(x) // 2048 for x in check.parts], [8, 8, 6, 22, 22, 22, 22])

    def test_stream(self):
        # A failed take has already been heard. The WAV and the rest of the stream hold accepted audio only.
        def generate(model, text, **kw):
            model.backbone.decode_start = time.perf_counter()
            count, reason, code = self.script.pop(0)
            frames = torch.full((count, 11), code)
            for row in (frames[:1], *frames.split(1)):
                model.audio_decoder.pause_check.observe(row)
            return frames, reason

        self.script = [(20, "length", 1), (16, "eos", 2), (19, "eos", 3)]
        pieces = []
        with patch.object(d, "generate_drama3", generate), \
                patch.object(d, "_pcm16", lambda x: (int(x[0]), len(x) // 2048)):
            out = d._utterance(self.model, self.codec, ("Wait. Leave.",), "Wait. Leave.", 20, 42, stream=pieces.append)
        self.assertEqual(pieces, [(1, 8), (1, 8), (2, 8), (2, 8), (3, 8), (3, 8), (3, 3)])
        self.assertEqual([len(x) // 2048 for x in out], [16, 19])

    def test_silent_waveform_not_in_history(self):
        self.script = [(1, "eos", 0), (2, "eos", 3)]
        out = self.run_chunks("Hello")
        self.assertEqual(self.history, [("Hello", [])])
        self.assertEqual(int(out[0][0]), 3)
        self.assertIsNone(self.model.audio_decoder.pause_check)

    def test_batch_failure_writes_nothing(self):
        self.script = [(3, "eos", 1), (5, "length", 2), (0, "eos", 0)]
        self.model.backbone.close = self.model.audio_decoder.close = lambda: None
        with TemporaryDirectory() as folder, patch.object(d, "ModelFile"), patch.object(d, "_settings", return_value=(None, None)), \
                patch.object(d, "_open_model", return_value=self.model) as opened, patch.object(torch.cuda, "current_device", return_value=0):
            paths = [Path(folder) / s for s in ("a.wav", "b.wav")]
            with self.assertRaisesRegex(RuntimeError, "request 2, chunk 1.*eos after 0"):
                d.synthesize(Path("unused"), ["Complete", "One. Two."], paths, 5, 42)
            self.assertEqual(opened.call_args.args[3], d.DRAMA3_MAX_PROMPT_ROWS + 5)
            self.assertFalse(any(p.exists() for p in paths))

    def test_write_error_preserves_existing_files(self):
        with TemporaryDirectory() as folder:
            first, last = Path(folder) / "a.wav", Path(folder) / "b.wav"
            last.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                d._write_batch([[torch.zeros(2048)]] * 2, [first, last], 44100, 2048)
            self.assertFalse(first.exists())
            self.assertEqual(last.read_bytes(), b"existing")

    def test_default_and_explicit_limits(self):
        with patch.object(d, "ModelFile"):
            self.assertEqual(d.SpeechSession("unused").limit, 600)
            for n in (1, 2048):
                self.assertEqual(d.SpeechSession("unused", max_frames=n).limit, n)
            for n in (0, 2049):
                with self.assertRaises(ValueError):
                    d.SpeechSession("unused", max_frames=n)


class VoiceTest(unittest.TestCase):
    def test_sample(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "voice.wav"
            tone = torch.sin(torch.arange(22050) * .1) * .5
            soundfile.write(path, torch.stack((tone, tone), 1).numpy(), 22050)
            audio = d._sample(path, 44100)
            self.assertEqual(audio.shape, (44100,))
            self.assertAlmostEqual(float(audio.abs().max()), .5, delta=.02)
            soundfile.write(path, (tone * 0).numpy(), 22050)
            with self.assertRaisesRegex(ValueError, "no speech"):
                d._sample(path, 44100)

    def test_voice_is_its_own_prompt_chunk(self):
        # Column 0 of a system message with one audio row, then two user turns. 7 opens every message.
        prompt = torch.tensor([7, 1, 2, 300, 9, 7, 3, 9, 7, 4])[:, None].repeat(1, 11)
        for keep, size in ((True, 5), (False, 10)):
            backbone = NS(device=torch.device("cpu"), keep=keep)
            model = NS(backbone=backbone, audio_decoder=NS(), config=NS(audio_decoder=NS(vocab_size=4096)))

            def generate(model, prompt, **kw):
                self.assertEqual(kw["prefill_chunk_size"], size)
                backbone.decode_start = time.perf_counter()
                return torch.ones((2, 11), dtype=torch.long), "eos"

            with patch.object(d, "generate_drama3", generate):
                watch = d._PauseCheck(NS(sample_rate=44100, frame_length=2048))
                self.assertEqual(d._attempt(model, prompt, 5, watch)[1], "eos")


@unittest.skipUnless(os.environ.get("BASALT_DRAMA3_PACK"), "needs a pack")
class PieceTest(unittest.TestCase):
    @torch.inference_mode()
    def test_pieces_match_whole_take(self):
        codec, _ = d._codec(d.ModelFile(os.environ["BASALT_DRAMA3_PACK"]), torch.device("cpu"), 64)
        torch.manual_seed(5)
        codes = torch.randint(0, 1024, (10, 40))
        whole = codec.from_indices(codes[None].clone())[0, 0]
        pieces = torch.cat([d._piece(codec, codes[:, :end], end - 8) for end in range(8, 41, 8)])
        self.assertEqual(pieces.shape, whole.shape)
        self.assertLess(float((pieces - whole).abs().max()), 1 / 32768)


@unittest.skipUnless(os.environ.get("BASALT_DRAMA3_PACK"), "needs a pack and a free GPU")
class TowerTest(unittest.TestCase):
    SETTINGS = dict(temperature=1.0, top_p=1.0, top_k=0, epsilon_cutoff=1e-3)

    @torch.inference_mode()
    def setUp(self):
        pack = d.ModelFile(os.environ["BASALT_DRAMA3_PACK"])
        self.cfg, _ = d._settings(pack)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.tower = d._tower(pack, self.cfg, self.device)
        self.tower.setup_caches(128)
        self.addCleanup(self.tower.close)
        torch.manual_seed(37)

    def ids(self, scores):
        return torch.where(scores == 0, self.cfg.eos_token_id, self.cfg.semantic_start_token_id + scores - 1)

    @contextmanager
    def fp32(self):
        """Run Fish's code on the same INT8 weights with FP32 activations and a BF16 cache, as Basalt does."""
        def weight(layer):
            return (layer.codes.float().unflatten(-1, (-1, 128)) * layer.scales.float()[..., None]).flatten(-2)

        def norm(layer, x):
            x = x.float()
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + layer.eps) * (1 + layer.weight.float())

        layers = [x.transformer_layer.attention for x in (*self.tower.shared_layers, *self.tower.residual_layers)]
        caches = [(x.k_cache, x.v_cache) for x in layers]
        copy, bag = torch.Tensor.index_copy_, torch.nn.functional.embedding_bag
        for x in layers:
            x.k_cache, x.v_cache = x.k_cache.float(), x.v_cache.float()
        with patch.object(d._Q8, "weight", property(weight)), patch.object(ZeroCenteredRMSNorm, "forward", norm), \
                patch.object(torch.nn.functional, "embedding_bag", lambda x, w, mode: bag(x, w.float(), mode=mode)), \
                patch.object(torch.Tensor, "index_copy_", lambda x, dim, at, y: copy(x, dim, at, y.bfloat16().float())):
            yield
        for x, (keys, values) in zip(layers, caches):
            x.k_cache, x.v_cache = keys, values

    @torch.inference_mode()
    def test_frames_match_fish(self):
        # With constant noise both samplers take the most probable code.
        rows = 60
        codes = torch.randint(0, d.RESIDUAL_CODEBOOK_SIZE, (rows, 10), device=self.device)
        frames = torch.cat((self.cfg.semantic_start_token_id + codes[:, :1], codes), 1)
        frames[::7, 0] = 100    # text rows
        hidden = torch.randn(rows, 2048, device=self.device, dtype=torch.bfloat16)
        positions = torch.arange(rows, device=self.device)
        self.tower.prefill(hidden[:20], positions[:20], frames[:20], frames[1:21])
        same = 0
        with patch.object(torch.Tensor, "exponential_", lambda x: x.fill_(1)):
            for i in range(20, rows):
                scores = torch.randn(1, 4097, device=self.device)
                logits = torch.empty(1, self.cfg.text.vocab_size, device=self.device)
                logits[:, self.ids(torch.arange(4097, device=self.device))] = scores
                rest = hidden[i:i + 1], positions[i:i + 1], frames[i:i + 1], frames[:i + 1, 0]
                with self.fp32():
                    expected = d.FishOmniAudioDecoder.decode_step(self.tower, logits, *rest, **self.SETTINGS)
                same += torch.equal(self.tower.decode_step(scores, *rest, **self.SETTINGS), expected.cpu())
        self.assertGreaterEqual(same, 39)   # rounding can order two close codes differently

    @torch.inference_mode()
    def test_reference_sampling(self):
        position = torch.tensor([20], device=self.device)
        frames = torch.zeros(1, 11, device=self.device, dtype=torch.long)
        hidden = torch.randn(1, 2048, device=self.device, dtype=torch.bfloat16)
        replaced = 0
        for trial in range(200):
            scores = torch.randn(1, 4097, device=self.device) * 3
            values, order, kept = reference_candidates(scores, 1.0, 0, 1.0, 1e-3)
            # Half of the trials have seen every likely token but the best one, EOS among them.
            history = torch.full((21,), 7, device=self.device)
            if trial % 2:
                scores[0, 0] = values[0, 1]
                values, order, kept = reference_candidates(scores, 1.0, 0, 1.0, 1e-3)
                history[-16:] = self.ids(order[0, 1:17])
            frame = self.tower.decode_step(scores, hidden, position, frames, history, **self.SETTINGS)
            keys = (values - self.tower.noise[order].log()).masked_fill(~kept, -torch.inf)
            expected = self.ids(order[0, keys.argmax()])
            if (history[-16:] == expected).any():
                expected, replaced = self.ids(order[0, 0]), replaced + 1
            self.assertEqual(int(frame[0, 0]), int(expected))
            self.assertTrue(((frame[0, 1:] >= 0) & (frame[0, 1:] < d.RESIDUAL_CODEBOOK_SIZE * 4)).all())
            self.assertTrue((frame[0, 2:] < d.RESIDUAL_CODEBOOK_SIZE).all())
        self.assertGreater(replaced, 10)

    @torch.inference_mode()
    def test_rejects_non_finite_scores(self):
        scores = torch.zeros(1, 4097, device=self.device)
        scores[0, 9] = torch.nan
        frames = torch.zeros(1, 11, device=self.device, dtype=torch.long)
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            self.tower.decode_step(scores, torch.ones(1, 2048, device=self.device), torch.tensor([0], device=self.device),
                                   frames, frames[:, 0], **self.SETTINGS)
