"""Drama 3's offline speech contract. Run with the Fish environment and unittest discovery."""
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import soundfile
import torch

from src.models.qwen35 import drama3 as d


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.model = NS(tokenizer=None, backbone=NS(device=torch.device("cpu"), keep=False), audio_decoder=NS(),
                        config=NS(audio_decoder=NS(vocab_size=4096)))
        self.codec = NS(sample_rate=44100, frame_length=2048,
                        from_indices=lambda x: x[:, :1].float().repeat_interleave(2048, dim=-1))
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

    def test_silent_waveform_not_in_history(self):
        self.script = [(1, "eos", 0), (2, "eos", 3)]
        out = self.run_chunks("Hello")
        self.assertEqual(self.history, [("Hello", [])])
        self.assertEqual(int(out[0][0]), 3)
        self.assertIsNone(self.model.audio_decoder.pause_check)

    def test_batch_failure_writes_nothing(self):
        self.script = [(3, "eos", 1), (5, "length", 2), (0, "eos", 0)]
        self.model.backbone.close = lambda: None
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
                self.assertEqual(d._attempt(model, prompt, 5, NS(sample_rate=44100, frame_length=2048))[1], "eos")


@unittest.skipUnless(os.environ.get("BASALT_DRAMA3_PACK"), "needs a pack and a free GPU")
class GraphTest(unittest.TestCase):
    @torch.inference_mode()
    def test_reference_replay(self):
        pack = d.ModelFile(os.environ["BASALT_DRAMA3_PACK"])
        cfg, _ = d._settings(pack)
        device = torch.device("cuda", torch.cuda.current_device())
        tower = d._tower(pack, cfg, device)
        self.assertEqual(tower.reference_sampling, "argmax")
        tower.setup_caches(128)
        torch.manual_seed(37)
        logits = torch.randn(1, cfg.text.vocab_size, device=device)
        hidden = torch.randn(1, 2048, device=device, dtype=torch.bfloat16)
        frames = torch.zeros(1, 11, device=device, dtype=torch.long)
        settings = dict(temperature=1.0, top_p=1.0, top_k=0, epsilon_cutoff=1e-3)
        # The first call captures. Later calls must consume the same draws and use fresh inputs.
        for position in (16, 17, 18):
            history = torch.full((position + 1,), cfg.eos_token_id, device=device)
            args = (logits, hidden, torch.tensor([position], device=device), frames, history)
            torch.manual_seed(position)
            expected = d.FishOmniAudioDecoder.decode_step(tower, *args, **settings)
            after = torch.cuda.get_rng_state()
            torch.manual_seed(position)
            actual = tower.decode_step(*args, **settings)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(torch.cuda.get_rng_state(), after))
            self.assertTrue((actual[:, 2:] < d.RESIDUAL_CODEBOOK_SIZE).all())
            hidden.neg_()
            logits.neg_()
        self.assertEqual(len(tower.graphs), 1)
