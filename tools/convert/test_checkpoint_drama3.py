"""Round-trip a small Drama 3 speech pack with the release's expert layout and all ten codebooks."""
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_drama3 as D  # noqa: E402
from convert_job import Job, ModelFile, die, fingerprint  # noqa: E402
from test_checkpoint import bf16, needs_regex, write_safetensors  # noqa: E402


def fixture(d):
    """Write the checkpoint and return the digest that identifies its weights."""
    # Retain the real GDN head layout, full semantic range and one 3:1 layer group.
    tc = dict(D.TEXT, layer_types=["linear_attention"] * 3 + ["full_attention"],
              mlp_layer_types=["moe"] * 4, rope_parameters={
                  "rope_type": "default", "partial_rotary_factor": 0.25, "rope_theta": 10000000})
    cfg = dict(model_type="fish_omni", fish_schema_version=1, text_config=tc,
               speech_template_version="reference-bracket-v1", **D.IDS, audio_decoder_config=D.AUDIO,
               quantization_config=D.FP8)
    for name in ("LICENSE", "codec.pth"):
        (d / name).write_bytes(name.encode())
    (d / "config.json").write_text(json.dumps(cfg))
    special = ["<|im_end|>", "<|endoftext|>", "<|audio_pad|>"]
    special += [f"<|speaker:{i}|>" for i in range(16)] + [f"<|semantic:{i}|>" for i in range(4096)]
    (d / "tokenizer_config.json").write_text(json.dumps(dict(eos_token=special[0], pad_token=special[1])))
    (d / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": {"a": 0}, "merges": ["a a"]},
        "pre_tokenizer": {"pretokenizers": [{"type": "Split", "pattern": {"Regex": C.QWEN35_HF_SPLIT}}]},
        "added_tokens": [dict(id=i + 1, content=t, special=True) for i, t in enumerate(special)]}))
    tensors = {}

    def add(key, *shape):
        tensors[key] = ("BF16", shape, bytes(2 * int(np.prod(shape))))

    add("model.language_model.embed_tokens.weight", 4116, 256)
    add("model.language_model.norm.weight", 256)
    add("lm_head.weight", 4116, 256)
    for key, shape in D._tower_shapes():
        add(key, *shape)
    rng = np.random.default_rng(12)
    for i in range(4):
        p = f"model.language_model.layers.{i}."
        add(p + "input_layernorm.weight", 256)
        add(p + "post_attention_layernorm.weight", 256)
        add(p + "mlp.gate.weight", 2, 256)
        add(p + "mlp.shared_expert_gate.weight", 1, 256)
        for role in ("gate_proj", "up_proj", "down_proj"):
            add(p + f"mlp.shared_expert.{role}.weight", 256, 256)
        for key in (p + f"mlp.experts.{e}.{role}_proj.weight" for e in range(2) for role in ("gate", "up", "down")):
            codes = rng.integers(0, 127, (256, 256), np.uint8) | rng.integers(0, 2, (256, 256), np.uint8) << 7
            tensors[key] = "F8_E4M3", codes.shape, codes.tobytes()
            tensors[key + "_scale_inv"] = "F32", (2, 2), rng.uniform(1e-4, 1e-3, (2, 2)).astype("<f4").tobytes()
        if i < 3:
            p += "linear_attn."
            for k, rows in (("a", 32), ("b", 32), ("qkv", 8192), ("z", 4096)):
                add(p + f"in_proj_{k}.weight", rows, 256)
            add(p + "out_proj.weight", 256, 4096)
            add(p + "conv1d.weight", 8192, 1, 4)
            add(p + "A_log", 32)
            add(p + "norm.weight", 128)
            tensors[p + "dt_bias"] = ("BF16", (32,), bf16(np.arange(32)).tobytes())
        else:
            p += "self_attn."
            for k, rows in (("q", 1024), ("k", 256), ("v", 256)):
                add(p + f"{k}_proj.weight", rows, 256)
            add(p + "o_proj.weight", 256, 512)
            add(p + "q_norm.weight", 256)
            add(p + "k_norm.weight", 256)
    write_safetensors(d / "model-00001-of-00001.safetensors", tensors)
    return hashlib.sha256(b"".join(raw for _, shape, raw in tensors.values() if len(shape) == 1)).hexdigest()


class DramaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.d = Path(tmp.name)
        small = patch.dict(D.TEXT, hidden_size=256, num_hidden_layers=4, num_attention_heads=2,
                           num_key_value_heads=1, num_experts=2, num_experts_per_tok=1, vocab_size=4116,
                           moe_intermediate_size=256, shared_expert_intermediate_size=256)
        for change in (small,
                       patch.dict(D.IDS, semantic_start_token_id=20, semantic_end_token_id=4115, eos_token_id=1,
                                  pad_token_id=2, audio_pad_token_id=3),
                       patch.dict(D.AUDIO, dim=64, text_dim=64, n_head=2, n_local_heads=1, head_dim=32, intermediate_size=128),
                       patch.object(D, "CODEC_SHA256", hashlib.sha256(b"codec.pth").hexdigest())):
            change.start()
            cls.addClassCleanup(change.stop)
        weights = patch.object(D, "WEIGHTS_SHA256", fixture(cls.d))
        weights.start()
        cls.addClassCleanup(weights.stop)

    def test_rejects_other_weights(self):
        # The same names, shapes and configuration with other values in one tensor.
        ck = C.Checkpoint(self.d)
        norm = "model.language_model.norm.weight"
        path, _, *rest = ck.t[norm]
        ck.t[norm] = path, ck.t["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"][1], *rest
        with self.assertRaisesRegex(D.S.ConvertError, D.REVISION):
            D.DramaPlan(ck)

    def test_rejects_incompatible_inputs(self):
        for key, value in (("rotary_interleaved", True), ("num_experts_per_tok", 2), ("num_experts", 3),
                           ("layer_types", ["full_attention"] * 4), ("mtp_num_hidden_layers", 1)):
            ck = C.Checkpoint(self.d)
            ck.text[key] = value
            with self.subTest(key=key), self.assertRaises(D.S.ConvertError):
                D.DramaPlan(ck)
        ck = C.Checkpoint(self.d)
        ck.config["quantization_config"] = D.NVFP4
        with self.assertRaisesRegex(D.S.ConvertError, "quant_method"):
            D.DramaPlan(ck)
        ck = C.Checkpoint(self.d)
        expert = "model.language_model.layers.3.mlp.experts.1.up_proj.weight"
        ck.t[expert + "_scale_inv"][3][:] = [1, 4]
        with self.assertRaisesRegex(D.S.ConvertError, "weight_scale_inv"):
            D.DramaPlan(ck)
        for key in (expert, expert + "_scale_inv"):
            ck = C.Checkpoint(self.d)
            del ck.t[key]
            with self.subTest(key=key), self.assertRaisesRegex(D.S.ConvertError, "per routed expert"):
                D.DramaPlan(ck)
        ck = C.Checkpoint(self.d)
        ck.t["audio_decoder_mtp.heads.8.weight"][3].reverse()
        with self.assertRaisesRegex(D.S.ConvertError, "heads.8"):
            D.DramaPlan(ck)
        ck = C.Checkpoint(self.d)
        ck.t["model.language_model.layers.3.self_attn.q_proj.weight"][3].reverse()
        with self.assertRaisesRegex(D.S.ConvertError, "q_proj"):
            D.DramaPlan(ck)

    def test_position_norm_and_tokens(self):
        ck = C.Checkpoint(self.d)
        p = D.DramaPlan(ck)
        kv = p.make_kv("test")
        self.assertEqual(kv["qwen35moe.rope.dimension_sections"], [32, 0, 0, 0])
        self.assertNotIn("mrope_section", ck.text["rope_parameters"])
        self.assertEqual(kv["qwen35moe.attention.recurrent_layers"], [True] * 3 + [False])
        self.assertEqual(kv["qwen35moe.nextn_predict_layers"], 0)
        self.assertNotIn("qwen35moe.image_token_id", kv)
        self.assertEqual(kv["tokenizer.ggml.tokens"][4115], "<|semantic:4095|>")
        np.testing.assert_array_equal(p.values("blk.0.ssm_dt.bias"), np.arange(32).reshape(16, 2).T.flatten())
        np.testing.assert_array_equal(p.values("blk.0.ssm_norm.weight"), 0)
        np.testing.assert_array_equal(p.values("blk.3.attn_q_norm.weight"), 1)
        ck.config["semantic_start_token_id"] = 5
        with self.assertRaisesRegex(D.S.ConvertError, "semantic token"):
            p.make_kv("test")

    @needs_regex
    def test_pack_round_trip(self):
        path = self.d / "test.basalt"
        a = SimpleNamespace(checkpoint=self.d, out=path, name=None, workers=2, force=False, dry_run=True)
        D.build(a, Job, fingerprint, die)
        self.assertFalse(path.exists())
        a.dry_run = False
        D.build(a, Job, fingerprint, die)
        f = ModelFile(str(path))
        self.assertTrue(all(f.verify(n) for n in f.names()))
        self.assertFalse(any(n.startswith(("mtp/", "vision/")) for n in f.names()))
        meta = json.loads(f.read("meta"))
        self.assertEqual(meta["arch"], "qwen35moe")
        self.assertFalse(meta["fish_omni"]["backbone_only"])
        self.assertEqual(f.read("fish/codec.pth"), b"codec.pth")
        self.assertEqual(f.read("fish/tokenizer.json"), (self.d / "tokenizer.json").read_bytes())
        self.assertEqual(f.read("license/NOTICE").decode(), D.NOTICE)
        ck = C.Checkpoint(self.d)
        self.assertEqual(json.loads(f.read("fish/config.json")), dict(ck.config, quantization_config=D.NVFP4))
        tower = f.read("fish/tower.safetensors")
        end = 8 + struct.unpack_from("<Q", tower)[0]
        header = json.loads(tower[8:end])
        self.assertEqual(len(header), 192)
        for key, desc in header.items():
            a, b = desc["data_offsets"]
            self.assertEqual(tower[end + a:end + b], ck.raw(key).tobytes())
        self.assertNotIn("mtp", meta)
        self.assertNotIn("vision", meta)
        self.assertEqual(meta["tensors"]["output.scale"]["shape"], [4116])
        self.assertEqual(meta["tensors"]["output.weight"]["type"], "F8_E4M3")
        self.assertEqual(len(meta["tensors"]), 65)
        self.assertIn("quantized to NVFP4", meta["experts"]["source"])
        stride, n = meta["experts"]["blob_bytes"], 256 * 256 // 64 * 36
        self.assertEqual(stride % 144, 0)
        e2m1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
        for i, blob in enumerate(np.frombuffer(f.read("experts"), np.uint8).reshape(8, stride)):
            tail = blob[3 * n:3 * n + 16].view("<f4")
            self.assertEqual(tail[-1], 0)
            self.assertFalse(blob[3 * n + 16:].any())
            for r, role in enumerate(("gate", "up", "down")):
                key = f"model.language_model.layers.{i // 2}.mlp.experts.{i % 2}.{role}_proj.weight"
                blocks = ck.values(key + "_scale_inv").repeat(128, 0).repeat(128, 1)
                want = C.E4M3[ck.raw(key).reshape(256, 256)] * blocks
                self.assertEqual(tail[r], np.float32(np.abs(want).max()) / np.float32(6 * 448))
                rows = blob[r * n:(r + 1) * n].reshape(256, 4, 36)
                pairs = rows[..., 4:].reshape(256, 4, 4, 8)
                lanes = np.concatenate((pairs & 15, pairs >> 4), axis=-1)
                got = e2m1[lanes & 7] * np.where(lanes & 8, -1, 1) * C.E4M3[rows[..., :4]][..., None] * tail[r]
                self.assertLess(np.linalg.norm(got.reshape(256, 256) - want) / np.linalg.norm(want), 0.15)


if __name__ == "__main__":
    unittest.main()
