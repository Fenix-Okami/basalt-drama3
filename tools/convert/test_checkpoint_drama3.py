"""Round-trip a small Drama 3 speech pack with real ModelOpt layouts and all ten codebooks."""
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
from test_checkpoint import bf16, expert_tensors, needs_regex, write_safetensors  # noqa: E402


def fixture(d):
    # Retain the real GDN head layout, full semantic range and one 3:1 layer group.
    tc = dict(D.TEXT, layer_types=["linear_attention"] * 3 + ["full_attention"],
              mlp_layer_types=["moe"] * 4, rope_parameters={
                  "rope_type": "default", "partial_rotary_factor": 0.25, "rope_theta": 10000000})
    cfg = dict(model_type="fish_omni", fish_schema_version=1, text_config=tc,
               speech_template_version="reference-bracket-v1", **D.IDS, audio_decoder_config=D.AUDIO,
               quantization_config=dict(quant_method="modelopt", quant_algo="W4A16_NVFP4", group_size=16))
    for name in ("LICENSE", "NOTICE", "codec.pth"):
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
        for e in range(2):
            for key, (dt, shape, raw) in expert_tensors(i, e, 256, 256).items():
                if dt == "U8":
                    raw = rng.bytes(len(raw))
                elif dt == "F8_E4M3":
                    raw = rng.integers(0, 127, size=len(raw), dtype=np.uint8).tobytes()
                elif key.endswith("weight_scale_2"):
                    raw = np.float32(rng.uniform(0.001, 0.008)).tobytes()
                tensors[key] = dt, shape, raw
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
    shard = "model-00001.safetensors"
    write_safetensors(d / shard, tensors)
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, shard)}))


class DramaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.d = Path(tmp.name)
        small = patch.dict(D.TEXT, hidden_size=256, num_hidden_layers=4, num_attention_heads=2,
                           num_key_value_heads=1, num_experts=2, num_experts_per_tok=1, vocab_size=4116,
                           moe_intermediate_size=256, shared_expert_intermediate_size=256)
        for change in (small, patch.object(D, "EXPERT_COUNTS", (2,)),
                       patch.dict(D.IDS, semantic_start_token_id=20, semantic_end_token_id=4115, eos_token_id=1,
                                  pad_token_id=2, audio_pad_token_id=3),
                       patch.dict(D.AUDIO, dim=64, text_dim=64, n_head=2, n_local_heads=1, head_dim=32, intermediate_size=128),
                       patch.object(D, "CODEC_SHA256", hashlib.sha256(b"codec.pth").hexdigest())):
            change.start()
            cls.addClassCleanup(change.stop)
        fixture(cls.d)

    def test_index(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "config.json").write_text("{}")
            write_safetensors(root / "model-00001.safetensors", {"a": ("U8", (1,), bytes(1))})
            (root / "model.safetensors.index.json").write_text('{"weight_map":{"a":"model-00002.safetensors"}}')
            with self.assertRaisesRegex(D.S.ConvertError, "index"):
                C.Checkpoint(root)

    def test_rejects_incompatible_inputs(self):
        for key, value in (("rotary_interleaved", True), ("num_experts_per_tok", 2),
                           ("layer_types", ["full_attention"] * 4), ("mtp_num_hidden_layers", 1)):
            ck = C.Checkpoint(self.d)
            ck.text[key] = value
            with self.subTest(key=key), self.assertRaises(D.S.ConvertError):
                D.DramaPlan(ck)
        ck = C.Checkpoint(self.d)
        ck.config["quantization_config"]["quant_method"] = "gptq"
        with self.assertRaisesRegex(D.S.ConvertError, "quant_method"):
            D.DramaPlan(ck)
        ck = C.Checkpoint(self.d)
        key = "model.language_model.layers.0.mlp.experts.1.up_proj.weight_scale"
        ck.t[key][3][:] = [16, 256]
        with self.assertRaisesRegex(D.S.ConvertError, "weight_scale"):
            D.DramaPlan(ck)
        del ck.t[key]
        with self.assertRaisesRegex(D.S.ConvertError, "per routed expert"):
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
        self.assertIn(b"Built with Fish Audio", f.read("license/NOTICE"))
        ck = C.Checkpoint(self.d)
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
        stride = meta["experts"]["blob_bytes"]
        self.assertEqual(stride % 144, 0)
        raw = f.read("experts")
        self.assertEqual(len(raw), 8 * stride)
        n = 256 * 256 // 64 * 36
        for i in (0, 1, 7):
            blob = raw[i * stride:(i + 1) * stride]
            tail = np.frombuffer(blob, "<f4", 4, 3 * n)
            self.assertEqual(tail[-1], 0)
            self.assertFalse(any(blob[3 * n + 16:]))
            for r, role in enumerate(("gate", "up", "down")):
                key = f"model.language_model.layers.{i // 2}.mlp.experts.{i % 2}.{role}_proj.weight"
                self.assertEqual(tail[r].tobytes(), ck.raw(key + "_scale_2").tobytes())
                blocks = np.frombuffer(blob, np.uint8, n, r * n).reshape(-1, 36)
                np.testing.assert_array_equal(blocks[:, :4].reshape(-1), ck.raw(key + "_scale"))
                pairs = blocks[:, 4:].reshape(-1, 8)
                lanes = np.concatenate((pairs & 15, pairs >> 4), axis=1)
                codes = lanes[:, ::2] | (lanes[:, 1::2] << 4)
                np.testing.assert_array_equal(codes.reshape(-1), ck.raw(key))


if __name__ == "__main__":
    unittest.main()
