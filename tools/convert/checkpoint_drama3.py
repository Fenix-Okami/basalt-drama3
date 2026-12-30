"""Fish Audio Drama 3: the backbone, BF16 codebook tower and waveform codec of Fish's own release.

The release stores the routed experts as E4M3 with 128 x 128 block scales. They are rounded to NVFP4 here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import struct

import checkpoint as C
import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S

NAME = "Fish Audio Drama 3 NVFP4 (weights of 2026-10-29)"
REVISION = "9718202c34c295af2c12a665b715f2669797a2c3"    # of fishaudio/drama-3
# Over the bytes of its one-dimensional tensors in checkpoint order. Every shard holds some of them.
WEIGHTS_SHA256 = "73111c0995812a776c4415da238908c41fb3f5b730a9bb667f0a9dbe2bbff046"
CODEC_SHA256 = "74fc41c5a7151c6f350af8bd7e5d6e3accfcc7f3dfbfac23afd35af07052bb2f"
TOWER = ("audio_decoder.", "audio_decoder_mtp_shared.", "audio_decoder_mtp.")
FP8 = {"quant_method": "bsgemm-moe", "weight_block_size": [128, 128]}
# The runtime reads fish/config.json to learn the format of the experts in the pack.
NVFP4 = {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16}
# The Community License requires this attribution. The release has no notice file to copy it from.
NOTICE = ("These Fish Audio Materials are licensed under the Fish Audio Community License, Version 1.0. "
          "Copyright © 39 AI, INC. All Rights Reserved.\n\n"
          "Built with Fish Audio. Modified for Basalt: FP8 experts rounded to NVFP4, Q8_0 projections "
          "and an FP8 output head. The codebook weights and codec are unchanged.\n")
IDS = {"eos_token_id": 248046, "semantic_start_token_id": 248099, "semantic_end_token_id": 252194,
       "audio_pad_token_id": 248076, "pad_token_id": 248044}
AUDIO = {"decoder_type": "codebook_mtp_shared", "num_codebooks": 10, "vocab_size": 4096, "vq_backbone_codebooks": 1,
         "shared_enrichment_layers": 4, "dim": 2048, "text_dim": 2048, "intermediate_size": 6144,
         "n_head": 16, "n_local_heads": 2, "head_dim": 256, "layernorm_zero_centered_gamma": True,
         "attention_output_gate": True, "rotary_interleaved": True, "rotary_percent": 0.25, "rope_base": 10000000}
TEXT = {
    "model_type": "fish_omni_text", "num_hidden_layers": 40, "hidden_size": 2048,
    "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
    "linear_conv_kernel_dim": 4, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
    "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512, "shared_expert_gate": True,
    "attn_output_gate": True, "rotary_interleaved": False, "use_qk_norm": True,
    "layernorm_zero_centered_gamma": True, "attention_bias": False, "hidden_act": "silu",
    "vocab_size": 252288, "rms_norm_eps": 1e-6, "max_position_embeddings": 262144,
}


def _require(cfg, expected, where):
    for k, v in expected.items():
        if cfg.get(k) != v:
            raise S.ConvertError(f"config.json: expected {where}{k} = {v!r}, got {cfg.get(k)!r}")


def _backbone(ck):
    c, tc = ck.config, ck.text
    _require(c, {"model_type": "fish_omni", "fish_schema_version": 1,
                 "speech_template_version": "reference-bracket-v1"}, "")
    _require(c.get("quantization_config") or {}, FP8, "quantization_config.")
    _require(tc, TEXT, "text_config.")
    _require(c, IDS, "")
    _require(tc.get("rope_parameters") or {}, {"rope_type": "default", "partial_rotary_factor": 0.25,
                                              "rope_theta": 10000000}, "text_config.rope_parameters.")
    _require(c.get("audio_decoder_config") or {}, AUDIO, "audio_decoder_config.")
    n = tc["num_hidden_layers"]
    if (tc.get("layer_types") != (["linear_attention"] * 3 + ["full_attention"]) * (n // 4)
            or tc.get("mlp_layer_types") != ["moe"] * n or not tc.get("norm_topk_prob", True)
            or tc.get("mtp_num_hidden_layers", 0)):
        raise S.ConvertError("config.json: expected Drama 3's 3:1 hybrid layers, normalized routed experts and no text MTP")
    # All rotary pairs use the sequence position. The engine requires a partition
    # even for one-dimensional RoPE, and checks the sum against the rotary width.
    adapted = copy.copy(ck)
    adapted.text = dict(tc, full_attention_interval=4,
                        rope_parameters=dict(tc["rope_parameters"], mrope_section=[32, 0, 0]))
    return adapted


def _check_weights(ck):
    """Fish's releases share their tensor names and configuration, so only the bytes of the weights tell them apart."""
    digest = hashlib.sha256()
    for key in ck.order:
        if len(ck.t[key][3]) == 1:
            digest.update(ck.raw(key))
    if (found := digest.hexdigest()) != WEIGHTS_SHA256:
        raise S.ConvertError(f"these are not the weights of fishaudio/drama-3 at revision {REVISION} (digest {found})")


class DramaPlan(M.MoePlan):
    TEXT_TYPE = "fish_omni_text"
    GLOBALS = {k: v for k, v in Q.GLOBAL.items() if not k.startswith("mtp.")}
    QWEN_VISION = False

    def __init__(self, ck, head=None):
        ck = _backbone(ck)
        self._check_shapes(ck)
        self.audio = _tower_header(ck)
        _check_weights(ck)
        for name in ("LICENSE", "codec.pth"):
            if not (ck.dir / name).is_file():
                raise S.ConvertError(f"missing Drama 3 file {name}")
        with (ck.dir / "codec.pth").open("rb") as codec:
            if hashlib.file_digest(codec, "sha256").hexdigest() != CODEC_SHA256:
                raise S.ConvertError("unexpected Drama 3 codec.pth checksum")
        super().__init__(ck, head)

    @staticmethod
    def _check_shapes(ck):
        # Reject mismatched rows before reading the head or starting any quantization.
        tc = ck.text
        h, v, ff = tc["hidden_size"], tc["vocab_size"], tc["moe_intermediate_size"]
        q, kv = tc["num_attention_heads"] * tc["head_dim"], tc["num_key_value_heads"] * tc["head_dim"]
        vh, d = tc["linear_num_value_heads"], tc["linear_value_head_dim"]
        channels = S.GDN_QK_ROWS + vh * d
        shapes = {"model.language_model.embed_tokens.weight": (v, h), "lm_head.weight": (v, h),
                  "model.language_model.norm.weight": (h,)}
        common = {"input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,),
                  "mlp.gate.weight": (tc["num_experts"], h), "mlp.shared_expert_gate.weight": (1, h),
                  "mlp.shared_expert.gate_proj.weight": (ff, h), "mlp.shared_expert.up_proj.weight": (ff, h),
                  "mlp.shared_expert.down_proj.weight": (h, ff)}
        linear = {"in_proj_qkv.weight": (channels, h), "in_proj_z.weight": (vh * d, h),
                  "in_proj_a.weight": (vh, h), "in_proj_b.weight": (vh, h), "dt_bias": (vh,), "A_log": (vh,),
                  "conv1d.weight": (channels, 1, tc["linear_conv_kernel_dim"]), "norm.weight": (d,),
                  "out_proj.weight": (h, vh * d)}
        full = {"q_proj.weight": (2 * q, h), "k_proj.weight": (kv, h), "v_proj.weight": (kv, h),
                "o_proj.weight": (h, q), "q_norm.weight": (tc["head_dim"],), "k_norm.weight": (tc["head_dim"],)}
        for i, kind in enumerate(tc["layer_types"]):
            p = f"{M.LAYER_PREFIX}{i}."
            shapes.update({p + k: sh for k, sh in common.items()})
            prefix, mixer = ("linear_attn.", linear) if kind == "linear_attention" else ("self_attn.", full)
            shapes.update({p + prefix + k: sh for k, sh in mixer.items()})
        for key, shape in shapes.items():
            ck.need(key, "BF16", shape)
        count = 0
        for key, (_, _, dtype, shape, size) in ck.t.items():
            if key.startswith(TOWER):
                continue
            if key not in shapes:
                if ".mlp.experts." not in key or not key.endswith((".weight", ".weight_scale_inv")):
                    raise S.ConvertError(f"unexpected backbone tensor {key}")
                count += 1
            if math.prod(shape) * {"BF16": 2, "F32": 4, "F8_E4M3": 1}.get(dtype, -1) != size:
                raise S.ConvertError(f"{key}: invalid tensor byte count")
        if count != tc["num_hidden_layers"] * tc["num_experts"] * 6:
            raise S.ConvertError("expected three FP8 matrices and their scales per routed expert")

    def keys(self, ck):
        return [k for k in super().keys(ck) if not k.startswith(TOWER)]

    def _read_experts(self, ck, n_layers):
        self.bank = C.CheckpointExperts(ck)
        self.EXPERT_SOURCE = "Fish Audio's E4M3 experts with 128 x 128 block scales, " + self.bank.repack_text()

    def _chunks(self, pool, layers):
        # The shared converter writes a 16-byte scale trailer. The qwen35moe
        # kernels additionally stride by a whole number of aligned 36-byte blocks.
        if layers != list(range(self.n_layers)) or self.bank.blob + self.pad != self.blob:
            raise S.ConvertError("unexpected Drama 3 expert layout")
        pad = bytes(self.pad)
        for batch in self.bank.chunks(pool, group=M.EXPERTS_PER_JOB):
            for off in range(0, len(batch), self.bank.blob):
                yield batch[off:off + self.bank.blob] + pad

    def make_kv(self, name):
        kv = super().make_kv(name)
        kv["general.license"] = "fish-audio-community-license"
        c = self.ck.config
        start, end = c.get("semantic_start_token_id"), c.get("semantic_end_token_id")
        tokens = kv["tokenizer.ggml.tokens"]
        if (not isinstance(start, int) or not isinstance(end, int) or end - start != 4095
                or not 0 <= start <= end < len(tokens)
                or any(tokens[start + i] != f"<|semantic:{i}|>" for i in range(4096))):
            raise S.ConvertError("tokenizer.json: invalid Drama 3 semantic token range")
        if any(tokens[start - 16 + i] != f"<|speaker:{i}|>" for i in range(16)):
            raise S.ConvertError("tokenizer.json: invalid Drama 3 speaker IDs")
        for key, token in (("eos_token_id", "<|im_end|>"), ("pad_token_id", "<|endoftext|>"),
                           ("audio_pad_token_id", "<|audio_pad|>")):
            pos = c.get(key)
            if not isinstance(pos, int) or not 0 <= pos < len(tokens) or tokens[pos] != token:
                raise S.ConvertError(f"tokenizer.json: {key} does not identify {token}")
        if (kv.get("tokenizer.ggml.eos_token_id") != c["eos_token_id"]
                or kv.get("tokenizer.ggml.padding_token_id") != c["pad_token_id"]):
            raise S.ConvertError("tokenizer_config.json: unexpected EOS or padding token")
        return kv

    def write_sections(self, job, w, pool):
        meta = super().write_sections(job, w, pool)
        header, keys, size = self.audio

        def chunks():
            yield header
            for key in keys:
                yield self.ck.raw(key).tobytes()

        job.chunks("fish/tower.safetensors", chunks(), size)
        for name in ("codec.pth", "tokenizer.json"):
            job.file("fish/" + name, self.ck.dir / name)
        c = self.ck.config
        job.bytes("fish/config.json", json.dumps(dict(c, quantization_config=NVFP4), indent=2).encode())
        job.file("license/LICENSE", self.ck.dir / "LICENSE")
        job.bytes("license/NOTICE", NOTICE.encode())
        meta["fish_omni"] = {"backbone_only": False, "num_codebooks": 10, **{k: c[k] for k in (
            "speech_template_version", "semantic_start_token_id", "semantic_end_token_id",
            "audio_pad_token_id", "eos_token_id")}}
        return meta


def _tower_shapes():
    h, ff, d = AUDIO["dim"], AUDIO["intermediate_size"], AUDIO["head_dim"]
    q, kv = AUDIO["n_head"] * d, AUDIO["n_local_heads"] * d
    v, books = AUDIO["vocab_size"], AUDIO["num_codebooks"]
    yield "audio_decoder.codebook_embeddings.weight", (v * books, h)
    for i in range(books - 1):
        yield f"audio_decoder_mtp.heads.{i}.weight", (v, h)
    for module, count, embedding in (("audio_decoder_mtp", books - 1, "codebook_embedding"),
                                      ("audio_decoder_mtp_shared", AUDIO["shared_enrichment_layers"], "semantic_embedding")):
        for i in range(count):
            p = f"{module}.layers.{i}."
            yield p + embedding + ".weight", (v, h)
            yield p + "eh_proj.weight", (h, h * 2)
            for name in ("hnorm", "enorm", "final_layernorm", "transformer_layer.attention_norm",
                         "transformer_layer.ffn_norm"):
                yield p + name + ".weight", (h,)
            p += "transformer_layer."
            yield p + "attention.q_norm.weight", (d,)
            yield p + "attention.k_norm.weight", (d,)
            yield p + "attention.wqkv.weight", (2 * (q + kv), h)
            yield p + "attention.wo.weight", (h, q)
            for name, shape in (("w1", (ff, h)), ("w2", (h, ff)), ("w3", (ff, h))):
                yield p + "feed_forward." + name + ".weight", shape


def _tower_header(ck):
    """One contiguous safetensors section, streamed in checkpoint order without changing BF16 bytes."""
    header, off = {}, 0
    for key in ck.order:
        if key.startswith(TOWER):
            _, _, dtype, shape, size = ck.t[key]
            if dtype != "BF16" or not size or math.prod(shape) * 2 != size:
                raise S.ConvertError(f"{key}: invalid codebook tensor")
            header[key] = dict(dtype=dtype, shape=shape, data_offsets=[off, off + size])
            off += size
    if len(header) != 192:
        raise S.ConvertError("expected the complete 192-tensor codebook tower")
    for key, shape in _tower_shapes():
        ck.need(key, "BF16", shape)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw, list(header), 8 + len(raw) + off


def build(a, Job, fingerprint, die):
    a.name = a.name or NAME
    if not a.dry_run:
        Q.build(a, Job, fingerprint, die, DramaPlan)
        return
    try:
        plan = DramaPlan(C.Checkpoint(a.checkpoint))
        plan.make_kv(a.name)
        size, _ = plan._layout(range(plan.n_layers))
        dense = sum(t.expected_bytes() for t in plan.tensors.values()) + sum(s.nbytes for s in plan.row_scale.values())
        print(f"{a.name}: {plan.n_layers} qwen35moe layers, {len(plan.tensors)} tensors plus head scales, "
              f"{plan.n_expert * plan.n_layers} NVFP4 experts ({size} bytes). "
              f"Backbone {(size + dense) / 2**30:.3f} GiB, codebooks {plan.audio[2] / 2**30:.3f} GiB, "
              "weights and codec verified.")
    except S.ConvertError as err:
        die(str(err))
