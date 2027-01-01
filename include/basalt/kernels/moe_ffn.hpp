// include/basalt/kernels/moe_ffn.hpp - the routed-expert FFN of a dense-stack layer: a softmax router picks `n_used` of
// `n_expert` SwiGLU experts per token, a shared expert (an ordinary FFN the caller runs) is gated by a sigmoid, and the
// layer's output joins the BF16 residual.
//
// An expert is one blob [gate | up | down] of NVFP4 blocks (64 values in 36 bytes: four UE4M3 group scales, then 32 code
// bytes where group s keeps value j in the low nibble of byte 8 s + j and value j + 8 in the high one) and an FP32 tail
// {s_gate, s_up, s_down, 0}; gate and up are [ff][hidden] rows, down [hidden][ff].  Rows are tokens, FP32 unless said.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
struct NativeExpertLayout;
}

namespace basalt::kernels::moe {

/// The expert tables of one layer: `n_expert` blobs `blob` bytes apart from `base` (device). `type`: the blobs' format,
/// NVFP4 (40, as above) or MXFP8 (46: per 128 values four UE8M0 scales of 32, then 128 E4M3 codes; no tail), gate, up
/// and down alike.
struct Experts {
    const uint8_t* base = nullptr;
    size_t blob = 0;
    int n_expert = 0, hidden = 0, ff = 0;
    int type = 40;
};

/// Where an expert's FP32 tail {s_gate, s_up, s_down, 0} lies in its blob, and the blob's bytes (the tail rounded up to a
/// multiple of 144: MMQ strides experts in whole 36-byte blocks, 16-byte aligned) for these widths (multiples of 64).
size_t tail_offset(int hidden, int ff);
size_t blob_bytes(int hidden, int ff);

/// logits[t][r] = x_t . w_r for the `rows` rows of w (BF16 [rows][hidden]: the router's, then the shared expert's gate), x
/// FP32 [T][hidden]; hidden 2048.  Rows of logits are `ld` floats apart.
void router(const float* x, const uint16_t* w, int T, int hidden, int rows, float* logits, int ld, void* stream);

/// For each of T tokens (rows of `logits`, `ld` floats apart; the router's `n_expert` outputs come first): softmax over the
/// `n_expert` logits, the `n_used` largest (the lower expert first on a tie) as
/// idx[t][k] with their probabilities renormalised to sum 1 (the sum clamped to 6.1e-5 below) as wgt[t][k], k in descending
/// order of probability.
void top_k(const float* logits, int ld, int T, int n_expert, int n_used, int32_t* idx, float* wgt, void* stream);

/// The pairs p = t * n_used + k of T tokens' choices idx [T][n_used] grouped by expert, for the grouped products of a prompt
/// chunk: bounds [n_expert + 1] (the first entry of each expert's run), and for entry i its token row tok[i], its pair
/// dst[i] and its expert exp[i].  The entries of an expert are in no fixed order.  T * n_used at most 32768.
void group(const int32_t* idx, int T, int n_used, int n_expert, int32_t* bounds, int32_t* tok, int32_t* dst, int32_t* exp, void* stream);

/// A layer whose experts all lie in mapped host memory and whose most used ones also have a copy on the card: each expert's
/// address now (its copy's, or home + e * blob) and its score, the rows that chose it with a half-life of kKeepRows calls.
struct KeptExperts {
    const uint8_t* home = nullptr;
    size_t blob = 0;                       // a multiple of 16
    int n_expert = 0;                      // at most 512
    unsigned long long* blobs = nullptr;   // device [n_expert]
    float* scores = nullptr;               // device [n_expert]
};
constexpr int kKeepRows = 32;
/// The copies of one keep_experts call: from and to [pairs], n [1], and the sum of n over the calls, total [1] (device).
struct ExpertCopies {
    unsigned long long *from = nullptr, *to = nullptr, *total = nullptr;
    int32_t* n = nullptr;
};
/// Copies the experts of idx [pairs] that are not on the card over those with the lowest scores that idx does not name, and
/// updates blobs and scores. With fewer copies on the card than idx needs, the rest keep their home address. A programmatic
/// dependent (pdl.hpp); the launch after it goes plain, since a product may read its weights before its pdl_wait.
void keep_experts(const int32_t* idx, int pairs, const KeptExperts& k, const ExpertCopies& c, void* stream);

/// The experts of many rows' choices idx [rows][used], which may be more than the card keeps, in passes 0, 1, ... Each pass
/// brings up to `most` of those left to the card (pass 0 as many as have a slot no row needs), those with the lowest scores
/// first and over those with the lowest scores, and sets now [n_expert] to the addresses of the pass's experts, 0 for the
/// others (moe_plan leaves them out). Every expert has its pass within load_passes. The scores count as after keep_experts
/// (or, with `share`, share_experts) of each row. left [n_expert] is the passes' own. The launch after it goes plain.
constexpr int load_passes(int experts, int slots, int most) {
    return 1 + (experts > slots ? (experts - slots + most - 1) / most : 0);
}
void load_experts(const int32_t* idx, int rows, int used, int pass, int most, bool share, const KeptExperts& k, const ExpertCopies& c,
                  int32_t* left, unsigned long long* now, void* stream);

/// The words of a hand-off to the host's processor, in mapped memory. The host answers a changed `ring` by storing it in `done`.
struct HostBell {
    const uint8_t* home = nullptr;               // the experts' (KeptExperts::home)
    uint32_t ring = 0;
    uint32_t pairs = 0;                          // of the hand-off
    uint32_t apart[12] = {};                     // the card's words and the host's on their own cache lines
    uint32_t done = 0;
    uint32_t abort = 0;                          // not 0: the card waits for no answer
};
/// The rows' experts that the host computes. All but `rings` lie in mapped memory at one address for the host and the card.
struct HostShare {
    HostBell* bell = nullptr;
    float* x = nullptr;                          // [rows][hidden]
    int32_t* experts = nullptr;                  // [pairs]: a pair's expert, -1 when the card computes it
    float* y = nullptr;                          // [pairs][hidden]: the host's outputs
    uint32_t* rings = nullptr;                   // device [1]: the last ring
};
constexpr int kShareRows = 100;       // keep_experts' half-life where the host takes a share
constexpr float kShareGain = 1.0f;    // by how much a copied expert's score exceeds the one it replaces
/// keep_experts for rows x of `values` values in all, where only the experts whose score is worth a slot are copied. The host computes the
/// others, whose address is 0 as that of every expert without a copy (moe_plan leaves them out).
void share_experts(const int32_t* idx, int pairs, const float* x, int values, const KeptExperts& k, const ExpertCopies& c,
                   const HostShare& h, void* stream);
/// Waits for the host's outputs of the last share_experts and writes them to their pairs' rows of y [pairs][hidden].
void take_shared(const int32_t* idx, int pairs, const unsigned long long* blobs, const HostShare& h, float* y, int hidden, void* stream);

/// A decode window's experts on tensor cores (FP32 accumulation; kernels/cuda/expert_tile.cuh), hidden 2048 and width 512
/// (or 256 for tensor-parallel shards): the normed rows x [rows][hidden] (FP32), moe_plan's groups (expert_plan.hpp;
/// blobs: each expert's address), then h [entry][ff] (at xh_pos) and y [pair][hidden] (FP32, the pair p = t * n_used + k).
/// NVFP4 is W4A16 with f16 activations (x is written to xh [rows][hidden] as f16 at xt::xh_pos, or rounded to f16 on the
/// fly for the smallest discrete decode windows; moe_tile.cu) and an f16 h; MXFP8 is W8A16 with bf16 activations (x always
/// first written to xh as bf16 at xh_pos) and a bf16 h. A pair's sums are the same at any pair count, tile shape or company.
struct TilePlan {
    const unsigned long long* ptr = nullptr;
    const int32_t* start = nullptr;
    const int32_t* n_groups = nullptr;
    const int32_t* dst = nullptr;
    const int32_t* tok = nullptr;
    int pairs = 0;
    bool packed_xh = false;   ///< NVFP4 xh already holds the rounded input at xh_pos
    int max_group = 0;        ///< upper bound on entries per group (0: unknown; <= tile width skips tile search)
};
void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream);
void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream);


/// The peer tier's tile products: a layer whose layout is NVFP4 or MXFP8 (gate, up and down one type, the SwiGLU as the
/// layout names it) at a width the launcher is built for takes them in place of native_expert_grouped. The activations
/// come as rows_xh's f16 (NVFP4) or bf16 (MXFP8) rows at xt::xh_pos; an entry's bits are those of gate_up_tile /
/// down_tile on the same rows (expert_tile.cuh), whatever the card, the tile shape or the pairs beside it.
bool tile_layout_ok(const NativeExpertLayout& L);
/// Bytes of one activation row (rows_xh's) of n_embd values.
size_t tile_row_bytes(int64_t n_embd);
/// xh [rows][n_embd] from the FP32 rows x (null with rows 0: none), and in the same launch `n_words` 32-bit words from
/// `src` to `dst` (the plan block of a host-planned share; null with 0: none). Every pointer may be mapped host memory.
void rows_xh(const NativeExpertLayout& L, const float* x, int rows, uint16_t* xh, const void* src, void* dst, int n_words,
             void* stream);
/// gate_up_tile / down_tile for a layout `tile_layout_ok` accepts, on rows already in xh: h [entry][n_ff] then y
/// [pair][n_embd] (FP32, at the plan's dst). `n_expert` bounds the groups; p.pairs the entries (the grid's size: a plan
/// whose counts are read on the device may hold fewer).
void gate_up_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h, void* stream);
void down_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, void* stream);
/// Runs every tile shape the layout's launches can choose once over `p` (a plan holding no group), so a kernel is loaded
/// before the first window needs it.
void warm_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, uint16_t* xh, uint16_t* h, float* y, void* stream);

/// resid[t][c] (BF16) = resid[t][c] + sum_k wgt[t][k] y[t * n_used + k][c] + sigmoid(sgate[t * ld]) shared[t][c], in fp32,
/// rounded once.
void combine(uint16_t* resid, const float* y, const float* wgt, const float* sgate, int ld, const float* shared, int T, int n_used,
             int hidden, void* stream);

/// combine with y as FP16 (rows rounded to FP16 by the prompt path's down product).
void combine_f16(uint16_t* resid, const uint16_t* y, const float* wgt, const float* sgate, int ld, const float* shared, int T,
                 int n_used, int hidden, void* stream);

}  // namespace basalt::kernels::moe
