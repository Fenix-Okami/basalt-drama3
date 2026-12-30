// Drama 3's codebook tower on one card. The layer kernels are adapted from drama-rs (kernels/drama.cu, Apache License
// 2.0, see THIRD_PARTY_LICENSES). Changed here: separate gate and up weights, Fish's cache layout, heads cut to the
// codes the codec holds, and Fish's reference sampling.
//
// Weights are INT8 with one FP16 scale per 128 inputs, activations are FP32. One warp computes one row's dot product.
#include "models/qwen35/drama3_tower.hpp"

#include "basalt/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::models::qwen35 {
namespace {

using kernels::bf16_from_f32;
using kernels::f32_from_bf16;

constexpr int kDim = 2048, kFfn = 6144, kHeads = 16, kKvHeads = 2, kHead = 256, kRotary = 64;
constexpr int kQkv = (2 * kHeads + 2 * kKvHeads) * kHead;   // rows are [query | gate | key | value]
constexpr int kLayers = DRAMA3_TOWER_LAYERS, kShared = DRAMA3_TOWER_SHARED;
constexpr int kCodebook = 4096, kCodebooks = 10, kResidual = 1024;   // the codec holds 1024 codes past codebook 0
constexpr int kMain = kCodebook + 1, kWindow = DRAMA3_TOWER_WINDOW;
constexpr int kEos = 248046, kSemantic = 248099;
constexpr int kFrame = 1 + kCodebooks, kStatus = kFrame;   // the frame, then a flag for non-finite logits
constexpr float kEps = 1e-6f, kMainCutoff = 1e-3f;

#define DEV __device__ __forceinline__

DEV float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
DEV float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Reduce over the block, up to 32 warps. Every thread gets the result.
DEV float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    return warp_sum(lane < warps ? red[lane] : 0.f);
}
DEV float block_max(float v, float* red) {
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    return warp_max(lane < warps ? red[lane] : -INFINITY);
}
DEV float silu(float x) { return x / (1.f + expf(-x)); }
DEV float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
DEV float bf_lo(int v) { return __int_as_float(v << 16); }
DEV float bf_hi(int v) { return __int_as_float(v & 0xffff0000); }
DEV int pick(const int4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }
DEV bool semantic(int id) { return id >= kSemantic && id < kSemantic + kCodebook; }

template<int K> DEV float dot(const Drama3Q8& w, int row, const float4* x, int lane) {
    constexpr int kChunks = K / 16, kPerLane = (kChunks + 31) / 32;
    const int4* codes = reinterpret_cast<const int4*>(w.codes + (size_t) row * K);
    const __half* scales = reinterpret_cast<const __half*>(w.scales) + (size_t) row * (K / 128);
    int4 v[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i)
        if (lane + 32 * i < kChunks) v[i] = __ldg(codes + lane + 32 * i);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int c = lane + 32 * i;
        if (c >= kChunks) continue;
        float d = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = (k + (lane >> 1)) & 3;   // keeps the shared-memory reads free of bank conflicts
            const int q = pick(v[i], j);
            const float4 f = x[c * 4 + j];
            d += (float) (int8_t) q * f.x + (float) (int8_t) (q >> 8) * f.y + (float) (int8_t) (q >> 16) * f.z +
                 (float) (int8_t) (q >> 24) * f.w;
        }
        sum += d * __half2float(scales[c >> 3]);
    }
    return warp_sum(sum);
}

// Copy x to shared memory, normalized first when there is a norm.
template<int K> DEV void stage(const float* x, const float* norm, float4* out) {
    __shared__ float red[32];
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* n4 = reinterpret_cast<const float4*>(norm);
    float inv = 1.f;
    if (norm) {
        float ss = 0.f;
        for (int i = threadIdx.x; i < K / 4; i += blockDim.x) {
            const float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        inv = rsqrtf(block_sum(ss, red) / K + kEps);
    }
    for (int i = threadIdx.x; i < K / 4; i += blockDim.x) {
        const float4 v = x4[i];
        const float4 n = norm ? n4[i] : make_float4(1.f, 1.f, 1.f, 1.f);
        out[i] = make_float4(v.x * inv * n.x, v.y * inv * n.y, v.z * inv * n.z, v.w * inv * n.w);
    }
    __syncthreads();
}

// The next product's weights, read into L2 by the blocks that are done with their own rows.
struct Ahead {
    const char* at = nullptr;
    size_t bytes = 0;
};
DEV void prefetch(const Ahead& next) {
    if (!next.at) return;
    const size_t per = ((next.bytes + gridDim.x - 1) / gridDim.x + 127) & ~(size_t) 127;
    const size_t first = blockIdx.x * per, end = min(next.bytes, first + per);
    for (size_t o = first + threadIdx.x * 128; o < end; o += (size_t) blockDim.x * 128)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(next.at + o));
}

constexpr int kGemvWarps = 8, kWarpRows = 2;
constexpr int gemv_blocks(int rows) { return (rows + kGemvWarps * kWarpRows - 1) / (kGemvWarps * kWarpRows); }

// y[n] = w[n] . norm(x) + add[n]
template<int K>
__global__ void __launch_bounds__(kGemvWarps * 32) gemv_kernel(Drama3Q8 w, const float* x, const float* norm,
                                                              const float* add, float* y, int rows, Ahead next) {
    __shared__ float4 xs[K / 4];
    stage<K>(x, norm, xs);
    const int lane = threadIdx.x & 31, first = (blockIdx.x * kGemvWarps + (threadIdx.x >> 5)) * kWarpRows;
#pragma unroll
    for (int r = 0; r < kWarpRows; ++r) {
        const int row = first + r;
        if (row >= rows) break;
        const float d = dot<K>(w, row, xs, lane);
        if (lane == 0) y[row] = d + (add ? add[row] : 0.f);
    }
    prefetch(next);
}

// y[n] = silu(gate[n] . norm(x)) * (up[n] . norm(x))
__global__ void __launch_bounds__(kGemvWarps * 32) swiglu_kernel(Drama3Q8 gate, Drama3Q8 up, const float* x,
                                                                 const float* norm, float* y, Ahead next) {
    __shared__ float4 xs[kDim / 4];
    stage<kDim>(x, norm, xs);
    const int lane = threadIdx.x & 31, first = (blockIdx.x * kGemvWarps + (threadIdx.x >> 5)) * kWarpRows;
#pragma unroll
    for (int r = 0; r < kWarpRows; ++r) {
        const float g = dot<kDim>(gate, first + r, xs, lane), u = dot<kDim>(up, first + r, xs, lane);
        if (lane == 0) y[first + r] = silu(g) * u;
    }
    prefetch(next);
}

// A layer's input, [norm(code embedding) | norm(hidden)]. The first layer adds the previous frame's codes that the
// backbone did not see. `previous_norm` is the output norm of the layer before.
__global__ void __launch_bounds__(256) join_kernel(Drama3TowerLayer layer, const float* hidden,
                                                   const float* previous_norm, const int* frame, int column,
                                                   const int* previous, const uint16_t* codebooks, float* y) {
    constexpr int kPer = kDim / 256;
    __shared__ float red[32];
    const bool speech = semantic(frame[0]), feedback = previous && semantic(previous[0]);
    const int code = min(max(frame[column], 0), kCodebook - 1);
    float e[kPer], h[kPer], se = 0.f, sh = 0.f;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = threadIdx.x + k * 256;
        float v = speech ? f32_from_bf16(layer.embedding[(size_t) code * kDim + i]) : 0.f;
        if (feedback) {
            for (int c = 2; c < kCodebooks; ++c) {
                const int at = min(max(previous[1 + c], 0), kCodebook - 1);
                v += f32_from_bf16(codebooks[((size_t) c * kCodebook + at) * kDim + i]);
            }
        }
        e[k] = v;
        h[k] = hidden[i];
        se += v * v;
        sh += h[k] * h[k];
    }
    if (previous_norm) {
        const float inv = rsqrtf(block_sum(sh, red) / kDim + kEps);
        sh = 0.f;
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            h[k] *= inv * previous_norm[threadIdx.x + k * 256];
            sh += h[k] * h[k];
        }
    }
    const float ie = rsqrtf(block_sum(se, red) / kDim + kEps), ih = rsqrtf(block_sum(sh, red) / kDim + kEps);
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = threadIdx.x + k * 256;
        y[i] = e[k] * ie * layer.embedding_norm[i];
        y[kDim + i] = h[k] * ih * layer.hidden_norm[i];
    }
}

// Block h < kHeads normalizes and rotates query head h. The others write one key and value head to the cache,
// [heads, capacity, kHead] as in Fish's tower.
__global__ void rotate_kernel(const float* qkv, const float* query_norm, const float* key_norm,
                              const float* frequencies, const int* position, float* query, uint16_t* keys,
                              uint16_t* values, int capacity) {
    __shared__ float buf[kHead], red[32];
    const int h = blockIdx.x, t = threadIdx.x, kv = h - kHeads;
    const float* src = h < kHeads ? qkv + h * kHead : qkv + (2 * kHeads + kv) * kHead;
    float v = src[t];
    v *= rsqrtf(block_sum(v * v, red) / kHead + kEps) * (h < kHeads ? query_norm[t] : key_norm[t]);
    buf[t] = v;
    __syncthreads();
    if (t < kRotary) {
        float s, c;
        sincosf((float) *position * frequencies[t >> 1], &s, &c);
        v = (t & 1) ? buf[t] * c + buf[t - 1] * s : buf[t] * c - buf[t + 1] * s;
    }
    if (h < kHeads) {
        query[h * kHead + t] = v;
    } else {
        const size_t at = ((size_t) kv * capacity + *position) * kHead + t;
        keys[at] = bf16_from_f32(v);
        values[at] = bf16_from_f32(src[kKvHeads * kHead + t]);
    }
}

// Softmax attention over the cache, split by keys: every block and every warp in it keeps a running maximum, sum and
// weighted value, merged at the end.
constexpr int kAttnWarps = 4, kAttnSplits = 16, kPart = kHead + 2;

__global__ void __launch_bounds__(kAttnWarps * 32) attend_kernel(const float* query, const uint16_t* keys,
                                                                 const uint16_t* values, const int* position,
                                                                 int capacity, float* parts) {
    __shared__ float tops[kAttnWarps], sums[kAttnWarps], rows[kAttnWarps][kHead];
    const int h = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int count = *position + 1, chunk = (count + kAttnSplits - 1) / kAttnSplits;
    const int first = blockIdx.y * chunk, end = min(count, first + chunk);
    const size_t base = (size_t) (h / (kHeads / kKvHeads)) * capacity;
    float q[8], acc[8], top = -INFINITY, sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = query[h * kHead + lane * 8 + i] * (1.f / 16.f), acc[i] = 0.f;
    for (int j = first + warp; j < end; j += kAttnWarps) {
        const size_t at = (base + j) * kHead + lane * 8;
        const int4 k = *reinterpret_cast<const int4*>(keys + at), v = *reinterpret_cast<const int4*>(values + at);
        const float s = warp_sum(q[0] * bf_lo(k.x) + q[1] * bf_hi(k.x) + q[2] * bf_lo(k.y) + q[3] * bf_hi(k.y) +
                                 q[4] * bf_lo(k.z) + q[5] * bf_hi(k.z) + q[6] * bf_lo(k.w) + q[7] * bf_hi(k.w));
        const float next = fmaxf(top, s), keep = expf(top - next), p = expf(s - next);
        const float f[8] = {bf_lo(v.x), bf_hi(v.x), bf_lo(v.y), bf_hi(v.y),
                            bf_lo(v.z), bf_hi(v.z), bf_lo(v.w), bf_hi(v.w)};
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * keep + p * f[i];
        sum = sum * keep + p;
        top = next;
    }
    if (lane == 0) tops[warp] = top, sums[warp] = sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) rows[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    float all = -INFINITY, total = 0.f;
    for (int w = 0; w < kAttnWarps; ++w) all = fmaxf(all, tops[w]);
    float share[kAttnWarps];
    for (int w = 0; w < kAttnWarps; ++w) {
        share[w] = tops[w] == -INFINITY ? 0.f : expf(tops[w] - all);
        total += sums[w] * share[w];
    }
    float* part = parts + (h * kAttnSplits + blockIdx.y) * kPart;
    if (threadIdx.x == 0) part[0] = all, part[1] = total;
    for (int d = threadIdx.x; d < kHead; d += blockDim.x) {
        float o = 0.f;
        for (int w = 0; w < kAttnWarps; ++w) o += rows[w][d] * share[w];
        part[2 + d] = o;
    }
}

__global__ void merge_kernel(const float* parts, const float* gate, float* y) {
    const int h = blockIdx.x, d = threadIdx.x;
    const float* part = parts + h * kAttnSplits * kPart;
    float all = -INFINITY, total = 0.f, o = 0.f;
    for (int s = 0; s < kAttnSplits; ++s) all = fmaxf(all, part[s * kPart]);
    for (int s = 0; s < kAttnSplits; ++s) {
        const float top = part[s * kPart];
        if (top == -INFINITY) continue;
        const float share = expf(top - all);
        total += part[s * kPart + 1] * share;
        o += part[s * kPart + 2 + d] * share;
    }
    y[h * kHead + d] = o / total * sigmoid(gate[h * kHead + d]);
}

constexpr int kDrawThreads = 1024;

// The index of the block's largest key, the lowest one on a tie, or -1 when every key is -inf.
DEV int block_argmax(float key, int index, float* red) {
    const float top = block_max(key, red);
    return top == -INFINITY ? -1 : -(int) block_max(key == top ? (float) -index : -INFINITY, red);
}

// Fish's reference sampling at temperature 1 without top-k and top-p. A draw is the argmax of p / e with exponential
// noise e. The main token keeps candidates of at least kMainCutoff. A draw that repeats one of the last kWindow main
// tokens, EOS included, becomes the most probable candidate.
__global__ void main_kernel(const float* logits, const float* noise, const int* window, int* frame) {
    __shared__ float red[32];
    constexpr int kPer = (kMain + kDrawThreads - 1) / kDrawThreads;
    float l[kPer], top = -INFINITY, bad = 0.f;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = threadIdx.x + k * kDrawThreads;
        l[k] = i < kMain ? logits[i] : -INFINITY;
        if (i < kMain && !isfinite(l[k])) bad = 1.f;
        top = fmaxf(top, l[k]);
    }
    top = block_max(top, red);
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < kPer; ++k) sum += expf(l[k] - top);
    sum = block_sum(sum, red);
    float key = -INFINITY;
    int index = 0, greedy = kMain;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = threadIdx.x + k * kDrawThreads;
        if (i >= kMain) continue;
        if (l[k] == top) greedy = min(greedy, i);
        const float drawn = l[k] - logf(noise[i]);
        if (expf(l[k] - top) >= kMainCutoff * sum && drawn > key) key = drawn, index = i;
    }
    const int most = -(int) block_max((float) -greedy, red);
    int first = block_argmax(key, index, red);
    bad = block_max(bad, red);
    if (threadIdx.x) return;
    if (first < 0) first = most;
    const auto id = [](int i) { return i ? kSemantic + i - 1 : kEos; };
    for (int k = 0; k < kWindow; ++k)
        if (window[k] == id(first)) { first = most; break; }
    frame[0] = id(first);
    frame[1] = max(first - 1, 0);
    frame[kStatus] = bad > 0.f;
}

__global__ void code_kernel(const float* logits, const float* noise, int* frame, int column) {
    __shared__ float red[32];
    const float l = logits[threadIdx.x];
    const int index = block_argmax(l - logf(noise[threadIdx.x]), threadIdx.x, red);
    const float bad = block_max(isfinite(l) ? 0.f : 1.f, red);
    if (threadIdx.x) return;
    frame[column] = max(index, 0);
    if (bad > 0.f) frame[kStatus] = 1;
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("Drama 3 codebook tower: ") + what + ": " + cudaGetErrorString(e));
}

struct Stream {
    cudaStream_t s = nullptr;
    Stream() { check(cudaStreamCreate(&s), "cudaStreamCreate"); }
    ~Stream() { cudaStreamDestroy(s); }
};

// One step's working rows.
struct Scratch {
    float joined[2 * kDim], mixed[kDim], qkv[kQkv], query[kHeads * kHead], parts[kHeads * kAttnSplits * kPart];
    float attended[kHeads * kHead], residual[kDim], ffn[kFfn], hidden[kDim], logits[kResidual];
    int frame[kFrame + 1];
};
static_assert(offsetof(Scratch, frame) % 16 == 0);

}  // namespace

CodebookTower::CodebookTower(const Drama3TowerSpec& spec) {
    void* p = nullptr;
    check(cudaMalloc(&p, sizeof(Scratch)), "cudaMalloc");
    scratch_.reset(p);
    check(cudaHostAlloc(&p, (kFrame + 1) * sizeof(int32_t), cudaHostAllocDefault), "cudaHostAlloc");
    frame_.reset(static_cast<int32_t*>(p));
    const Stream stream;
    std::string err;
    if (!graph_.begin(stream.s, err)) throw std::runtime_error(err);
    record(spec, stream.s);
    const cudaError_t launched = cudaGetLastError();
    const bool ended = graph_.end(stream.s, err);
    check(launched, "launch");
    if (!ended) throw std::runtime_error(err);
}

void CodebookTower::record(const Drama3TowerSpec& spec, cudaStream_t stream) {
    Scratch* const s = static_cast<Scratch*>(scratch_.get());
    const int* const position = spec.state;
    const int* const previous = position + 1;
    const int* const window = previous + kFrame;
    const auto ahead = [](const Drama3Q8& w, int rows, int inputs) {
        return Ahead{reinterpret_cast<const char*>(w.codes), (size_t) rows * inputs};
    };
    const auto gemv = [&](auto inputs, const Drama3Q8& w, const float* x, const float* norm, const float* add, float* y,
                          int rows, Ahead next) {
        gemv_kernel<decltype(inputs)::value><<<gemv_blocks(rows), kGemvWarps * 32, 0, stream>>>(w, x, norm, add, y, rows, next);
    };
    const std::integral_constant<int, kDim> dim;
    const std::integral_constant<int, 2 * kDim> twice;
    const std::integral_constant<int, kFfn> ffn;
    static_assert(kHeads * kHead == 2 * kDim);

    main_kernel<<<1, kDrawThreads, 0, stream>>>(spec.scores, spec.noise, window, s->frame);
    const float* noise = spec.noise + kMain;
    for (int i = 0; i < kLayers; ++i) {
        const Drama3TowerLayer& l = spec.layers[i];
        const int head = i - kShared;   // the last layers each draw one code, from the code before it
        join_kernel<<<1, 256, 0, stream>>>(l, i ? s->hidden : spec.hidden, i ? spec.layers[i - 1].output_norm : nullptr,
                                           s->frame, head < 0 ? 1 : 1 + head, i ? nullptr : previous, spec.codebooks,
                                           s->joined);
        gemv(twice, l.join, s->joined, nullptr, nullptr, s->mixed, kDim, ahead(l.qkv, kQkv, kDim));
        gemv(dim, l.qkv, s->mixed, l.attention_norm, nullptr, s->qkv, kQkv, ahead(l.out, kDim, 2 * kDim));
        rotate_kernel<<<kHeads + kKvHeads, kHead, 0, stream>>>(s->qkv, l.query_norm, l.key_norm, spec.frequencies, position,
                                                              s->query, l.keys, l.values, spec.capacity);
        attend_kernel<<<dim3(kHeads, kAttnSplits), kAttnWarps * 32, 0, stream>>>(s->query, l.keys, l.values, position,
                                                                                 spec.capacity, s->parts);
        merge_kernel<<<kHeads, kHead, 0, stream>>>(s->parts, s->qkv + kHeads * kHead, s->attended);
        gemv(twice, l.out, s->attended, nullptr, s->mixed, s->residual, kDim, ahead(l.gate, kFfn, kDim));
        swiglu_kernel<<<gemv_blocks(kFfn), kGemvWarps * 32, 0, stream>>>(l.gate, l.up, s->residual, l.ffn_norm, s->ffn,
                                                                         ahead(l.down, kDim, kFfn));
        const Ahead next = head >= 0 ? ahead(l.head, kResidual, kDim)
                                     : ahead(spec.layers[i + 1].join, kDim, 2 * kDim);
        gemv(ffn, l.down, s->ffn, nullptr, s->residual, s->hidden, kDim, next);
        if (head < 0) continue;
        gemv(dim, l.head, s->hidden, l.output_norm, nullptr, s->logits, kResidual,
             i + 1 < kLayers ? ahead(spec.layers[i + 1].join, kDim, 2 * kDim) : Ahead{});
        code_kernel<<<1, kDrawThreads, 0, stream>>>(s->logits, noise, s->frame, 2 + head);
        noise += kResidual;
    }
    static_assert(kResidual == kDrawThreads && DRAMA3_TOWER_NOISE == kMain + (kLayers - kShared) * kResidual);
    check(cudaMemcpyAsync(frame_.get(), s->frame, sizeof s->frame, cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync");
}

void CodebookTower::step(int32_t* frame, cudaStream_t stream) {
    std::string err;
    if (!graph_.launch(stream, err)) throw std::runtime_error(err);
    if (!graph_.wait_ms(60000)) throw std::runtime_error("the codebook tower did not finish");
    if (frame_.get()[kStatus]) throw std::runtime_error("non-finite logits during audio decoding");
    std::copy_n(frame_.get(), kFrame, frame);
}

}  // namespace basalt::models::qwen35
