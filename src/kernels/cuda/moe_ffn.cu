// src/kernels/cuda/moe_ffn.cu - the routed-expert FFN steps of moe_ffn.hpp (the decode experts' products: moe_tile.cu).
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

namespace basalt::kernels::moe {
namespace {

constexpr int kMaxExperts = 512;       // top_k's shared probabilities
constexpr int kMaxUsed = 16;
constexpr int kCopyBlocks = 384, kCopyThreads = 256;   // copy_kernel: enough loads in flight to fill the bus

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// softmax and the n_used largest of a token's logits (a block of 256 threads per token)
__global__ void top_k_kernel(const float* __restrict__ logits, int ld, int n_expert, int n_used, int32_t* __restrict__ idx,
                             float* __restrict__ wgt) {
    __shared__ float p[kMaxExperts];
    __shared__ float red[32];
    __shared__ float top_v[kMaxUsed];
    __shared__ int top_i[kMaxUsed];
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const float* l = logits + (size_t) t * ld;
    float m = -INFINITY;
    for (int i = tid; i < n_expert; i += blockDim.x) m = fmaxf(m, l[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < nwarps; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float z = 0.0f;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        const float v = __expf(l[i] - m);
        p[i] = v;
        z += v;
    }
    z = warp_sum(z);
    if (lane == 0) red[warp] = z;
    __syncthreads();
    z = 0.0f;
    for (int w = 0; w < nwarps; ++w) z += red[w];
    __syncthreads();
    for (int i = tid; i < n_expert; i += blockDim.x) p[i] /= z;
    __syncthreads();
    if (tid < 32) {   // n_used rounds of arg-max over the warp's slice of the probabilities, ties to the lower expert
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            float bv = -1.0f;
            int bi = 0x7FFFFFFF;
            for (int i = lane; i < n_expert; i += 32)
                if (p[i] > bv) { bv = p[i]; bi = i; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            __syncwarp();
            if (lane == 0) { top_v[k] = bv; top_i[k] = bi; p[bi] = -2.0f; }
            sum += bv;
            __syncwarp();
        }
        if (lane == 0) {
            const float inv = 1.0f / fmaxf(sum, 6.103515625e-5f);
            for (int k = 0; k < n_used; ++k) {
                idx[(size_t) t * n_used + k] = top_i[k];
                wgt[(size_t) t * n_used + k] = top_v[k] * inv;
            }
        }
    }
}

// the pairs grouped by expert (one block: a prompt chunk's pairs are few)
__global__ void __launch_bounds__(1024) group_kernel(const int32_t* __restrict__ idx, int pairs, int n_used, int n_expert,
                                                     int32_t* __restrict__ bounds, int32_t* __restrict__ tok,
                                                     int32_t* __restrict__ dst, int32_t* __restrict__ exp) {
    __shared__ int32_t cnt[kMaxExperts], cur[kMaxExperts];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) atomicAdd(&cnt[idx[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int e = 0; e < n_expert; ++e) {
            bounds[e] = run;
            cur[e] = run;
            run += cnt[e];
        }
        bounds[n_expert] = run;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        const int e = idx[i], at = atomicAdd(&cur[e], 1);
        tok[at] = i / n_used;
        dst[at] = i;
        exp[at] = e;
    }
}

// The lowest `v` of the block's threads, the lowest thread's on a tie: its thread, or -1 when all are infinite.
__device__ __forceinline__ int block_lowest(float v, float* red, int* at) {
    int i = threadIdx.x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float u = __shfl_xor_sync(0xffffffffu, v, o);
        const int j = __shfl_xor_sync(0xffffffffu, i, o);
        if (u < v || (u == v && j < i)) {
            v = u;
            i = j;
        }
    }
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        red[warp] = v;
        at[warp] = i;
    }
    __syncthreads();
    v = red[0];
    i = at[0];
    for (int w = 1; w < (int) blockDim.x >> 5; ++w)
        if (red[w] < v) {
            v = red[w];
            i = at[w];
        }
    __syncthreads();
    return v < INFINITY ? i : -1;
}

// A block with a thread an expert. The chosen experts that are not on the card (misses) take the slots of the kept ones no row
// chose, the highest score that of the lowest, while it exceeds it by more than `gain`. What the kernel before writes (idx, x)
// is not __restrict__: such a load may be moved above the wait. With a bell, the misses left, their row x and a ring go to
// the host.
__global__ void __launch_bounds__(kMaxExperts) keep_kernel(const int32_t* idx, int pairs, KeptExperts k, float decay, float gain,
                                                           ExpertCopies c, const float* x, int values, HostShare h) {
    __shared__ int s_used[kMaxExperts], s_at[kMaxExperts / 32];
    __shared__ float s_score[kMaxExperts], s_red[kMaxExperts / 32];
    __shared__ unsigned long long s_blob[kMaxExperts];
    pdl_wait();
    const int e = threadIdx.x;
    s_used[e] = 0;
    __syncthreads();
    for (int i = e; i < pairs; i += blockDim.x) s_used[idx[i]] = 1;
    __syncthreads();
    const bool in = e < k.n_expert;
    const unsigned long long home = (unsigned long long) k.home + (size_t) e * k.blob, away = h.bell ? 0ull : home;
    s_blob[e] = in ? k.blobs[e] : away;
    const bool used = s_used[e] != 0, kept = s_blob[e] != away;
    const float score = in ? k.scores[e] * decay + (used ? 1.0f : 0.0f) : 0.0f;
    if (in) k.scores[e] = score;
    s_score[e] = score;
    const bool any = __syncthreads_or(used && !kept);
    float need = used && !kept ? -score : INFINITY, spare = kept && !used ? score : INFINITY;
    int n = 0;
    while (any) {
        const int to = block_lowest(need, s_red, s_at);
        const int from = to < 0 ? -1 : block_lowest(spare, s_red, s_at);
        if (from < 0 || !(s_score[to] - s_score[from] > gain)) break;
        if (e == from) {
            k.blobs[e] = away;
            spare = INFINITY;
        }
        if (e == to) {
            c.from[n] = home;
            c.to[n] = k.blobs[e] = s_blob[from];
            need = INFINITY;
        }
        ++n;
    }
    if (e == 0) {
        *c.n = n;
        *c.total += n;
    }
    if (!h.bell || !__syncthreads_or(need < INFINITY)) return;
    for (int i = e; i < pairs; i += blockDim.x) h.experts[i] = k.blobs[idx[i]] ? -1 : idx[i];
    for (int i = e; i < values; i += blockDim.x) h.x[i] = x[i];
    if (e == 0) h.bell->home = k.home, h.bell->pairs = (uint32_t) pairs;
    __threadfence_system();
    __syncthreads();
    if (e == 0) doorbell_store_release(&h.bell->ring, ++*h.rings);
}

// A block with a thread an expert. The rows' uses are summed in fixed point, so that the scores do not depend on their order.
__global__ void __launch_bounds__(kMaxExperts) load_kernel(const int32_t* idx, int rows, int used, int pass, int most, bool share,
                                                           float decay, KeptExperts k, ExpertCopies c, int32_t* left,
                                                           unsigned long long* now) {
    __shared__ uint32_t s_uses[kMaxExperts];
    __shared__ float s_score[kMaxExperts];
    __shared__ int s_side[kMaxExperts];   // 1: to bring to the card, -1: a slot to take
    __shared__ unsigned long long s_slot[kMaxExperts];
    pdl_wait();
    const int e = threadIdx.x;
    s_uses[e] = 0;
    s_side[e] = 0;
    __syncthreads();
    if (pass == 0)
        for (int i = e; i < rows * used; i += blockDim.x)
            atomicAdd(&s_uses[idx[i]], (uint32_t) (65536.0f * powf(decay, (float) (rows - 1 - i / used)) + 0.5f));
    __syncthreads();
    if (e >= k.n_expert) {
        __syncthreads();
        __syncthreads();
        return;
    }
    if (pass == 0) k.scores[e] = k.scores[e] * powf(decay, (float) rows) + (float) s_uses[e] / 65536.0f;
    const unsigned long long home = (unsigned long long) k.home + (size_t) e * k.blob, away = share ? 0ull : home;
    const bool need = pass == 0 ? s_uses[e] != 0 : left[e] != 0, kept = k.blobs[e] != away;
    const float score = s_score[e] = k.scores[e];
    const int side = s_side[e] = need && !kept ? 1 : kept && !need ? -1 : 0;
    __syncthreads();
    int rank = 0, wanted = 0, spare = 0;
    for (int i = 0; i < k.n_expert; ++i) {
        wanted += s_side[i] == 1;
        spare += s_side[i] == -1;
        rank += s_side[i] == side && (s_score[i] < score || (s_score[i] == score && i < e));
    }
    const int n = min(min(wanted, spare), pass == 0 ? k.n_expert : most);
    if (side == -1 && rank < n) {
        s_slot[rank] = k.blobs[e];
        k.blobs[e] = away;
    }
    __syncthreads();
    const bool load = side == 1 && rank < n, here = need && (kept || load);
    if (load) {
        c.from[rank] = home;
        c.to[rank] = k.blobs[e] = s_slot[rank];
    }
    now[e] = here ? k.blobs[e] : 0ull;
    left[e] = need && !here;
    if (e == 0) {
        *c.n = n;
        *c.total += n;
    }
}

// A block a pair.
__global__ void __launch_bounds__(256) take_kernel(const int32_t* idx, const unsigned long long* blobs, HostShare h, float* y, int hidden) {
    pdl_wait();
    const int p = blockIdx.x;
    if (blobs[idx[p]]) return;
    __shared__ bool ready;
    if (threadIdx.x == 0) ready = doorbell_spin(&h.bell->done, *h.rings, &h.bell->abort, 8);
    __syncthreads();
    if (!ready) return;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) y[(size_t) p * hidden + c] = __ldcv(h.y + (size_t) p * hidden + c);
}

// The copies in pieces of one load a thread, dealt out in turn over the grid whatever the copies' number.
__global__ void __launch_bounds__(kCopyThreads) copy_kernel(ExpertCopies c, int words) {
    pdl_wait();
    const int n = *c.n, pieces = (words + kCopyThreads - 1) / kCopyThreads;
    int at = blockIdx.x;   // the block's next piece, counted from copy i's first
    for (int i = 0; i < n; ++i) {
        const uint4* from = reinterpret_cast<const uint4*>(c.from[i]);
        uint4* to = reinterpret_cast<uint4*>(c.to[i]);
        for (; at < pieces; at += gridDim.x) {
            const int w = at * kCopyThreads + threadIdx.x;
            if (w < words) to[w] = from[w];
        }
        at -= pieces;
    }
}

// logits[t][r] = x_t . w_r for the router's rows: a warp a row, its weights in registers while it walks the tokens
template <int NC>
__global__ void __launch_bounds__(256) router_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int T, int rows,
                                                     float* __restrict__ logits, int ld) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    constexpr int K = NC * 256;
    float wr[NC * 8];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const uint4 u = reinterpret_cast<const uint4*>(w + (size_t) r * K)[i * 32 + lane];
        const uint32_t v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wr[8 * i + 2 * j] = __uint_as_float(v[j] << 16);
            wr[8 * i + 2 * j + 1] = __uint_as_float(v[j] & 0xFFFF0000u);
        }
    }
    pdl_wait();
    pdl_launch_dependents();
    // block row y takes tokens y, y + gridDim.y, ...: a token's sum is the same whatever the split
    for (int t = blockIdx.y; t < T; t += gridDim.y) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t) t * K) + (size_t) (i * 32 + lane) * 2;
            const float4 a = xp[0], b = xp[1];
            acc += wr[8 * i] * a.x + wr[8 * i + 1] * a.y + wr[8 * i + 2] * a.z + wr[8 * i + 3] * a.w;
            acc += wr[8 * i + 4] * b.x + wr[8 * i + 5] * b.y + wr[8 * i + 6] * b.z + wr[8 * i + 7] * b.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) logits[(size_t) t * ld + r] = acc;
    }
}

__device__ __forceinline__ float load_y(const float* y, size_t i) { return y[i]; }
__device__ __forceinline__ float load_y(const __half* y, size_t i) { return __half2float(y[i]); }

template <typename Y>
__global__ void combine_kernel(uint16_t* __restrict__ resid, const Y* __restrict__ y, const float* __restrict__ wgt,
                               const float* __restrict__ sgate, int ld, const float* __restrict__ shared, int n_used, int hidden) {
    const int t = blockIdx.x;
    const float sg = 1.0f / (1.0f + __expf(-sgate[(size_t) t * ld]));
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float routed = 0.0f;
        for (int k = 0; k < n_used; ++k) routed += wgt[(size_t) t * n_used + k] * load_y(y, ((size_t) t * n_used + k) * hidden + c);
        const size_t at = (size_t) t * hidden + c;
        const float r = __uint_as_float((uint32_t) resid[at] << 16);
        resid[at] = __bfloat16_as_ushort(__float2bfloat16_rn((r + routed) + sg * shared[at]));
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

size_t tail_offset(int hidden, int ff) {
    return 2 * (size_t) ff * (size_t) (hidden / 64) * 36 + (size_t) hidden * (size_t) (ff / 64) * 36;
}

size_t blob_bytes(int hidden, int ff) { return (tail_offset(hidden, ff) + 16 + 143) / 144 * 144; }

void router(const float* x, const uint16_t* w, int T, int hidden, int rows, float* logits, int ld, void* stream) {
    if (T <= 0) return;
    if (hidden != 2048 && hidden != 3072) {
        basalt::log::error("basalt", "moe router: hidden %d (the kernel is built for 2048 and 3072)", hidden);
        std::abort();
    }
    // a window's tokens over block rows of about four each, so many rows do not walk one block's tokens in turn; NC is the
    // hidden size in 256-value blocks
    const dim3 grid((unsigned) ((rows + 7) / 8), (unsigned) ((T + 3) / 4));
    if (hidden == 2048) launch_pdl(router_kernel<8>, grid, dim3(256), 0, (cudaStream_t) stream, x, w, T, rows, logits, ld);
    else launch_pdl(router_kernel<12>, grid, dim3(256), 0, (cudaStream_t) stream, x, w, T, rows, logits, ld);
    check("moe router");
}

void top_k(const float* logits, int ld, int T, int n_expert, int n_used, int32_t* idx, float* wgt, void* stream) {
    if (T <= 0) return;
    if (n_expert > kMaxExperts || n_used > kMaxUsed || n_used > n_expert) {
        basalt::log::error("basalt", "moe top_k: %d experts, %d used", n_expert, n_used);
        std::abort();
    }
    launch_pdl(top_k_kernel, dim3(T), dim3(256), 0, (cudaStream_t) stream, logits, ld, n_expert, n_used, idx, wgt);
    check("moe top_k");
}

void group(const int32_t* idx, int T, int n_used, int n_expert, int32_t* bounds, int32_t* tok, int32_t* dst, int32_t* exp, void* stream) {
    if (T <= 0) return;
    if (n_expert > kMaxExperts || (size_t) T * n_used > 32768) {
        basalt::log::error("basalt", "moe group: %d experts, %d pairs", n_expert, T * n_used);
        std::abort();
    }
    group_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(idx, T * n_used, n_used, n_expert, bounds, tok, dst, exp);
    check("moe group");
}

namespace {
void check_kept(const KeptExperts& k) {
    if (k.n_expert <= kMaxExperts && k.blob % sizeof(uint4) == 0) return;
    basalt::log::error("basalt", "moe keep_experts: %d experts of %zu bytes (at most %d, whole 16-byte words)", k.n_expert, k.blob,
                       kMaxExperts);
    std::abort();
}

void copy(const KeptExperts& k, const ExpertCopies& c, void* stream) {
    launch_pdl(copy_kernel, dim3(kCopyBlocks), dim3(kCopyThreads), 0, (cudaStream_t) stream, c, (int) (k.blob / sizeof(uint4)));
    check("moe keep_experts/copy");
    pdl_state().plain = pdl_state().on ? 1 : 0;
}

void keep(const int32_t* idx, int pairs, const KeptExperts& k, int rows, float gain, const ExpertCopies& c, const float* x, int hidden,
          const HostShare& h, void* stream) {
    if (pairs <= 0) return;
    check_kept(k);
    launch_pdl(keep_kernel, dim3(1), dim3(k.n_expert <= 256 ? 256 : kMaxExperts), 0, (cudaStream_t) stream, idx, pairs, k,
               exp2f(-1.0f / rows), gain, c, x, hidden, h);
    check("moe keep_experts");
    copy(k, c, stream);
}
}  // namespace

void load_experts(const int32_t* idx, int rows, int used, int pass, int most, bool share, const KeptExperts& k, const ExpertCopies& c,
                  int32_t* left, unsigned long long* now, void* stream) {
    if (rows <= 0) return;
    check_kept(k);
    launch_pdl(load_kernel, dim3(1), dim3(k.n_expert <= 256 ? 256 : kMaxExperts), 0, (cudaStream_t) stream, idx, rows, used, pass, most,
               share, exp2f(-1.0f / (share ? kShareRows : kKeepRows)), k, c, left, now);
    check("moe load_experts");
    copy(k, c, stream);
}

void keep_experts(const int32_t* idx, int pairs, const KeptExperts& k, const ExpertCopies& c, void* stream) {
    keep(idx, pairs, k, kKeepRows, -INFINITY, c, nullptr, 0, {}, stream);
}

void share_experts(const int32_t* idx, int pairs, const float* x, int hidden, const KeptExperts& k, const ExpertCopies& c,
                   const HostShare& h, void* stream) {
    keep(idx, pairs, k, kShareRows, kShareGain, c, x, hidden, h, stream);
}

void take_shared(const int32_t* idx, int pairs, const unsigned long long* blobs, const HostShare& h, float* y, int hidden, void* stream) {
    if (pairs <= 0) return;
    launch_pdl(take_kernel, dim3(pairs), dim3(256), 0, (cudaStream_t) stream, idx, blobs, h, y, hidden);
    check("moe take_shared");
}

void combine(uint16_t* resid, const float* y, const float* wgt, const float* sgate, int ld, const float* shared, int T, int n_used,
             int hidden, void* stream) {
    if (T <= 0) return;
    combine_kernel<float><<<T, 256, 0, (cudaStream_t) stream>>>(resid, y, wgt, sgate, ld, shared, n_used, hidden);
    check("moe combine");
}

void combine_f16(uint16_t* resid, const uint16_t* y, const float* wgt, const float* sgate, int ld, const float* shared, int T,
                 int n_used, int hidden, void* stream) {
    if (T <= 0) return;
    combine_kernel<__half><<<T, 256, 0, (cudaStream_t) stream>>>(resid, reinterpret_cast<const __half*>(y), wgt, sgate, ld, shared, n_used, hidden);
    check("moe combine");
}

}  // namespace basalt::kernels::moe
