// src/dense/host_experts.cpp - see host_experts.hpp.
#include "host_experts.hpp"

#include "basalt/core/doorbell_nap.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace basalt::dense {
namespace cpu = kernels::cpu;

struct HostExperts::Impl {
    kernels::moe::HostShare share;
    cpu::NativeFmt fmt;
    size_t blob = 0;
    int used = 0, rows = 0;
    std::unique_ptr<cpu::ExpertPool> pool;
    std::vector<cpu::ExpertJobMulti> jobs;
    struct alignas(64) Act { uint8_t bytes[cpu::kNativeActBytes]; };
    std::vector<Act> acts;      // [rows]
    std::vector<int> job_of;    // [experts]: an expert's job, -1 without one
    std::atomic<uint64_t> computed{0};
    core::DoorbellNap nap;
    std::thread server;

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(share.bell->abort).store(1, std::memory_order_release);
            nap.request_stop();
            server.join();
        }
        for (void* p : {(void*) share.bell, (void*) share.x, (void*) share.experts, (void*) share.y})
            if (p) cudaFreeHost(p);
        if (share.rings) cudaFree(share.rings);
    }

    void run() {
        int n = 0;
        int ready = -1;   // the last row with its activations
        const int pairs = std::min((int) share.bell->pairs, rows * used);
        for (int p = 0; p < pairs; ++p) {
            const int e = share.experts[p], row = p / used;
            if (e < 0) continue;
            if (row != ready) cpu::native_quant_act(fmt, share.x + (size_t) row * (size_t) fmt.n_embd, acts[(size_t) row].bytes);
            ready = row;
            int& at = job_of[(size_t) e];
            if (at < 0) {
                at = n++;
                jobs[(size_t) at].blob = share.bell->home + (size_t) e * blob;
                jobs[(size_t) at].nt = 0;
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) at];
            job.nact[job.nt] = acts[(size_t) row].bytes;
            job.out[job.nt++] = share.y + (size_t) p * (size_t) fmt.n_embd;
        }
        for (int p = 0; p < pairs; ++p)
            if (share.experts[p] >= 0) job_of[(size_t) share.experts[p]] = -1;
        pool->run_split_multi_native(fmt, jobs.data(), n, true);
        computed.fetch_add((uint64_t) n, std::memory_order_relaxed);
    }

    void serve() {
        std::atomic_ref<uint32_t> ring(share.bell->ring), done(share.bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t answered = 0, seen = nap.wakes_relaxed(), spins = 0;
        while (!nap.stopped()) {
            if (const uint32_t r = ring.load(std::memory_order_acquire); r != answered) {
                run();
                done.store(answered = r, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            platform::cpu_relax();
            if ((++spins & 63u) == 0)
                nap.wait_idle(seen, busy, std::chrono::steady_clock::now(), [&] { return ring.load(std::memory_order_acquire) != answered; });
        }
    }
};

HostExperts::HostExperts(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
HostExperts::~HostExperts() = default;

std::unique_ptr<HostExperts> HostExperts::make(const Geometry& g, int rows, std::string& err) {
    auto p = std::make_unique<Impl>();
    if (!cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, g.n_embd, g.moe_ff, p->fmt, err)) return nullptr;
    p->blob = kernels::moe::blob_bytes(g.n_embd, g.moe_ff);
    p->used = g.moe_used;
    p->rows = rows;
    p->acts.resize((size_t) rows);
    p->job_of.assign((size_t) g.moe_experts, -1);
    const size_t pairs = (size_t) rows * (size_t) g.moe_used;
    const auto mapped = [](auto*& at, size_t n) {
        return cudaHostAlloc((void**) &at, n * sizeof(*at), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
    };
    kernels::moe::HostShare& h = p->share;
    if (!mapped(h.bell, 1) || !mapped(h.x, (size_t) rows * (size_t) g.n_embd) || !mapped(h.experts, pairs) ||
        !mapped(h.y, pairs * (size_t) g.n_embd) || cudaMalloc(&h.rings, sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(h.rings, 0, sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "cannot set up the experts' hand-off to the CPU";
        return nullptr;
    }
    *h.bell = {};
    p->jobs.resize(pairs);
    p->pool = std::make_unique<cpu::ExpertPool>(cpu::start_pool_workers(0, false, cpu::PoolAffinity::All), cpu::PoolAffinity::All);
    p->server = std::thread([impl = p.get()] { impl->serve(); });
    basalt::log::info("basalt dense", "routed experts: the CPU computes those not worth a copy (%d pool workers)", p->pool->workers());
    return std::unique_ptr<HostExperts>(new HostExperts(std::move(p)));
}

const kernels::moe::HostShare& HostExperts::share() const { return impl_->share; }
void HostExperts::wake() { impl_->nap.wake(); }
uint64_t HostExperts::computed() const { return impl_->computed.load(std::memory_order_relaxed); }

}  // namespace basalt::dense
