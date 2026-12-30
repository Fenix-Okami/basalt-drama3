// src/dense/host_experts.cpp - see host_experts.hpp.
#include "host_experts.hpp"

#include "basalt/core/doorbell_nap.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <thread>
#include <vector>

namespace basalt::dense {
namespace cpu = kernels::cpu;

struct HostExperts::Impl {
    kernels::moe::HostShare share;
    cpu::NativeFmt fmt;
    size_t blob = 0;
    int used = 0;
    std::unique_ptr<cpu::ExpertPool> pool;
    std::vector<cpu::ExpertJobMulti> jobs;
    alignas(64) uint8_t act[cpu::kNativeActBytes];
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
        for (int p = 0; p < used; ++p) {
            if (share.experts[p] < 0) continue;
            cpu::ExpertJobMulti& job = jobs[(size_t) n++];
            job.blob = share.bell->home + (size_t) share.experts[p] * blob;
            job.nt = 1;
            job.nact[0] = act;
            job.out[0] = share.y + (size_t) p * (size_t) fmt.n_embd;
        }
        cpu::native_quant_act(fmt, share.x, act);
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

std::unique_ptr<HostExperts> HostExperts::make(const Geometry& g, std::string& err) {
    auto p = std::make_unique<Impl>();
    if (!cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, g.n_embd, g.moe_ff, p->fmt, err)) return nullptr;
    p->blob = kernels::moe::blob_bytes(g.n_embd, g.moe_ff);
    p->used = g.moe_used;
    const auto mapped = [](auto*& at, size_t n) {
        return cudaHostAlloc((void**) &at, n * sizeof(*at), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
    };
    kernels::moe::HostShare& h = p->share;
    if (!mapped(h.bell, 1) || !mapped(h.x, (size_t) g.n_embd) || !mapped(h.experts, (size_t) g.moe_used) ||
        !mapped(h.y, (size_t) g.moe_used * (size_t) g.n_embd) || cudaMalloc(&h.rings, sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(h.rings, 0, sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "cannot set up the experts' hand-off to the CPU";
        return nullptr;
    }
    *h.bell = {};
    p->jobs.resize((size_t) g.moe_used);
    p->pool = std::make_unique<cpu::ExpertPool>(cpu::start_pool_workers(0, false, cpu::PoolAffinity::All), cpu::PoolAffinity::All);
    p->server = std::thread([impl = p.get()] { impl->serve(); });
    basalt::log::info("basalt dense", "routed experts: the CPU computes those not worth a copy (%d pool workers)", p->pool->workers());
    return std::unique_ptr<HostExperts>(new HostExperts(std::move(p)));
}

const kernels::moe::HostShare& HostExperts::share() const { return impl_->share; }
void HostExperts::wake() { impl_->nap.wake(); }
uint64_t HostExperts::computed() const { return impl_->computed.load(std::memory_order_relaxed); }

}  // namespace basalt::dense
