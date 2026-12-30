// src/dense/host_experts.hpp - the CPU's share of a decode window's routed experts.
#pragma once

#include "basalt/dense/model.hpp"
#include "basalt/kernels/moe_ffn.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::dense {

/// A thread that answers kernels::moe::share_experts: the expert pool computes the experts it names from their home in RAM.
class HostExperts {
public:
    static std::unique_ptr<HostExperts> make(const Geometry& g, int rows, std::string& err);
    /// The card has finished every graph with the share in it.
    ~HostExperts();
    HostExperts(const HostExperts&) = delete;
    HostExperts& operator=(const HostExperts&) = delete;

    const kernels::moe::HostShare& share() const;
    /// Before windows are launched: an idle thread naps.
    void wake();
    /// The experts computed so far.
    uint64_t computed() const;

private:
    struct Impl;
    explicit HostExperts(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::dense
