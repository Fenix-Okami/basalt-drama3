#pragma once

#include <cstdint>
#include <string>
#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::qwen35 {

constexpr uint64_t kStartMargin = 512ull << 20;

/// Keep only whole layers on the device, counting the allocator's last partial page.
constexpr int resident_expert_layers(int layers, uint64_t bytes, uint64_t free, uint64_t keep) {
    if (!bytes || free <= keep) return 0;
    while (layers > 0 && core::cuda_malloc_bytes(bytes * (uint64_t) layers) > free - keep) --layers;
    return layers;
}

/// The experts of `blob` bytes that each of `layers` layers can keep on the device, of its `experts`.
constexpr int kept_experts(int layers, int experts, uint64_t blob, uint64_t free, uint64_t keep) {
    if (!blob || free <= keep) return 0;
    while (experts > 0 && core::cuda_malloc_bytes(blob * (uint64_t) layers * (uint64_t) experts) > free - keep) --experts;
    return experts;
}

inline std::string session_refusal(int sessions, int64_t context, uint64_t need, uint64_t reserve, uint64_t free) {
    constexpr uint64_t margin = kStartMargin;
    const uint64_t total = need + reserve + margin;
    if (total <= free) return {};
    const auto mib = [](uint64_t n) { return std::to_string((n + (1ull << 20) - 1) >> 20); };
    return "qwen35: " + std::to_string(sessions) + " slot(s) at context " + std::to_string(context) +
           " need " + mib(need) + " MiB plus " + mib(reserve) + " MiB reserve and " + mib(margin) +
           " MiB startup margin (" + mib(total - free) + " MiB short). Free VRAM or lower --max-context" +
           (sessions > 1 ? " or --max-running" : "");
}

}  // namespace basalt::models::qwen35
