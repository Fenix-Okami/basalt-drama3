// Drama 3's codebook tower: the 13 layers that draw codes 1 to 9 of a frame, as one recorded CUDA graph.
#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/models/qwen35/drama3.h"

#include <cstdint>
#include <memory>

namespace basalt::models::qwen35 {

/// Throws std::runtime_error. Use the tower on the CUDA device it was recorded on.
class CodebookTower {
public:
    explicit CodebookTower(const Drama3TowerSpec& spec);
    /// Replay on `stream` and wait for the frame.
    void step(int32_t* frame, cudaStream_t stream);

private:
    struct Free { void operator()(void* p) const { cudaFree(p); } };
    struct FreeHost { void operator()(void* p) const { cudaFreeHost(p); } };
    void record(const Drama3TowerSpec& spec, cudaStream_t stream);
    std::unique_ptr<void, Free> scratch_;
    std::unique_ptr<int32_t, FreeHost> frame_;
    core::CapturedGraph graph_;
};

}  // namespace basalt::models::qwen35
