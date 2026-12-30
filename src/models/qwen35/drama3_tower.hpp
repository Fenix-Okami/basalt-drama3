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
    CodebookTower(const Drama3TowerSpec& spec, int lines);
    /// Replay on `stream` for n sequences and wait for their frames.
    void step(int n, int32_t* frames, cudaStream_t stream);

private:
    struct Free { void operator()(void* p) const { cudaFree(p); } };
    struct FreeHost { void operator()(void* p) const { cudaFreeHost(p); } };
    template<int B> void record(const Drama3TowerSpec& spec, cudaStream_t stream);
    std::unique_ptr<void, Free> scratch_;
    std::unique_ptr<int32_t, FreeHost> frame_;
    int lines_;
    core::CapturedGraph graphs_[4];   // for 1, 2, 4 and 8 sequences
};

}  // namespace basalt::models::qwen35
