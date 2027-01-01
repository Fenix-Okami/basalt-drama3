// Compare a whole sequence of token IDs with an embedded prefix and cached feedback steps.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen35/drama3.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
// Fish's single-speaker "Hello." prompt, each segment tokenized separately.
constexpr int32_t ids[] = {248045, 8678, 198, 13761, 279, 3766, 1414, 310, 8540, 248046, 198,
                           248045, 846, 198, 248083, 21251, 13, 248046, 198, 248045, 74455, 198, 248081};
constexpr int n = (int) std::size(ids), width = 2048;
constexpr int turns = 25;   // of the prompt repeated: more rows than one call runs together

void check(int status) {
    if (status != 0) throw std::runtime_error(drama3_error());
}

void gpu(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// Inputs and outputs are ordered only by the caller's stream. The cached steps have no host wait. The second pass
// starts from the prompt's kept state, after rows that overwrote the cells behind it.
void cuda_rows(Drama3Session* h, const std::vector<float>& rows, const std::vector<float>& hidden,
               const std::array<float, 4097>& logits, bool use_default) {
    struct Buffers {
        cudaStream_t stream = nullptr;
        float* p = nullptr;
        ~Buffers() {
            if (p) cudaFree(p);
            if (stream) cudaStreamDestroy(stream);
        }
    } b;
    if (!use_default) gpu(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));
    const auto stream = b.stream;
    const auto bytes = rows.size() * sizeof(float);
    gpu(cudaMalloc(&b.p, 2 * bytes + sizeof logits));
    auto* out = b.p + rows.size();
    auto* scores = out + hidden.size();
    if (!drama3_prefill_embeddings_cuda(h, rows.data(), 1, out, scores, stream))
        throw std::runtime_error("accepted a host embedding as a CUDA buffer");
    gpu(cudaMemcpyAsync(b.p, rows.data(), bytes, cudaMemcpyHostToDevice, stream));
    const int prefix = use_default ? n : n - 5;
    check(drama3_prefill_embeddings_cuda(h, b.p, prefix, out, scores, stream));
    for (int i = prefix; i < n; ++i)
        check(drama3_step_cuda(h, b.p + i * width, 1, out + i * width, scores, stream));
    std::vector<float> cached(hidden.size());
    std::array<float, 4097> actual{};
    const auto compare = [&](const char* what) {
        gpu(cudaMemcpyAsync(cached.data(), out, bytes, cudaMemcpyDeviceToHost, stream));
        gpu(cudaMemcpyAsync(actual.data(), scores, sizeof actual, cudaMemcpyDeviceToHost, stream));
        gpu(cudaStreamSynchronize(stream));
        if (hidden != cached || logits != actual) throw std::runtime_error(what);
    };
    compare("CUDA feedback differs from the token prompt");
    if (use_default) return;
    check(drama3_prefill_embeddings_cuda(h, b.p, prefix, out, scores, stream));
    check(drama3_keep(h));
    for (int pass = 0; pass < 2; ++pass) {
        check(drama3_step_cuda(h, b.p, n - prefix, out + prefix * width, scores, stream));   // other rows
        check(drama3_rewind(h));
        check(drama3_step_cuda(h, b.p + prefix * width, n - prefix, out + prefix * width, scores, stream));
        compare("rows after a rewind differ from the token prompt");
        check(drama3_rewind(h));
    }
}

// Three lines at different rows, continued together. The last one starts over after the first step.
void together(Drama3Session* h, const std::vector<float>& rows, const std::vector<float>& hidden,
              const std::array<float, 4097>& logits) {
    constexpr int lines = 3;
    struct Buffer {
        float* p = nullptr;
        ~Buffer() { if (p) cudaFree(p); }
    } b;
    const size_t scored = logits.size();
    gpu(cudaMalloc(&b.p, 2 * rows.size() * sizeof(float) + lines * (2 * width + scored) * sizeof(float)));
    float *out = b.p + rows.size(), *in = out + rows.size(), *next = in + lines * width, *scores = next + lines * width;
    gpu(cudaMemcpy(b.p, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice));
    int pos[lines];
    const auto start = [&](int line) {
        pos[line] = n - 6 + 2 * line;
        check(drama3_select(h, line));
        check(drama3_prefill_embeddings_cuda(h, b.p, pos[line], out, scores, nullptr));
    };
    for (int line = 0; line < lines; ++line) start(line);
    for (int step = 0;; ++step) {
        std::vector<int32_t> live;
        for (int line = lines; line-- > 0;)
            if (pos[line] < n) live.push_back(line);
        if (live.empty()) break;
        for (size_t k = 0; k < live.size(); ++k)
            gpu(cudaMemcpyAsync(in + k * width, b.p + pos[live[k]] * width, width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        check(drama3_step_lines_cuda(h, live.data(), (int) live.size(), in, next, scores, nullptr));
        std::vector<float> row(live.size() * width), last(live.size() * scored);
        gpu(cudaMemcpy(row.data(), next, row.size() * sizeof(float), cudaMemcpyDeviceToHost));
        gpu(cudaMemcpy(last.data(), scores, last.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < live.size(); ++k) {
            const int at = pos[live[k]]++;
            if (!std::equal(row.begin() + k * width, row.begin() + (k + 1) * width, hidden.begin() + at * width) ||
                (at == n - 1 && !std::equal(logits.begin(), logits.end(), last.begin() + k * scored)))
                throw std::runtime_error("a line continued with others differs from the token prompt");
        }
        if (step == 0) start(lines - 1);
    }
    const int32_t twice[] = {0, 0};
    if (!drama3_step_lines_cuda(h, twice, 2, in, next, scores, nullptr)) throw std::runtime_error("accepted a line twice");
}

// The map after `steps` turns of one line: with few rows the scores have barely decayed, so the uses are nearly exact.
void map_follows(Drama3Session* h, int steps) {
    Drama3Map m{};
    check(drama3_map(h, &m));
    uint64_t uses = 0;
    for (int c = 0; c < m.cells; ++c) uses += m.uses[c];
    const uint64_t routed = (uint64_t) steps * 40 * 8;
    std::printf("map: %d cells of %lld, %llu uses for %llu routed\n", m.cells, (long long) m.total, (unsigned long long) uses,
                (unsigned long long) routed);
    if (m.cells != DRAMA3_MAP_CELLS || (m.experts && (m.total != 40 * 256 || uses * 50 < routed * 49 || uses * 50 > routed * 51)))
        throw std::runtime_error("the map does not follow the rows");
    if (m.experts && (m.held <= 0 || m.held >= m.total || m.expert_bytes <= 0)) throw std::runtime_error("the map does not say what VRAM holds");
    uint64_t done = 0, total = 0;
    drama3_load_progress(&done, &total);
    if (!total || done != total) throw std::runtime_error("the load did not count to its end");
    check(drama3_map(h, &m));
    if (std::any_of(m.uses, m.uses + m.cells, [](uint32_t v) { return v != 0; })) throw std::runtime_error("the map counts uses twice");
}

std::vector<float> embeddings(const char* path) {
    basalt::core::ModelFile f;
    std::string err;
    if (!f.open(path, err) || !f.load_meta(err) || !f.register_gguf_view(err)) throw std::runtime_error(err);
    const basalt::GgufFile gg(path);
    const auto* w = gg.find("token_embd.weight");
    if (!w || w->type != 30) throw std::runtime_error("missing BF16 token embedding");
    const basalt::core::FileRange file(path);
    std::vector<float> rows;
    for (const auto id : ids) {
        uint16_t row[width];
        const auto offset = gg.data_start() + w->offset + (uint64_t) id * sizeof row;
        if (!basalt::core::read_range_at(file, offset, row, sizeof row, err)) throw std::runtime_error(err);
        for (const uint16_t v : row) rows.push_back(std::bit_cast<float>((uint32_t) v << 16));
    }
    return rows;
}
}  // namespace

int main(int argc, char** argv) try {
    const char* path = argc > 1 ? argv[1] : std::getenv("BASALT_DRAMA3_PACK");
    if (!path || !*path) {
        std::puts("skip: pass a Drama 3 pack or set BASALT_DRAMA3_PACK");
        return 77;
    }
    auto rows = embeddings(path);
    using Handle = std::unique_ptr<Drama3Session, decltype(&drama3_close)>;
    Handle h(drama3_open(path, n * turns, 1, 0, 0), drama3_close);
    if (!h) throw std::runtime_error(drama3_error());
    const auto step_all = [&](const float* in, int count, float* out, float* scores) {
        check(drama3_prefill_embeddings(h.get(), in, 1, out, scores));
        for (int i = 1; i < count; ++i) check(drama3_step(h.get(), in + i * width, out + i * width, scores));
    };
    std::vector<float> hidden(n * width), cached(n * width);
    std::array<float, 4097> logits{}, scores{};
    if (!drama3_step(h.get(), rows.data(), cached.data(), scores.data()))
        throw std::runtime_error("accepted a step before prefill");
    if (!drama3_keep(h.get()) || !drama3_rewind(h.get())) throw std::runtime_error("kept a state before prefill");
    const int32_t invalid = -1;
    if (!drama3_prefill(h.get(), &invalid, 1, cached.data(), scores.data()))
        throw std::runtime_error("accepted an invalid token");
    check(drama3_prefill(h.get(), ids, n, hidden.data(), logits.data()));
    const auto top = std::max_element(logits.begin(), logits.end()) - logits.begin();
    if (top != 1 + 250147 - 248099) throw std::runtime_error("first semantic prediction differs from the Hello fixture");
    std::printf("first semantic prediction: %d\n", int(top) - 1 + 248099);
    step_all(rows.data(), n, cached.data(), scores.data());
    if (hidden != cached || logits != scores) throw std::runtime_error("cached feedback differs from the token prompt");
    {
        std::vector<float> many, together((size_t) turns * hidden.size()), alone(together.size());
        for (int t = 0; t < turns; ++t) many.insert(many.end(), rows.begin(), rows.end());
        std::array<float, 4097> last{};
        check(drama3_prefill_embeddings(h.get(), many.data(), n * turns, together.data(), last.data()));
        step_all(many.data(), n * turns, alone.data(), scores.data());
        if (together != alone || last != scores) throw std::runtime_error("the rows of a long prompt differ from single rows");
    }
    if (!drama3_step(h.get(), rows.data(), cached.data(), scores.data()))
        throw std::runtime_error("accepted a step beyond the context");
    cuda_rows(h.get(), rows, hidden, logits, false);
    cuda_rows(h.get(), rows, hidden, logits, true);
    const float first = std::exchange(rows[0], std::numeric_limits<float>::quiet_NaN());
    if (!drama3_prefill_embeddings(h.get(), rows.data(), 1, cached.data(), scores.data()))
        throw std::runtime_error("accepted a non-finite embedding");
    rows[0] = first;
    std::printf("ok: %d hidden rows and %zu scores, host and both CUDA streams agree\n", n, scores.size());
    h.reset();
    h.reset(drama3_open(path, n, 3, 0, 0));
    if (!h) throw std::runtime_error(drama3_error());
    together(h.get(), rows, hidden, logits);
    std::puts("ok: lines continued together agree");
    // The CPU takes its share of single rows. It rounds them, so they come close to the card's alone.
    h.reset();
    h.reset(drama3_open(path, n, 1, 0, 1));
    if (!h) throw std::runtime_error(drama3_error());
    step_all(rows.data(), n, cached.data(), scores.data());
    map_follows(h.get(), n);
    double apart = 0, size = 0;
    for (size_t i = 0; i < hidden.size(); ++i) {
        apart += (cached[i] - hidden[i]) * (cached[i] - hidden[i]);
        size += hidden[i] * hidden[i];
    }
    std::printf("with a CPU share: relative RMS difference of the hidden rows %.4f\n", std::sqrt(apart / size));
    if (std::max_element(scores.begin(), scores.end()) - scores.begin() != top)
        throw std::runtime_error("the CPU's share changes the first semantic prediction");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Drama 3 session: %s\n", e.what());
    return 1;
}
