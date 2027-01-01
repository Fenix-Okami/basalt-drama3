// The Drama 3 semantic-token and embedding boundary, and the codebook tower's C interface.
#include "basalt/models/qwen35/drama3.h"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "dense/session_internal.hpp"
#include "models/qwen35/adapter.hpp"
#include "models/qwen35/drama3_tower.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {
constexpr int kHidden = 2048, kVocab = 252288, kEos = 248046, kStart = 248099, kCodes = 4096;
// The final 8192 rows of the head include EOS and all semantic codes. The card holds no others.
constexpr int kRows = 8192, kFirst = kVocab - kRows;
static_assert(kFirst <= kEos && kStart + kCodes <= kVocab);

static_assert(DRAMA3_MAP_CELLS == basalt::core::kExpertMapCells);

thread_local char last_error[1024];

template<class Fn> int checked(Fn run) {
    last_error[0] = 0;
    try {
        run();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(last_error, sizeof last_error, "%s", e.what());
    } catch (...) {
        std::snprintf(last_error, sizeof last_error, "unknown Drama 3 error");
    }
    return -1;
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check(const basalt::model::Result& r) {
    require(r.ok(), r.message.c_str());
}

void check_device(int device) {
    int current = -1;
    require(cudaGetDevice(&current) == cudaSuccess && current == device, "cannot select CUDA device");
}

bool finite_rows(const float* p, size_t n) {
    return std::all_of(p, p + n, [](float v) { return std::isfinite(v); });
}

void check_cuda_io(int device, void* stream, const float* rows, float* hidden, float* scores) {
    const auto caller = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus status{};
    require(cudaStreamIsCapturing(caller, &status) == cudaSuccess && status == cudaStreamCaptureStatusNone,
            "use a CUDA stream outside graph capture");
    int ordinal = -1;
    require(!caller || (cudaStreamGetDevice(caller, &ordinal) == cudaSuccess && ordinal == device),
            "use a stream on the session's CUDA device");
    const auto local = [&](const float* p) {
        cudaPointerAttributes a{};
        return cudaPointerGetAttributes(&a, p) == cudaSuccess && a.type == cudaMemoryTypeDevice && a.device == device;
    };
    require(local(rows) && local(hidden) && local(scores), "expected device buffers on the session's CUDA device");
}
}  // namespace

struct Drama3Session {
    basalt::model::Started started;
    struct Line {
        basalt::dense::Session* decoder = nullptr;
        int pos = 0;
        int kept = 0;   // the position of `state`, 0 without one
        std::vector<uint8_t> state;
    };
    std::vector<Line> lines;
    int line = 0, device = 0, context = 0;
    uint64_t rows = 0;
    uint64_t turns = 0;              // times that the experts' scores decayed: rows, where lines that step together count once
    std::vector<float> scores;       // the experts' at the last drama3_map, after `scored` turns
    uint64_t scored = 0;
};

struct Drama3Tower {
    int device;
    basalt::models::qwen35::CodebookTower tower;
};

extern "C" const char* drama3_error(void) { return last_error; }

extern "C" void drama3_load_progress(uint64_t* done, uint64_t* total) {
    std::tie(*done, *total) = basalt::core::LoadProgress::bytes();
}

extern "C" Drama3Session* drama3_open(const char* pack, int context, int lines, int device, int cpu_experts) {
    using namespace basalt;
    Drama3Session* result = nullptr;
    checked([&] {
        require(pack && *pack && context > 0 && device >= 0 && lines > 0 && lines <= 8,
                "expected a pack path, positive context, CUDA ordinal and 1 to 8 lines");
        core::ModelFile f;
        std::string err;
        if (!f.open(pack, err) || !f.load_meta(err) || !f.register_gguf_view(err)) throw std::runtime_error(err);
        const core::Json* fish = f.meta().get("fish_omni");
        const auto id = [&](const char* name) {
            const auto* value = fish ? fish->get(name) : nullptr;
            return value ? value->i64() : -1;
        };
        require(fish && fish->get("backbone_only") && !fish->get("backbone_only")->b &&
                id("num_codebooks") == 10 && f.find("fish/tower.safetensors") && f.find("fish/codec.pth") &&
                f.find("fish/tokenizer.json") && f.find("fish/config.json") &&
                id("eos_token_id") == kEos && id("semantic_start_token_id") == kStart &&
                id("semantic_end_token_id") == kStart + kCodes - 1, "expected a Drama 3 speech pack");
        const auto adapter = models::qwen35::make_moe_adapter();
        const GgufFile gg(pack);
        if (auto why = adapter->validate(gg); !why.empty()) throw std::runtime_error(why);
        const auto d = adapter->describe(gg);
        require(d.arch == adapter->arch() && d.n_embd == kHidden && d.n_vocab == kVocab && d.n_layers == 40,
                "unexpected Drama 3 backbone geometry");
        require(context <= d.context_length, "context exceeds the pack's trained length");
        cudaDeviceProp prop{};
        auto e = cudaGetDeviceProperties(&prop, device);
        require(e == cudaSuccess, cudaGetErrorString(e));
        require(core::cuda_cc_is_ours(prop.major, prop.minor), "CUDA device does not match this build");
        const core::OnDevice on(device);
        check_device(device);
        auto session = std::make_unique<Drama3Session>();
        session->device = device;
        session->context = context;
        model::LoadRequest req;
        req.paths = {pack};
        req.max_context = context;
        req.sessions = lines;
        req.kv = "fp16";
        req.kv_resident = context;  // one fixed cache, no prompt-chunk workspace
        req.feature_rows = true;
        req.head_first = kFirst;
        check(adapter->start(req, session->started));
        for (const auto& s : session->started.sessions) {
            auto* decoder = dynamic_cast<dense::Session*>(s.get());
            require(decoder != nullptr, "expected a dense decoder");
            check(decoder->prepare_features(cpu_experts != 0, session->lines.empty() ? nullptr : session->lines[0].decoder));
            session->lines.push_back({decoder});
        }
        require((int) session->lines.size() == lines, "no room for the lines");
        result = session.release();
    });
    return result;
}

namespace {
int forward(Drama3Session* h, const int32_t* ids, const float* rows, int n, bool reset, float* hidden, float* scores,
            bool device = false, void* stream = nullptr) {
    return checked([&] {
        require(h && (ids || rows) && n > 0 && hidden && scores, "missing session, input rows or output buffers");
        auto& line = h->lines[(size_t) h->line];
        const int pos = reset ? 0 : line.pos;
        require(reset || pos > 0, "prefill before the first step");
        require(n <= h->context - pos, "sequence exceeds the context");
        const basalt::core::OnDevice on(h->device);
        check_device(h->device);
        if (device) check_cuda_io(h->device, stream, rows, hidden, scores);
        else if (rows) require(finite_rows(rows, (size_t) n * kHidden), "non-finite input embedding");
        basalt::dense::FeatureRows batch;
        batch.pos = pos;
        batch.count = n;
        batch.tokens = ids;
        batch.embeddings = rows;
        batch.hidden = hidden;
        batch.logits[0] = {kEos - kFirst, 1, scores};
        batch.logits[1] = {kStart - kFirst, kCodes, scores + 1};
        batch.device = device;
        batch.stream = stream;
        line.pos = 0;  // a failed forward requires a fresh prefill or a rewind
        if (reset) line.kept = 0;
        check(line.decoder->features(batch));
        if (!device) {
            require(finite_rows(hidden, (size_t) n * kHidden), "non-finite backbone hidden row");
            require(finite_rows(scores, kCodes + 1), "non-finite backbone scores");
        }
        line.pos = pos + n;
        h->rows += (uint64_t) n;
        h->turns += (uint64_t) n;
    });
}
}  // namespace

extern "C" int drama3_prefill(Drama3Session* h, const int32_t* ids, int n, float* hidden, float* scores) {
    return forward(h, ids, nullptr, n, true, hidden, scores);
}
extern "C" int drama3_prefill_embeddings(Drama3Session* h, const float* rows, int n, float* hidden, float* scores) {
    return forward(h, nullptr, rows, n, true, hidden, scores);
}
extern "C" int drama3_step(Drama3Session* h, const float* row, float* hidden, float* scores) {
    return forward(h, nullptr, row, 1, false, hidden, scores);
}
extern "C" int drama3_prefill_embeddings_cuda(Drama3Session* h, const float* rows, int n, float* hidden,
                                                float* scores, void* stream) {
    return forward(h, nullptr, rows, n, true, hidden, scores, true, stream);
}
extern "C" int drama3_step_cuda(Drama3Session* h, const float* rows, int n, float* hidden, float* scores, void* stream) {
    return forward(h, nullptr, rows, n, false, hidden, scores, true, stream);
}
extern "C" int drama3_keep(Drama3Session* h) {
    return checked([&] {
        require(h && h->lines[(size_t) h->line].pos > 0, "prefill before keeping the state");
        const basalt::core::OnDevice on(h->device);
        auto& line = h->lines[(size_t) h->line];
        line.kept = 0;
        check(line.decoder->keep_features(line.pos, line.state));
        line.kept = line.pos;
    });
}
extern "C" int drama3_rewind(Drama3Session* h) {
    return checked([&] {
        require(h && h->lines[(size_t) h->line].kept > 0, "no kept state");
        const basalt::core::OnDevice on(h->device);
        auto& line = h->lines[(size_t) h->line];
        line.pos = 0;
        check(line.decoder->rewind_features(line.state));
        line.pos = line.kept;
    });
}
extern "C" int drama3_select(Drama3Session* h, int line) {
    return checked([&] {
        require(h && line >= 0 && line < (int) h->lines.size(), "no such line");
        h->line = line;
    });
}
extern "C" int drama3_step_lines_cuda(Drama3Session* h, const int32_t* lines, int n, const float* rows, float* hidden,
                                      float* scores, void* stream) {
    return checked([&] {
        require(h && lines && rows && hidden && scores && n > 0 && n <= (int) h->lines.size(), "missing session, lines or buffers");
        const basalt::core::OnDevice on(h->device);
        check_device(h->device);
        check_cuda_io(h->device, stream, rows, hidden, scores);
        std::vector<basalt::dense::Session*> decoders;
        std::vector<int64_t> pos;
        for (int k = 0; k < n; ++k) {
            require(lines[k] >= 0 && lines[k] < (int) h->lines.size() && std::count(lines, lines + n, lines[k]) == 1, "expected distinct lines");
            const auto& line = h->lines[(size_t) lines[k]];
            require(line.pos > 0 && line.pos < h->context, "prefill before the first step, within the context");
            decoders.push_back(line.decoder);
            pos.push_back(line.pos);
        }
        basalt::dense::FeatureRows batch;
        batch.count = n;
        batch.embeddings = rows;
        batch.hidden = hidden;
        batch.logits[0] = {kEos - kFirst, 1, scores};
        batch.logits[1] = {kStart - kFirst, kCodes, scores + 1};
        batch.device = true;
        batch.stream = stream;
        for (int k = 0; k < n; ++k) h->lines[(size_t) lines[k]].pos = 0;
        check(basalt::dense::Session::feature_lines(decoders.data(), pos.data(), batch));
        for (int k = 0; k < n; ++k) h->lines[(size_t) lines[k]].pos = (int) pos[(size_t) k] + 1;
        h->rows += (uint64_t) n;
        ++h->turns;
    });
}
extern "C" int drama3_map(Drama3Session* h, Drama3Map* map) {
    return checked([&] {
        require(h && map, "missing session or map");
        const basalt::core::OnDevice on(h->device);
        auto& decoder = *h->lines[0].decoder;
        *map = {};
        map->rows = h->rows;
        check(decoder.expert_use(map->copied, map->computed));
        std::vector<uint8_t> pair_homes, homes;
        std::vector<float> scores;
        std::vector<uint32_t> routed;
        int half_life = 0;
        check(decoder.expert_scores(pair_homes, scores, half_life));
        map->experts = !scores.empty();
        if (map->experts) {
            // A score is a pair's uses, each halved every half_life turns. Taking the last map's score off leaves the uses
            // since, scaled from their decayed number to their number. Only a cell's sum is rounded to whole uses.
            constexpr int kFine = 256;
            const auto turns = (double) (h->turns - h->scored);
            const double step = std::exp2(-1.0 / half_life), left = std::pow(step, turns);
            const double scale = turns > 0 ? turns * (1 - step) / (1 - left) : 0;
            h->scores.resize(scores.size());
            std::vector<uint32_t> uses(scores.size());
            for (size_t i = 0; i < uses.size(); ++i)
                uses[i] = (uint32_t) std::lround(std::max(0.0, scores[i] - h->scores[i] * left) * scale * kFine);
            map->total = (int64_t) scores.size();
            map->held = std::count(pair_homes.begin(), pair_homes.end(), (uint8_t) basalt::core::ExpertHome::Vram);
            map->expert_bytes = (int64_t) decoder.expert_bytes();
            basalt::core::expert_map_build(pair_homes, uses, homes, routed);
            for (uint32_t& u : routed) u = (u + kFine / 2) / kFine;
            h->scores = std::move(scores);
            h->scored = h->turns;
        } else {
            require(decoder.weight_map(map->total, homes, routed), "the decoder does not know its layers' sizes");
        }
        map->cells = (int) homes.size();
        std::copy(homes.begin(), homes.end(), map->homes);
        std::copy(routed.begin(), routed.end(), map->uses);
    });
}
extern "C" void drama3_close(Drama3Session* h) {
    if (!h) return;
    const basalt::core::OnDevice on(h->device);
    uint64_t copied = 0, computed = 0;
    if (h->rows > 0 && h->lines[0].decoder->expert_use(copied, computed).ok())
        basalt::log::info("basalt drama3", "%llu rows, %.1f experts a row copied from RAM to the card, %.1f computed by the CPU",
                          (unsigned long long) h->rows, (double) copied / (double) h->rows, (double) computed / (double) h->rows);
    delete h;
}
extern "C" Drama3Tower* drama3_tower_open(const Drama3TowerSpec* spec, int lines, int device) {
    Drama3Tower* result = nullptr;
    checked([&] {
        require(spec && spec->capacity > 0 && device >= 0, "expected a tower, positive capacity and CUDA ordinal");
        const basalt::core::OnDevice on(device);
        check_device(device);
        result = new Drama3Tower{device, basalt::models::qwen35::CodebookTower(*spec, lines)};
    });
    return result;
}
extern "C" int drama3_tower_step(Drama3Tower* h, int n, int32_t* frames, void* stream) {
    return checked([&] {
        require(h && frames, "missing tower or frames");
        const basalt::core::OnDevice on(h->device);
        h->tower.step(n, frames, static_cast<cudaStream_t>(stream));
    });
}
extern "C" void drama3_tower_close(Drama3Tower* h) {
    if (!h) return;
    const basalt::core::OnDevice on(h->device);
    delete h;
}
