// The Drama 3 semantic-token and embedding boundary, and the codebook tower's C interface.
#include "basalt/models/qwen35/drama3.h"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/cuda_cc.hpp"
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
#include <vector>

namespace {
constexpr int kHidden = 2048, kVocab = 252288, kEos = 248046, kStart = 248099, kCodes = 4096;
// The final 8192 rows include EOS and all semantic codes, with the full head's FP8 reduction order.
constexpr int kRows = 8192, kFirst = kVocab - kRows;
static_assert(kFirst <= kEos && kStart + kCodes <= kVocab);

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
    basalt::dense::Session* decoder = nullptr;
    int device = 0, context = 0, pos = 0;
    uint64_t rows = 0;
    int kept = 0;   // the position of `state`, 0 without one
    std::vector<uint8_t> state;
};

struct Drama3Tower {
    int device;
    basalt::models::qwen35::CodebookTower tower;
};

extern "C" const char* drama3_error(void) { return last_error; }

extern "C" Drama3Session* drama3_open(const char* pack, int context, int device, int cpu_experts) {
    using namespace basalt;
    Drama3Session* result = nullptr;
    checked([&] {
        require(pack && *pack && context > 0 && device >= 0, "expected a pack path, positive context and CUDA ordinal");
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
        req.kv = "fp16";
        req.kv_resident = context;  // one fixed cache, no prompt-chunk workspace
        req.feature_rows = true;
        check(adapter->start(req, session->started));
        session->decoder = dynamic_cast<dense::Session*>(session->started.sessions.at(0).get());
        require(session->decoder != nullptr, "expected a single dense decoder");
        check(session->decoder->prepare_features(cpu_experts != 0));
        result = session.release();
    });
    return result;
}

namespace {
int forward(Drama3Session* h, const int32_t* ids, const float* rows, int n, bool reset, float* hidden, float* scores,
            bool device = false, void* stream = nullptr) {
    return checked([&] {
        require(h && (ids || rows) && n > 0 && hidden && scores, "missing session, input rows or output buffers");
        const int pos = reset ? 0 : h->pos;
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
        batch.head_first = kFirst;
        batch.logits[0] = {kEos - kFirst, 1, scores};
        batch.logits[1] = {kStart - kFirst, kCodes, scores + 1};
        batch.device = device;
        batch.stream = stream;
        h->pos = 0;  // a failed forward requires a fresh prefill or a rewind
        if (reset) h->kept = 0;
        check(h->decoder->features(batch));
        if (!device) {
            require(finite_rows(hidden, (size_t) n * kHidden), "non-finite backbone hidden row");
            require(finite_rows(scores, kCodes + 1), "non-finite backbone scores");
        }
        h->pos = pos + n;
        h->rows += (uint64_t) n;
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
        require(h && h->pos > 0, "prefill before keeping the state");
        const basalt::core::OnDevice on(h->device);
        h->kept = 0;
        check(h->decoder->keep_features(h->pos, h->state));
        h->kept = h->pos;
    });
}
extern "C" int drama3_rewind(Drama3Session* h) {
    return checked([&] {
        require(h && h->kept > 0, "no kept state");
        const basalt::core::OnDevice on(h->device);
        h->pos = 0;
        check(h->decoder->rewind_features(h->state));
        h->pos = h->kept;
    });
}
extern "C" void drama3_close(Drama3Session* h) {
    if (!h) return;
    const basalt::core::OnDevice on(h->device);
    uint64_t copied = 0, computed = 0;
    if (h->rows > 0 && h->decoder->expert_use(copied, computed).ok())
        basalt::log::info("basalt drama3", "%llu rows, %.1f experts a row copied from RAM to the card, %.1f computed by the CPU",
                          (unsigned long long) h->rows, (double) copied / (double) h->rows, (double) computed / (double) h->rows);
    delete h;
}
extern "C" Drama3Tower* drama3_tower_open(const Drama3TowerSpec* spec, int device) {
    Drama3Tower* result = nullptr;
    checked([&] {
        require(spec && spec->capacity > 0 && device >= 0, "expected a tower, positive capacity and CUDA ordinal");
        const basalt::core::OnDevice on(device);
        check_device(device);
        result = new Drama3Tower{device, basalt::models::qwen35::CodebookTower(*spec)};
    });
    return result;
}
extern "C" int drama3_tower_step(Drama3Tower* h, int32_t* frame, void* stream) {
    return checked([&] {
        require(h && frame, "missing tower or frame");
        const basalt::core::OnDevice on(h->device);
        h->tower.step(frame, static_cast<cudaStream_t>(stream));
    });
}
extern "C" void drama3_tower_close(Drama3Tower* h) {
    if (!h) return;
    const basalt::core::OnDevice on(h->device);
    delete h;
}
