// src/dense/forward.cpp - a decode window of the dense stack: its commit, its layers' body, and its launch as a graph.
#include "forward_ops.hpp"
#include "session_internal.hpp"

namespace basalt::dense {

void commit_window(Model& m, SessionState& st, int n, cudaStream_t s, bool conv_only) {
    const Geometry& g = m.g;
    const int C = g.conv_channels();
    if (m.n_gdn == 0 || n <= 0) return;
    cudaMemcpyAsync(st.n_keep, &n, sizeof(int32_t), cudaMemcpyHostToDevice, s);
    kernels::GdnCommitLayers a;
    a.state = st.gdn;
    const WindowScratch& b = m.ws;
    a.h = b.rec_h + (size_t) st.rec_row * C;
    a.qkv = b.rec_qkv + (size_t) st.rec_row * C;
    a.gate = b.rec_gate + (size_t) st.rec_row * g.gdn_v_heads;
    a.beta = b.rec_beta + (size_t) st.rec_row * g.gdn_v_heads;
    a.state_stride = st.gdn_floats;
    a.h_stride = (size_t) m.rows * C;
    a.gb_stride = (size_t) m.rows * g.gdn_v_heads;
    a.C = C;
    a.h_k = g.gdn_k_heads;
    a.h_v = g.gdn_v_heads;
    a.n_layers = m.n_gdn;
    a.n_keep = st.n_keep;
    a.conv_only = conv_only ? 1 : 0;
    kernels::gdn_commit_layers(a, s, 64, n);
    if (m.commit_n < m.commit_ev.size()) cudaEventRecord(m.commit_ev[m.commit_n++], s);
    else cudaStreamSynchronize(s);   // (more commits than events between two windows: this one lands before the next)
}

namespace {

// The window's work on the device, all of it from device inputs (tokens, positions, rows, first cell), so it can be
// captured once per row count and replayed at any position.
void window_body(Model& m, SessionState& st, int T, int64_t pos, const kernels::DraftTree* tree, bool features) {
    const Geometry& g = m.g;
    const Weights& w = m.wd;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    kernels::PdlScope pdl(true);   // the window gemm and its packs start early: their weights are read meanwhile
    if (m.lb == 0 && !features) embed_rows(m, b.tok, T, s);
    window_layers(m, T, st.dacc, [&](int il) {
        const Layer& L = w.layers[(size_t) il];
        if (L.kind == Mixer::Gdn) {
            win_gdn(m, st, L, m.gdn_index[(size_t) il], T, s, tree ? tree->parent : nullptr);
        } else {
            const int ai = m.attn_index[(size_t) il];
            win_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], st.far_kv[(size_t) ai],
                     tree ? tree->mask : nullptr);
        }
        win_ffn(m, L, T, s);
    }, s);
    if (m.lb > 0) return;   // the second card of a split has no head
    if (features) {
        // Every row returns its hidden state. Only the final row needs the selected head scores.
        wg::norm_pack(b.x, w.out_norm, g.eps, H, T, b.xq, b.xn, s);
        return;
    }
    const bool need_xn = st.hid != nullptr || !on_wg(w.head.type);
    prod(m, w.head, wnorm(m, b.x, w.out_norm, need_xn ? b.xn : nullptr, w.head.type, H, T, g.eps, s), st.logits, T, s);
    if (st.hid) cudaMemcpyAsync(st.hid, b.xn, (size_t) T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);   // the drafter's
}

}  // namespace

namespace {

// One card's window: its inputs uploaded, then its graph for T rows (the first window of T rows runs as launched, then is
// captured for the next ones). Null tokens mean external embeddings or the residual from an earlier card.
bool launch_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                   std::string& err, const kernels::DraftTree* tree, const FeatureRows* rows = nullptr) {
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    auto cuda_fail = [&](const char* what, cudaError_t e) {
        err = std::string(what) + ": " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    };
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    rec_wait(m, s);
    const int32_t bounds[2] = {0, T}, first[2] = {(int32_t) pos, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    if (tokens) cudaMemcpyAsync(b.tok, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (rows) {
        if (tokens) embed_rows(m, b.tok, 1, s);
        else {
            const float* embedding = rows->embeddings + (pos - rows->pos) * m.g.n_embd;
            if (!rows->device) {
                const auto e = cudaMemcpyAsync(b.tmp, embedding, (size_t) m.g.n_embd * sizeof(float), cudaMemcpyHostToDevice, s);
                if (e != cudaSuccess) return cuda_fail("dense embedding", e);
                embedding = b.tmp;
            }
            kernels::to_bf16(embedding, b.x, m.g.n_embd, s);
        }
    }
    // a one-row window writes the other state buffer (st.alt_ready); the graph is the one of the buffer in use
    st.alt_ready = T == 1 && st.gdn_alt != nullptr;
    st.rec_row = 0;   // a lone window's GDN rows from the window scratch's first row
    // Token windows have at least one row. Use slot zero for the external-embedding graph.
    cudaGraphExec_t& wg = (tree ? st.tree_wg : st.wg)[st.gdn != st.gdn_first ? 1 : 0][rows ? 0 : T];
    if (wg) {
        if (const cudaError_t e = core::window_sync::timed_graph_launch(wg, s); e != cudaSuccess) return cuda_fail("dense window graph", e);
        return cuda_ok("dense window", err);
    }
    // The first window of T rows runs as launched, then is captured for the next ones.  A layer split's window waits on the
    // other card's inside its graph: it is captured first and only its graph runs, so no kernel loads lazily (which waits for
    // the card to idle) while a wait holds the card.
    const bool split = m.hand != nullptr;
    if (!split) {
        window_body(m, st, T, pos, tree, rows != nullptr);
        if (!cuda_ok("dense window", err)) return false;
    }
    cudaGraph_t graph = nullptr;
    if (const cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed); e != cudaSuccess)
        return cuda_fail("dense window capture", e);
    window_body(m, st, T, pos, tree, rows != nullptr);
    const cudaError_t ec = cudaStreamEndCapture(s, &graph);
    const cudaError_t ei = ec == cudaSuccess ? cudaGraphInstantiate(&wg, graph, 0) : ec;
    if (ei != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        wg = nullptr;
        return cuda_fail("dense window capture", ei);
    }
    cudaGraphDestroy(graph);
    if (split) {
        if (const cudaError_t e = core::window_sync::timed_graph_launch(wg, s); e != cudaSuccess) return cuda_fail("dense window graph", e);
    }
    return cuda_ok("dense window", err);
}

}  // namespace

bool forward_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                    std::string& err, const kernels::DraftTree* tree) {
    if (m.split) {   // the later cards' graphs first: each waits for the residual from the card before it
        lower_flags(*m.hand);
        if (m.split_model->hand != nullptr && m.split_model->hand != m.hand) lower_flags(*m.split_model->hand);
        const core::OnDevice on(m.split_dev);
        if (!forward_window(*m.split_model, *st.peer, nullptr, T, pos, pos3, err, tree)) return false;
    }
    return launch_window(m, st, tokens, T, pos, pos3, err, tree);
}

model::Result Session::prepare_features(bool share, Session* beside) {
    if (m_.split || drafter_ || block_ || m_.wd.head.type != kTypeF8 || !m_.wd.head.row_scales)
        return fail("feature rows require a dedicated single-card decoder with an FP8 head");
    if (auto r = prepare(); !r.ok()) return r;
    if (beside) {
        host_experts_ = beside->host_experts_;
        return {};
    }
    // Layers that keep their most used experts on the card start with their first ones there.
    const size_t E = (size_t) g_.moe_experts, blob = kernels::moe::blob_bytes(g_.n_embd, g_.moe_ff);
    if (share && std::any_of(m_.wd.layers.begin(), m_.wd.layers.end(), [](const Layer& L) { return L.n_slots > 0; })) {
        std::string err;
        if (!(host_experts_ = HostExperts::make(g_, m_.o.sessions, err))) return fail(err);
        m_.wmoe.host = host_experts_->share();
    }
    std::vector<unsigned long long> at(E);
    for (const Layer& L : m_.wd.layers) {
        if (L.n_slots <= 0) continue;
        for (size_t e = 0; e < E; ++e) {
            const bool kept = e < (size_t) L.n_slots;
            at[e] = !kept && host_experts_ ? 0 : (uintptr_t) ((kept ? L.expert_slots : L.experts) + e * blob);
        }
        if (cudaMemcpy(L.expert_slots, L.experts, L.n_slots * blob, cudaMemcpyDefault) != cudaSuccess ||
            cudaMemcpy(L.expert_blobs, at.data(), E * sizeof(at[0]), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemset(L.expert_scores, 0, E * sizeof(*L.expert_scores)) != cudaSuccess)
            return fail("could not bring the first experts to the card");
    }
    if (E > 0 && cudaMemset(m_.wmoe.copies.total, 0, sizeof(*m_.wmoe.copies.total)) != cudaSuccess)
        return fail("could not clear the experts' copy count");
    return {};
}

model::Result Session::expert_use(uint64_t& copied, uint64_t& computed) {
    unsigned long long total = 0;
    if (g_.moe_experts > 0 && cudaMemcpy(&total, m_.wmoe.copies.total, sizeof total, cudaMemcpyDeviceToHost) != cudaSuccess)
        return fail("could not read the experts' copy count");
    copied = total;
    computed = host_experts_ ? host_experts_->computed() : 0;
    return {};
}

size_t Session::expert_bytes() const { return kernels::moe::blob_bytes(g_.n_embd, g_.moe_ff); }

model::Result Session::expert_scores(std::vector<uint8_t>& homes, std::vector<float>& scores, int& half_life) {
    const size_t E = (size_t) g_.moe_experts;
    homes.clear();
    scores.clear();
    half_life = host_experts_ ? kernels::moe::kShareRows : kernels::moe::kKeepRows;
    std::vector<unsigned long long> at(E);
    for (const Layer& L : m_.wd.layers) {
        if (L.n_slots <= 0) continue;
        const size_t n = scores.size();
        scores.resize(n + E);
        if (cudaMemcpy(at.data(), L.expert_blobs, E * sizeof(at[0]), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(scores.data() + n, L.expert_scores, E * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("could not read the experts' scores");
        const auto first = (uintptr_t) L.expert_slots, last = first + (size_t) L.n_slots * kernels::moe::blob_bytes(g_.n_embd, g_.moe_ff);
        for (const auto a : at) homes.push_back((uint8_t) (a >= first && a < last ? core::ExpertHome::Vram : core::ExpertHome::Ram));
    }
    return {};
}

model::Result Session::keep_features(int64_t pos, std::vector<uint8_t>& state) {
    if (auto r = settle(pos); !r.ok()) return r;
    state.resize((size_t) m_.n_gdn * st_.gdn_floats * sizeof(float));
    if (cudaMemcpyAsync(state.data(), st_.gdn, state.size(), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
        cudaStreamSynchronize(st_.stream) != cudaSuccess)
        return fail("could not keep the recurrent state");
    return {};
}

model::Result Session::rewind_features(const std::vector<uint8_t>& state) {
    if (state.size() != (size_t) m_.n_gdn * st_.gdn_floats * sizeof(float)) return fail("not a kept recurrent state");
    if (!join_commit()) return fail("could not finish the last feature row");
    pend_T_ = 0;   // the last row is not kept
    committed_ = -1;
    st_.alt_ready = st_.state_written = false;
    if (cudaMemcpyAsync(st_.gdn, state.data(), state.size(), cudaMemcpyHostToDevice, st_.stream) != cudaSuccess ||
        cudaStreamSynchronize(st_.stream) != cudaSuccess)
        return fail("could not restore the recurrent state");
    return {};
}

model::Result Session::features(const FeatureRows& rows) {
    if ((rows.tokens == nullptr) == (rows.embeddings == nullptr) || !rows.hidden || (rows.device && rows.tokens) ||
        rows.count < 1 || rows.pos < 0 || rows.pos > m_.o.max_context - rows.count)
        return fail("invalid feature rows");
    if (rows.tokens && !std::all_of(rows.tokens, rows.tokens + rows.count, [&](int32_t t) {
            return t >= 0 && t < g_.n_vocab;
        })) return fail("token outside the vocabulary");
    const int64_t width = m_.wd.head.rows;
    for (const auto& s : rows.logits)
        if (s.first < 0 || s.count < 0 || s.first > width - s.count || (s.count && !s.dest))
            return fail("invalid feature output range");
    if (auto r = kv_back(rows.pos + rows.count); !r.ok()) return r;
    if (host_experts_) host_experts_->wake();
    const auto stream = st_.stream;
    const auto caller = static_cast<cudaStream_t>(rows.stream);
    const auto kind = rows.device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    // The dedicated decoder never runs prompt chunks, so their events can order its caller's stream.
    if (rows.device && (cudaEventRecord(m_.pre_in, caller) != cudaSuccess ||
                        cudaStreamWaitEvent(stream, m_.pre_in, 0) != cudaSuccess))
        return fail("could not wait for feature inputs");
    struct DrainOnError {
        cudaStream_t stream;
        ~DrainOnError() { if (stream) cudaStreamSynchronize(stream); }
    } drain{stream};
    std::string err;
    const size_t H = g_.n_embd;
    for (int i = 0, n = 0; i < rows.count; i += n) {
        const auto pos = rows.pos + i;
        if (auto r = settle(pos); !r.ok()) return r;
        n = std::min(rows.count - i, kFeatureRows);
        if (n > 1) {
            if (!forward_features(m_, st_, rows, i, n, err)) return fail(err);
            continue;
        }
        const auto* token = rows.tokens ? rows.tokens + i : nullptr;
        const auto p = static_cast<int32_t>(pos);
        const int32_t pos3[] = {p, p, p};
        if (!launch_window(m_, st_, token, 1, pos, pos3, err, nullptr, &rows)) return fail(err);
        if (auto e = cudaMemcpyAsync(rows.hidden + i * H, m_.ws.xn, H * sizeof(float), kind, stream); e != cudaSuccess)
            return fail(std::string("dense feature hidden: ") + cudaGetErrorString(e));
        pend_pos_ = pos;
        pend_T_ = 1;
    }
    if (rows.logits[0].count || rows.logits[1].count) {
        prod(m_, m_.wd.head, m_.ws.xq, st_.logits, 1, stream);
        if (!cuda_ok("dense feature head", err)) return fail(err);
        for (const auto& s : rows.logits) {
            if (!s.count) continue;
            if (auto e = cudaMemcpyAsync(s.dest, st_.logits + s.first, s.count * sizeof(float), kind, stream); e != cudaSuccess)
                return fail(std::string("dense feature scores: ") + cudaGetErrorString(e));
        }
    }
    if (rows.device) {
        if (cudaEventRecord(m_.pre_out, stream) != cudaSuccess || cudaStreamWaitEvent(caller, m_.pre_out, 0) != cudaSuccess)
            return fail("could not signal feature outputs");
    } else if (auto e = core::window_sync::host_sync(stream); e != cudaSuccess)
        return fail(std::string("dense feature output: ") + cudaGetErrorString(e));
    drain.stream = nullptr;
    return {};
}

}  // namespace basalt::dense
