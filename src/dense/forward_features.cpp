// src/dense/forward_features.cpp - many rows of Session::features at once: layer by layer, each in decode windows, so that a
// layer's experts come to the card once for all of them. A row's bits are those of a window of its own.
#include "forward_ops.hpp"
#include "session_internal.hpp"

namespace basalt::dense {
namespace {

constexpr int kRows = std::min(kWindow, kernels::kDecMaxT);   // of a decode window

// The GDN rows that the layer's window just left in the scratch, into its state.
void commit_layer(Model& m, SessionState& st, int gi, const int32_t* n_keep, int n, cudaStream_t s) {
    const Geometry& g = m.g;
    const WindowScratch& b = m.ws;
    const size_t row = (size_t) gi * m.rows;
    kernels::GdnCommitLayers a;
    a.state = st.gdn + (size_t) gi * st.gdn_floats;
    a.C = g.conv_channels();
    a.h = b.rec_h + row * a.C;
    a.qkv = b.rec_qkv + row * a.C;
    a.gate = b.rec_gate + row * g.gdn_v_heads;
    a.beta = b.rec_beta + row * g.gdn_v_heads;
    a.h_k = g.gdn_k_heads;
    a.h_v = g.gdn_v_heads;
    a.n_layers = 1;
    a.n_keep = n_keep;
    kernels::gdn_commit_layers(a, s, 64, n);
}

// The routed experts of all T rows and the gated sum, as win_ffn's.
void routed_experts(Model& m, const Layer& L, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    const FeatureScratch& f = m.fs;
    const MoeScratch& ms = m.moe;
    const int H = g.n_embd, E = g.moe_experts, K = g.moe_used, F = g.moe_ff, ld = E + 1;
    const kernels::moe::Experts ex{L.experts, kernels::moe::blob_bytes(H, F), E, H, F};
    const kernels::moe::KeptExperts kept{L.experts, ex.blob, E, L.expert_blobs, L.expert_scores};
    const kernels::moe::TilePlan plan{ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, T * K};
    kernels::moe::router(f.xn, L.router, T, H, ld, ms.logits, ld, s);
    kernels::moe::top_k(ms.logits, ld, T, E, K, ms.idx, ms.wgt, s);
    // Half of the slots a pass, so that the layer's most used experts keep theirs.
    const int most = std::max(1, L.n_slots / 2);
    const int passes = L.n_slots > 0 ? kernels::moe::load_passes(std::min(E, T * K), L.n_slots, most) : 1;
    for (int pass = 0; pass < passes; ++pass) {
        if (L.n_slots > 0)
            kernels::moe::load_experts(ms.idx, T, K, pass, most, m.wmoe.host.bell != nullptr, kept, m.wmoe.copies, f.left, f.now, s);
        kernels::moe_plan(ms.idx, T, K, E, L.n_slots > 0 ? f.now : L.expert_blobs, ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, s);
        kernels::moe::gate_up_tile(ex, plan, f.xn, T, ms.xh, ms.h16, s);
        kernels::moe::down_tile(ex, plan, ms.h16, ms.y, s);
    }
    kernels::moe::combine(f.x, ms.y, ms.wgt, ms.logits + E, ld, f.shared, T, K, H, s);
}

}  // namespace

bool forward_features(Model& m, SessionState& st, const FeatureRows& rows, int at, int T, std::string& err) {
    const Geometry& g = m.g;
    const Weights& w = m.wd;
    const FeatureScratch& f = m.fs;
    const cudaStream_t s = st.stream;
    const size_t H = (size_t) g.n_embd;
    const int64_t pos = rows.pos + at;
    // The windows' rows lie in f, and a window of one row commits like the others.
    struct Restore {
        Model& m;
        SessionState& st;
        WindowScratch ws;
        float* alt;
        ~Restore() {
            m.ws = ws;
            st.gdn_alt = alt;
        }
    } restore{m, st, m.ws, st.gdn_alt};
    st.gdn_alt = nullptr;
    st.rec_row = 0;
    WindowScratch& b = m.ws;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    rec_wait(m, s);

    if (rows.tokens) {
        cudaMemcpyAsync(f.tok, rows.tokens + at, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        kernels::iq_embed_rows(30, m.w.embd, H * 2, f.tok, T, H, f.xn, s);
    } else {
        cudaMemcpyAsync(f.xn, rows.embeddings + at * H, T * H * sizeof(float),
                        rows.device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, s);
    }
    kernels::to_bf16(f.xn, f.x, (int64_t) (T * H), s);
    std::vector<int32_t> p3, pos0, keep;
    text_positions(p3, T, pos, 0);
    for (int t = 0; t < T; t += kRows) {
        pos0.insert(pos0.end(), {(int32_t) (pos + t), 0});
        keep.push_back(std::min(kRows, T - t));
    }
    cudaMemcpyAsync(f.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(f.pos0, pos0.data(), pos0.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(f.keep, keep.data(), keep.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);

    const auto windows = [&](auto run) {
        for (size_t i = 0; i < keep.size(); ++i) {
            const size_t t = i * kRows;
            b.x = f.x + t * H;
            b.xn = f.xn + t * H;
            b.pos = f.pos + t * 3;
            b.pos0 = f.pos0 + i * 2;
            run(i, (int) t, keep[i]);
        }
    };
    for (int il = 0; il < g.n_layers; ++il) {
        const Layer& L = w.layers[(size_t) il];
        windows([&](size_t i, int t, int n) {
            if (L.kind == Mixer::Gdn) {
                const int gi = m.gdn_index[(size_t) il];
                win_gdn(m, st, L, gi, n, s);
                commit_layer(m, st, gi, f.keep + i, n, s);
            } else {
                const size_t ai = (size_t) m.attn_index[(size_t) il];
                win_attn(m, L, st.kc[ai], st.vc[ai], n, pos + t, s, st.kq[ai], st.far_kv[ai]);
            }
        });
        windows([&](size_t, int t, int n) {
            const void* xq = wnorm(m, b.x, L.ffn_norm, b.xn, L.gate.type, H, n, g.eps, s);
            prod_swiglu(m, L.gate, L.up, b.xn, xq, b.h, n, s);
            prod(m, L.down, wact(m, b.h, L.down.type, g.n_ff, n, s), f.shared + t * H, n, s);
        });
        routed_experts(m, L, T, s);
    }
    windows([&](size_t, int, int n) { wg::norm_pack(b.x, w.out_norm, g.eps, H, n, b.xq, b.xn, s); });
    cudaMemcpyAsync(rows.hidden + at * H, f.xn, T * H * sizeof(float), rows.device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, s);
    // The last row alone, for the head.
    wg::norm_pack(f.x + (T - 1) * H, w.out_norm, g.eps, H, 1, b.xq, b.xn, s);
    return cuda_ok("dense feature rows", err);
}

model::Result Session::feature_lines(Session* const* lines, const int64_t* pos, const FeatureRows& rows) {
    Session& lead = *lines[0];
    Model& m = lead.m_;
    const int n = rows.count;
    if (n < 1 || n > m.rows || !rows.embeddings || !rows.hidden || !rows.device) return fail("invalid feature lines");
    const cudaStream_t s = lead.st_.stream, caller = static_cast<cudaStream_t>(rows.stream);
    if (cudaEventRecord(m.pre_in, caller) != cudaSuccess) return fail("could not wait for feature inputs");
    if (lead.host_experts_) lead.host_experts_->wake();
    std::vector<BatchSeg> segs;
    std::vector<int32_t> pos3;
    for (int k = 0; k < n; ++k) {
        Session& se = *lines[k];
        if (&se.m_ != &m || pos[k] < 1 || pos[k] >= m.o.max_context) return fail("invalid feature line");
        cudaStreamWaitEvent(se.st_.stream, m.pre_in, 0);   // the line's last rows may have run on another line's stream
        if (auto r = se.kv_back(pos[k] + 1); !r.ok()) return r;
        if (auto r = se.settle(pos[k], true); !r.ok()) return r;
        if (!se.join_commit()) return fail("could not finish the last feature row");
        segs.push_back({&se.st_, 1, pos[k]});
        pos3.insert(pos3.end(), 3, (int32_t) pos[k]);
    }
    const size_t H = (size_t) m.g.n_embd;
    std::string err;
    stage_batch(m, segs.data(), n, nullptr, pos3.data());
    kernels::to_bf16(rows.embeddings, m.ws.x, (int64_t) (n * H), s);
    auto key = batch_graph_key(m, segs.data(), n);
    key.push_back((uint64_t) n);
    core::CapturedGraph* graph = m.batch.graphs.find(key);
    if (!graph) {
        core::CapturedGraph g;
        if (!g.begin(s, err)) return fail(err);
        batch_body(m, segs.data(), n, true);
        if (!g.end(s, err)) return fail(err);
        graph = &m.batch.graphs.insert(std::move(key), std::move(g));
    }
    if (!graph->launch(s, err)) return fail(err);
    cudaMemcpyAsync(rows.hidden, m.ws.xn, n * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    prod(m, m.wd.head, m.ws.xq, m.ws.hl, n, s);
    const size_t width = (size_t) m.wd.head.rows * sizeof(float), out = (size_t) (rows.logits[0].count + rows.logits[1].count) * sizeof(float);
    for (const auto& r : rows.logits)
        if (r.count) cudaMemcpy2DAsync(r.dest, out, m.ws.hl + r.first, width, r.count * sizeof(float), n, cudaMemcpyDeviceToDevice, s);
    if (cudaEventRecord(m.pre_out, s) != cudaSuccess || cudaStreamWaitEvent(caller, m.pre_out, 0) != cudaSuccess)
        return fail("could not signal feature outputs");
    // The rows go into the lines' states now: other lines' windows and prompts use the same scratch.
    for (int k = 0; k < n; ++k) {
        Session& se = *lines[k];
        cudaStreamWaitEvent(se.st_.stream, m.pre_out, 0);
        se.pend_pos_ = pos[k];
        se.pend_T_ = 1;
        if (auto r = se.settle(pos[k] + 1, true); !r.ok()) return r;
    }
    if (!cuda_ok("dense feature lines", err)) return fail(err);
    return {};
}

}  // namespace basalt::dense
