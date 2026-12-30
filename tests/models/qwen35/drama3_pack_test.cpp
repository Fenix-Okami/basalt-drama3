// Host-only acceptance of a real Drama 3 pack. Exercise the Qwen adapter's
// metadata and geometry checks and the exact expert stride used by its loader.
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "models/qwen35/adapter.hpp"
#include "models/qwen35/meta.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

using namespace basalt;

int main(int argc, char** argv) try {
    const char* path = argc > 1 ? argv[1] : std::getenv("BASALT_DRAMA3_PACK");
    if (!path || !*path) {
        std::puts("skip: pass a Drama 3 speech pack or set BASALT_DRAMA3_PACK");
        return 77;
    }
    core::ModelFile file;
    std::string err;
    if (!file.open(path, err) || !file.load_meta(err) || !file.register_gguf_view(err)) throw std::runtime_error(err);
    const auto* fish = file.meta().get("fish_omni");
    if (!fish || !fish->get("backbone_only") || fish->get("backbone_only")->b ||
        !fish->get("semantic_start_token_id") ||
        !fish->get("semantic_end_token_id") || fish->get("semantic_start_token_id")->i64() != 248099 ||
        fish->get("semantic_end_token_id")->i64() != 252194)
        throw std::runtime_error("missing or wrong Drama 3 semantic range");
    const GgufFile gg(path);
    const auto adapter = models::qwen35::make_moe_adapter();
    err = adapter->validate(gg);
    if (!err.empty()) throw std::runtime_error(err);
    const auto d = adapter->describe(gg);
    if (d.arch != adapter->arch() || d.n_layers != 40 || d.n_embd != 2048 || d.n_vocab != 252288)
        throw std::runtime_error("unexpected adapter description");
    const auto g = models::qwen35::geometry(gg, err);
    if (!err.empty()) throw std::runtime_error(err);
    if (g.gdn_layers() != 30 || g.attn_layers() != 10 || g.rope.rot != 64 || (g.moe_experts != 256 && g.moe_experts != 192) ||
        g.moe_used != 8 || g.moe_ff != 512 || g.n_ff != 512 || g.gdn_v_heads != 32 || g.gdn_k_heads != 16)
        throw std::runtime_error("wrong hybrid or expert geometry");
    for (int i = 0; i < 32; ++i)
        if (g.rope.axis[i] != 0) throw std::runtime_error("expected one-dimensional RoPE");
    const auto* experts = file.find("experts");
    const auto stride = kernels::moe::blob_bytes(g.n_embd, g.moe_ff);
    if (!experts || experts->bytes != stride * g.moe_experts * g.n_layers || file.find("mtp/experts") ||
        !file.find("fish/tower.safetensors") || !file.find("fish/codec.pth") || !file.find("fish/tokenizer.json") ||
        !file.find("fish/config.json") || !file.find("license/LICENSE") || !file.find("license/NOTICE") ||
        file.find("vision/mmproj") || gg.tensors().size() != 614)
        throw std::runtime_error("unexpected pack sections, expert size or tensor count");
    std::printf("%s: %d GDN + %d attention layers, %zu bytes per expert, %zu tensors\n",
                adapter->arch(), g.gdn_layers(), g.attn_layers(), stride, gg.tensors().size());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Drama 3 pack: %s\n", e.what());
    return 1;
}
