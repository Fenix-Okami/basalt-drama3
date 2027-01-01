// C interface to the Drama 3 text backbone. One caller at a time per session.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Drama3Session Drama3Session;

// UTF-8 pack path, context in rows for each of 1 to 8 lines (sequences that share the model) and CUDA device ordinal.
// With cpu_experts, the processor computes most of the experts that have no copy in VRAM. The results then depend on which
// ones have, so on the VRAM and the rows before. Null on failure.
Drama3Session* drama3_open(const char* pack, int context, int lines, int device, int cpu_experts);
// How much of the backbone the running or last drama3_open has placed, from any thread. Both 0 before it knows the total.
void drama3_load_progress(uint64_t* done, uint64_t* total);
// The line that the calls below work on, except drama3_step_lines_cuda. The first one after opening.
int drama3_select(Drama3Session* session, int line);
void drama3_close(Drama3Session* session);
// Thread-local, valid until the next open, prefill or step on this thread.
const char* drama3_error(void);

// These three calls use contiguous host arrays. Return zero on success. Each prefill starts a
// new sequence. Hidden is [n, 2048] after final normalization. Scores are the last row's
// 4097 raw logits in the order EOS, semantic 0 through semantic 4095.
int drama3_prefill(Drama3Session* session, const int32_t* ids, int n, float* hidden, float* scores);
int drama3_prefill_embeddings(Drama3Session* session, const float* rows, int n, float* hidden, float* scores);
// Consume one complete 2048-value embedding including audio feedback. Hidden is one row.
int drama3_step(Drama3Session* session, const float* embedding, float* hidden, float* scores);

// Same shapes in contiguous CUDA device memory, ordered asynchronously on the caller's cudaStream_t
// (null selects the default stream). Use finite FP32 values on the session's device, outside capture.
// Zero means queued. Keep buffers live through the stream dependency and check asynchronous errors
// on that stream. No host readback or finite-value checks are performed on device buffers.
int drama3_prefill_embeddings_cuda(Drama3Session* session, const float* rows, int n, float* hidden,
                                   float* scores, void* stream);
// Continue the sequence with n more rows. Hidden is [n, 2048].
int drama3_step_cuda(Drama3Session* session, const float* rows, int n, float* hidden, float* scores, void* stream);
// Continue n distinct lines together, with one row each. Hidden is [n, 2048] and scores are [n, 4097].
int drama3_step_lines_cuda(Drama3Session* session, const int32_t* lines, int n, const float* rows, float* hidden,
                           float* scores, void* stream);

// Keep the line's state after the rows read so far, for any number of rewinds to it. The next prefill drops it.
int drama3_keep(Drama3Session* session);
int drama3_rewind(Drama3Session* session);

enum { DRAMA3_MAP_CELLS = 576 };
// What the web console's map shows. A cell is an equal slice of the backbone in layer order.
typedef struct Drama3Map {
    int experts;                         // 1: slices of `total` (layer, expert) pairs. 0: all experts stay on the card, and the
    int cells;                           //    slices are of `total` weight bytes without uses
    int64_t total;
    uint8_t homes[DRAMA3_MAP_CELLS];     // 0 in VRAM, 2 in RAM
    uint32_t uses[DRAMA3_MAP_CELLS];     // since the last map, estimated from decaying scores. Lines that step together count once
    uint64_t rows, copied, computed;     // since opening: rows read, experts copied to the card and computed by the processor
    int64_t held, expert_bytes;          // pairs in VRAM and the bytes of one. 0 if all experts stay on the card
} Drama3Map;
// Read the map from the card. Call it once the results of the last prefill or step have arrived, between two of them.
int drama3_map(Drama3Session* session, Drama3Map* map);

// Fish's codebook tower for 1, 2, 4 or 8 lines. The caller owns every array, all in CUDA device memory and live until close.
enum {
    DRAMA3_TOWER_SHARED = 4,       // layers before the first code is drawn
    DRAMA3_TOWER_LAYERS = 13,
    DRAMA3_TOWER_WINDOW = 16,      // main tokens a draw may not repeat
    DRAMA3_TOWER_NOISE = 13313,    // 4097 for the main token, then 1024 for each code
};
// INT8 rows with an FP16 scale for every 128 inputs.
typedef struct Drama3Q8 {
    const int8_t* codes;
    const uint16_t* scales;
} Drama3Q8;
typedef struct Drama3TowerLayer {
    // Outputs x inputs: 2048 x 4096, 9216 x 2048, 2048 x 4096, 6144 x 2048 twice, 2048 x 6144 and 1024 x 2048.
    // Only the layers that draw a code have a head.
    Drama3Q8 join, qkv, out, gate, up, down, head;
    const uint16_t* embedding;     // BF16 [4096, 2048]
    // FP32 RMS norm multipliers, [2048] except the [256] query and key norms.
    const float *embedding_norm, *hidden_norm, *attention_norm, *query_norm, *key_norm, *ffn_norm, *output_norm;
    uint16_t *keys, *values;       // BF16 [lines, 2, capacity, 256]
} Drama3TowerLayer;
typedef struct Drama3TowerSpec {
    Drama3TowerLayer layers[DRAMA3_TOWER_LAYERS];
    const uint16_t* codebooks;     // BF16 [10 * 4096, 2048]
    const float* frequencies;      // the 32 rotary frequencies
    int capacity;
    // A step's inputs, one row for each frame to draw: the backbone's hidden row and 4097 scores, exponential noise
    // [DRAMA3_TOWER_NOISE], and the position, the input frame's 11 ids, the last DRAMA3_TOWER_WINDOW main tokens and the line.
    const float *hidden, *scores, *noise;
    const int32_t* state;
} Drama3TowerSpec;
typedef struct Drama3Tower Drama3Tower;

// Null on failure, see drama3_error.
Drama3Tower* drama3_tower_open(const Drama3TowerSpec* spec, int lines, int device);
void drama3_tower_close(Drama3Tower* tower);
// Draw the frames after n input ones (1, 2, 4 or 8, of distinct lines) with Fish's reference sampling, ordered on the
// caller's cudaStream_t. Wait for them and write their 11 ids each to host memory.
int drama3_tower_step(Drama3Tower* tower, int n, int32_t* frames, void* stream);

#ifdef __cplusplus
}
#endif
