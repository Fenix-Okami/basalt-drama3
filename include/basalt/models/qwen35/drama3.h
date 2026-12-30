// C interface to the Drama 3 text backbone. One caller at a time per session.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Drama3Session Drama3Session;

// UTF-8 pack path, context in rows and CUDA device ordinal. With cpu_experts, the processor computes most of the experts
// that have no copy in VRAM. The results then depend on which ones have, so on the VRAM and the rows before. Null on failure.
Drama3Session* drama3_open(const char* pack, int context, int device, int cpu_experts);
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

// Keep the state after the rows read so far, for any number of rewinds to it. The next prefill drops it.
int drama3_keep(Drama3Session* session);
int drama3_rewind(Drama3Session* session);

// Fish's codebook tower for one sequence. The caller owns every array, all in CUDA device memory and live until close.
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
    uint16_t *keys, *values;       // BF16 [2, capacity, 256]
} Drama3TowerLayer;
typedef struct Drama3TowerSpec {
    Drama3TowerLayer layers[DRAMA3_TOWER_LAYERS];
    const uint16_t* codebooks;     // BF16 [10 * 4096, 2048]
    const float* frequencies;      // the 32 rotary frequencies
    int capacity;
    // A step's inputs: the backbone's hidden row and 4097 scores, exponential noise [DRAMA3_TOWER_NOISE], and the
    // position, the input frame's 11 ids and the last DRAMA3_TOWER_WINDOW main tokens.
    const float *hidden, *scores, *noise;
    const int32_t* state;
} Drama3TowerSpec;
typedef struct Drama3Tower Drama3Tower;

// Null on failure, see drama3_error.
Drama3Tower* drama3_tower_open(const Drama3TowerSpec* spec, int device);
void drama3_tower_close(Drama3Tower* tower);
// Draw the frame after the input one with Fish's reference sampling, ordered on the caller's cudaStream_t.
// Wait for it and write its 11 ids to host memory.
int drama3_tower_step(Drama3Tower* tower, int32_t* frame, void* stream);

#ifdef __cplusplus
}
#endif
