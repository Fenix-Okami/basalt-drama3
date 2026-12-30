// C interface to the Drama 3 text backbone. One caller at a time per session.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Drama3Session Drama3Session;

// UTF-8 pack path, context in rows and CUDA device ordinal. Null on failure.
Drama3Session* drama3_open(const char* pack, int context, int device);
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

#ifdef __cplusplus
}
#endif
