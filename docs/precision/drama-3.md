# Fish Audio Drama 3 precision

What the [Drama 3 pack](../model-file/drama-3.md) computes in, where it rounds, and what was measured. The method of the
[quality suite](quality-suite.md) does not apply: it scores chat text against a BF16 reference, and Fish publishes no BF16 experts.
So there is no KLD, no blind listening score and no comparison with Fish's own runtime ([not measured](#not-measured)).

## Weights

| Part | Released as | Computed from | Relative error of the rounding |
| --- | --- | --- | --- |
| Routed experts, 30,720 matrices | FP8 | NVFP4 | 8.1% on average, 5.2% to 8.2% |
| Attention, GDN and shared-expert projections | BF16 | Q8_0 | at most 0.75% |
| Output head | BF16 | F8_E4M3, a scale per row | 2.6% |
| Embedding, routers, norms | BF16 | BF16, FP32 | none |
| Codebook decoder's matrices | BF16 | INT8, an FP16 scale per 128 inputs, rounded at load | 0.7% on average, at most 1.0% |
| Waveform codec | FP32, a few BF16 tensors | as released | none |

The error is the norm of the difference over the norm of the released matrix. For the experts it comes on top of Fish's own rounding to
FP8, whose cost is unknown here. Basalt's own packs round experts once, from BF16.

## Backbone

- **On the GPU:** a row's experts run as in the [`qwen35moe` decode path](qwen35moe.md#where-the-experts-round): FP16 activations, FP32
  sums. Prompt rows take the same products in windows of 32, so a prompt's rows and scores are bitwise those of single rows. The FP4
  prompt path of that page is not used.
- **On the processor** (the default share, `--no-cpu-experts` turns it off): Basalt's expert pool rounds a row's activations to 8 bits.
- **KV cache:** FP16.
- **Placement:** which experts have a copy in VRAM never changes a result computed on the GPU. With the processor's share it decides who
  computes an expert, so it does change the result.

Relative RMS difference of the routed output on this pack's experts, random rows (`qwen35_moe_parity_test`):

| Path | Compared with | Difference |
| --- | --- | --- |
| Decode on the GPU | double-precision reference | 0.036% |
| Decode shared with the processor | decode on the GPU | 0.89% |

## Codebook decoder and codec

- The decoder uses BF16 KV cells and embeddings and INT8 matrices. Fish's code reads the prompt with the same INT8 weights. With the
  same noise, 40 of 40 frames equal those of Fish's own code in FP32 on these INT8 weights. That tests Basalt's kernels, not the
  rounding to INT8.
- Sampling follows Fish's reference rules: temperature 1, no top-p or top-k, an epsilon cutoff of 0.001 for the main code, and the most
  likely replacement for a main code that repeats within 16 frames. Residual codes stay within the 1,024 that the codec has.
- The codec decodes a take in pieces with 12 earlier frames as context. The samples differ from a decode of the whole take by at most
  0.0015 of full scale.

## Speech checks

Ten short texts (two to seven seconds) with ten seeds each, spoken by the build of revision `07f70c22c` with the processor's share on
and off, on the machine and in the order of the [speed](../models/drama-3.md#speed) run:

| 100 takes each | Processor's share on (default) | GPU only |
| --- | ---: | ---: |
| Takes that failed or were repeated | 0 | 0 |
| Transcripts that match the text, first recognizer | 98 | 97 |
| Longest pause | 2.04 s | 1.28 s |

Transcripts are by FireRedASR2-AED, those of the Spanish takes by Whisper large-v3-turbo, compared without case, punctuation and
spaces. FireRedASR2 read five takes differently, among them "the salt" for "Basalt" twice and a missing "To the station." once. Whisper
read the full text in all five, so they look like errors of the recognizer. A recognizer can also hide a fault, such as a word that is
mispronounced but still understood.

The texts are four short English ones, two Spanish, two Mandarin, and two English dialogues with two speakers:

> The sun is shining, and it's a beautiful day. / Please put the blue notebook on the kitchen table. / Hello and welcome to Basalt. The
> sun is shining, and it's a beautiful day. / Wait. I left my keys on the train, and the doors are closing. / Buenos días. Hoy vamos a
> caminar por el parque. / No te preocupes, el tren llegará a tiempo. / 你好。今天天气很好，我们一起去公园吧。 / 请把桌子上的蓝色笔记本递给我。 /
> `<|speaker:0|>` Did you hear that? `<|speaker:1|>` Relax. It was just the wind. / `<|speaker:0|>` Where are we going?
> `<|speaker:1|>` To the station. `<|speaker:0|>` Let's go.

**Repeatability:** with `--no-cpu-experts`, a 28 s passage at one seed gave byte-identical WAV files in two processes.

## Not measured

- **Against Fish's runtime.** Whether NVFP4 experts and the INT8 decoder change how the speech sounds next to the FP8 release is not
  known. The transcripts say something about the words, nothing about the voice.
- **Listening.** Nobody has scored the takes blind.
- **Languages** other than English, Spanish and Mandarin.
- **How close a voice comes to its sample.** Only its pitch range was checked, with one low and one high voice.
