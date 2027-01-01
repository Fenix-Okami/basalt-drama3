# Fish Audio Drama 3

Built with Fish Audio.

Fish Audio's text to speech model ([Hugging Face](https://huggingface.co/fishaudio/drama-3)): 35B parameters, about 3B active a
token, up to 16 speakers in one text, voices from samples, 44.1 kHz mono. It runs offline on one Blackwell GPU through a command of its
own, an [HTTP server](#http-server) or from Python. `basalt serve` and `basalt-bench` do not run it.

It has been built and run on one machine only: Windows 11, an RTX 5070 Ti (16 GB), a Ryzen 9 5900XT and 64 GB of RAM. Read the
[limits](#limits) first if you plan to depend on it.

## Set up

**The pack.** One file of 23.84 GiB from [Hugging Face](https://huggingface.co/Fenix-Okami/Drama-3-Basalt), or
[convert it](../model-file/drama-3.md#convert) from Fish's release:

```powershell
hf download Fenix-Okami/Drama-3-Basalt Drama-3-NVFP4.basalt --local-dir models
```

**The library.** Start with the [build prerequisites](../building.md). In a Visual Studio developer PowerShell with CUDA 13.5 and CMake:

```powershell
cmake --preset release -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen35moe `
  -DBASALT_BUILD_DRAMA3=ON -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF
cmake --build build --config Release --parallel 8 --target basalt-drama3 `
  qwen35_drama3_pack_test qwen35_drama3_session_test qwen35_moe_parity_test
```

This makes `bin\basalt-drama3.dll`. Basalt's release archives do not hold it.

**The Python environment.** Fish's code builds the prompts and decodes the waveform. It needs its own environment, apart from the
converter's, with CUDA PyTorch and the source tree of
[one pinned revision](https://github.com/fishaudio/fish-speech/tree/0f8a12e8a651062fdee9c33a894bdccd3a8513f1):

```powershell
$envDir = '..\drama-3\env'
$py = "$envDir\Scripts\python.exe"
uv venv --python 3.12 $envDir
$wheels = 'https://download.pytorch.org/whl/cu128'
uv pip install --python $py "torch @ $wheels/torch-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl" `
  "torchaudio @ $wheels/torchaudio-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl" 'numpy==1.26.4'
uv pip install --python $py 'torch==2.8.0+cu128' 'torchaudio==2.8.0+cu128' 'numpy==1.26.4' `
  'hydra-core==1.3.2' loguru 'descript-audio-codec==1.0.0' safetensors 'tokenizers==0.23.2' tqdm einops soundfile
$rev = '0f8a12e8a651062fdee9c33a894bdccd3a8513f1'
Invoke-WebRequest "https://github.com/fishaudio/fish-speech/archive/$rev.zip" -OutFile "$envDir\fish-speech.zip"
Expand-Archive -LiteralPath "$envDir\fish-speech.zip" -DestinationPath $envDir
$source = (Resolve-Path "$envDir\fish-speech-$rev").Path
[IO.File]::WriteAllText("$((Resolve-Path $envDir).Path)\Lib\site-packages\fish-speech-source.pth", $source)
```

## Speak

From the repository root, with no other program using much VRAM:

```powershell
$py = '..\drama-3\env\Scripts\python.exe'
$pack = 'models\Drama-3-NVFP4.basalt'
& $py -m src.models.qwen35.drama3 --model $pack --text "The sun is shining, and it's a beautiful day." --out sun.wav
```

| Option | |
| --- | --- |
| `--text`, `--out` | Repeat both, in order, to speak several texts with one load. An existing file is never overwritten. |
| `--batch` | Speak 1, 2, 4 or 8 texts at the same time, default 1. |
| `--voice`, `--voice-text` | A recording to speak like and the exact words in it. Repeat both for several speakers. |
| `--stream` | Also play the speech while it is generated. Needs FFmpeg's `ffplay` on the PATH. |
| `--seed` | Default 42. Each text starts from it. |
| `--no-cpu-experts` | Keep all work on the GPU, so that a seed always gives the same take. |
| `--max-frames` | Limit of one attempt, 1 to 2048 frames, default 600 (28 s). |

- **Dialogue:** start each turn with a tag, `<|speaker:0|>` to `<|speaker:15|>`. A new speaker starts a new chunk, and recent text and
  audio carry over to the next one.
- **Batches:** together the texts take less time, but each one takes longer ([speed](#speed)). A finished text makes room for the next.
  Every text keeps its own history, seed and retries. The chunks of one text run in order, so split a long script into several texts to
  speak its parts at once. `--stream` plays one text at a time and can't be combined with `--batch`.
- **Voices:** use a clean recording of one speaker, 10 to 30 s long, in WAV, FLAC or MP3. For a dialogue, start each `--voice-text`
  with its speaker's tag; without one it belongs to speaker 0. Samples and text share a prompt of 8,192 rows, at 21.53 rows a
  second of audio. Fish's license requires the consent of the person whose voice you imitate.
- **Streaming:** the first two pieces hold 0.37 s each, later ones up to a second. The WAV is the same with and without it.

### Failed takes

The model can fall silent or never stop, though none of the 200 takes [measured](../precision/drama-3.md#speech-checks) did. A
take is dropped when it reaches the frame limit, ends without speech, holds only faint noise, or is quiet for more than 4 s. Quiet means
under 10% of the speech level. The chunk is then spoken once more with another seed, in two parts where a sentence ends near its middle.
If that fails too, the command stops with an error and writes none of its files. A stream has already played the dropped take, so its
words are heard twice.

Skipped or wrong words are not noticed. Listen to the result, or transcribe it.

### From Python

```python
from src.models.qwen35.drama3 import SpeechSession

with SpeechSession("models/Drama-3-NVFP4.basalt", voices=[("narrator.wav", "The words in the sample.")]) as speaker:
    speaker.speak("Did you hear that?", "question.wav")
    speaker.speak("It was just the wind.", "reply.wav", seed=7, stream=lambda pcm: None)
```

Run it in the Fish environment from the repository root. The model stays loaded until the block ends, for one caller at a time. Each call
starts without history; pass a dialogue as one text. `voices`, `max_frames` and `cpu_experts` are set when the session opens. `stream`
gets each piece as mono PCM16 bytes at 44,100 Hz, and generation waits until it returns. A session speaks one text at a time.

### HTTP server

```powershell
& $py -m src.models.qwen35.drama3_server --model $pack
```

It listens on <http://127.0.0.1:8080>, where the [web console](#web-console) is too. `GET /health` says `"loaded": true` once it can speak;
requests that come earlier wait. Ctrl+C stops it.

```powershell
curl.exe http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" -d '{\"input\": \"Did you hear that?\"}' -o question.mp3
```

`POST /v1/audio/speech` takes the JSON of OpenAI's speech API and answers with the whole audio file:

| Field | |
| --- | --- |
| `input` | The text, with speaker tags for a dialogue. Up to 1 MB with the rest of the request. |
| `voice` | A saved voice's name, or a list with one for each speaker: `["anna", "ben"]` speaks `<\|speaker:0\|>` as anna. Without it, or with `default`, no sample is used. |
| `instructions` | How to speak the whole text, in your own words: `icy calm, as if you already accepted it`. Up to 200 characters. |
| `response_format` | `mp3` (default), `wav` or `flac`, all 44.1 kHz mono. |
| `seed` | Default 42. |

- **Batching:** requests that arrive separately are spoken together, up to `--batch` of them (1, 2, 4 or 8, default 4), each with its own
  voice and seed. A new one joins at the next frame while the others go on, and takes the place of the first that is done when all are
  taken. The rest wait in order of arrival. A request whose client hangs up is dropped.
- **Not supported:** streaming and `speed` are refused. `model` is not checked, as there is only one.
- **Long prompts:** voices, history and text share 4,096 rows, which leaves about 80 s for the samples of one request. The others pause
  while a new request's prompt is read, 0.2 s for a short text and 1 to 2 s for a voice that its place in the batch did not speak last.
- **Failures:** a request that fails [twice](#failed-takes) gets a 500 and the others go on.
- **Access:** only this computer, unless `--host 0.0.0.0` opens it to the network. Then set `--api-key` or `--api-key-file`; clients send the
  key as `Authorization: Bearer KEY`.
- **Other options:** `--port` (default 8080, like Basalt's own server: change one to run both), `--voices` (the folder of saved voices,
  default `voices`), `--max-frames` and `--no-cpu-experts`.

### Web console

[`Console`](../../src/models/qwen35/drama3_console.py) shows the server in Basalt's [web console](../console.md): the expert map
lights the experts that the speech uses, a frame counts as a token in the speeds, and the queue lists the texts that wait. What only a
chat model can do is switched off: Chat, Bench, Config, prices, and load, unload and sleep.

**Requests** has each text with its voice and direction, and plays the audio. The server keeps the latest 50 requests in memory, with up
to 64 MiB of audio. **Clear all** removes them, and with `--api-key` nobody sees them without the key.

The map is read from the card once a second. Lines that speak together count as one use of an expert. If the map changes only once a
second, the system asks for reduced motion: on Windows, turn on Settings > Accessibility > Visual effects > Animation effects.

### Saved voices

**Voices** in the top bar of the server's console (`/voices`) saves a voice under a name, from a sound file or the microphone and the
exact words in it. Pick one, type a text and press Speak. The field above the text is the `instructions` of a request. Tags such as
`[laughs]` or `<whisper>these words</whisper>` go into the text, and the page's Guide has examples to try. What was spoken stays in
the page's History until a reload, with its seed and a download. Without a seed each press gives a new take. Browsers allow the
microphone only on this computer or over HTTPS.

| Route | |
| --- | --- |
| `GET /v1/audio/voices` | The saved voices. |
| `POST /v1/audio/voices` | Save one: `{"name": "anna", "text": "The exact words.", "audio": "<base64 of a WAV, FLAC or MP3>"}`, 1 to 60 s long and up to 30 MB in all. |
| `GET /v1/audio/voices/{name}/sample` | Its recording, as WAV. |
| `DELETE /v1/audio/voices/{name}` | Delete it for good. |

- **Names** have up to 40 letters, digits, spaces or `.` `'` `-` `_`. Case makes no difference.
- **The words** hold no speaker tags: a request's `voice` list says who speaks.
- **Saving** took 8 to 14 s on the computer above. It encodes the sample on the processor, with several GB of RAM for that time, and takes
  no VRAM. Speaking with a saved voice does not encode it again.
- **On disk** each voice is a folder with its recording, words and codes, which can be copied to another server before it starts.

## Architecture

- **Backbone:** the `qwen35moe` stack of [Qwen3.6-35B-A3B](qwen36-35b-a3b.md): 40 layers (30 gated delta-net, 10 gated attention), width
  2,048, 256 routed experts a layer, 8 used, plus a shared one. It draws the first code of each audio frame from 4,096, or the end.
- **Codebook decoder:** 13 layers that draw the frame's other nine codes, as one CUDA graph for up to 8 texts, with kernels adapted from
  [drama-rs](https://github.com/apiplant/drama-rs).
- **Codec:** Fish's PyTorch code turns frames into sound, about a second at a time, while the next ones are generated. A frame is 2,048
  samples, so 21.53 frames a second is real time.
- **Interface:** [drama3.h](../../include/basalt/models/qwen35/drama3.h), adapted from
  [Basalt-ERIS](https://github.com/Fenix-Okami/Basalt-ERIS/blob/ca446fdc06ad450278e8c765724c0efa10ccf607/docs/model-file/drama3.md).

What each part computes in: [precision](../precision/drama-3.md).

## Memory and cards

- **RAM:** all experts, 16.9 GiB, page-locked, plus the Python runtime.
- **VRAM:** the other weights, the codebook decoder and the codec come first. The rest holds copies of each layer's most used experts,
  the same number for every layer: on the 16 GB card with 14.7 GiB free at the start, 99 of 256 for a Python session and 105 for
  the command with short texts. One more a layer takes 68 MiB. The start logs the number.
- **Missing experts:** one that is used often enough is copied over PCIe in place of the least used copy. The processor computes the
  others from RAM, on all its cores. Uses count half as much after 100 rows (32 with `--no-cpu-experts`), so the copies follow the text,
  voice and language. Prompt rows run on the GPU alone, up to 512 together.
- **Batches:** each text needs VRAM for its own state, which leaves room for fewer experts. The amount grows with `--max-frames` and with
  texts long enough for several chunks. An expert that several texts use is copied or computed once for all of them.
- **Less VRAM:** with room for fewer than 8 experts a layer the GPU reads them over PCIe in place, which is much slower. If all fit, they
  all stay in VRAM. Neither end was measured.
- **One card.** No second GPU.

## Speed

RTX 5070 Ti at 300 W (driver 621.47), Ryzen 9 5900XT with DDR4-3600, PCIe 4.0 x16, Windows 11, revision `07f70c22c`, 101 of 256
experts a layer in VRAM. One open Python session for each half of a column, in the order on, off, off, on:

| | Processor's share on (default) | GPU only |
| --- | ---: | ---: |
| Short texts, whole request | **3.2x real time** | 2.9x |
| 28 s passage, whole request | 3.5x real time | 3.3x |
| Short texts, generation alone | 84.7 frames/s (3.9x real time) | 76.9 (3.6x) |
| Short texts, first piece of sound | 0.31 s | 0.33 s |
| Short texts, text to WAV | 1.42 s for 4.4 s of speech | 1.58 s for 4.4 s |
| 28 s passage, text to WAV | 7.8 and 8.0 s | 8.5 and 8.5 s |
| Experts copied a row, computed by the processor | 24.0, 30.7 | 52.7, 0 |

- **Short texts:** medians over 100 takes, the [ten texts](../precision/drama-3.md#speech-checks) with seeds 40 to 49, after one take to
  warm up. Single takes ran at 66 to 91 frames/s.
- **Whole request** is seconds of speech over the time from the text to the finished WAV, with the model loaded. Single short takes ran
  at 2.0 to 3.5x with the processor's share. The shorter the text, the more its prompt weighs.
- **Generation alone** counts the codec and the silence checks, not the prompt, which takes about 0.2 s for a short text.
- **Not in the table:** opening the session takes 16 s from an NVMe SSD. The first take of a session is slower, about 4 s for a text
  that later takes 2 s, as the CUDA graphs are recorded then.
- **The processor's share depends on the text and the machine.** Over 30 takes of six short English sentences it gained almost nothing,
  76.4 against 75.7 frames/s. It needs a processor that reads RAM faster than the GPU does over PCIe.

### Several texts at once

The command with 16 texts of 8 to 13 s each, about 3 minutes of speech, on the same computer with the processor's share. One run for
each row, from the first prompt to the last piece of sound, without loading the model:

| `--batch` | All texts together | Each single text | Experts a layer in VRAM |
| ---: | ---: | ---: | ---: |
| 1 | 3.5x real time | 3.5x | 105 |
| 2 | 4.7x | 2.4x | 104 |
| 4 | 5.6x | 1.5x | 100 |
| 8 | 5.9x | 0.8x | 92 |

The [HTTP server](#http-server) at its default of 4, with 87 experts a layer in VRAM: ten requests for texts of about 24 s, four at a time,
ran at 4.9x together and 1.3x each, from the first request to the last answer. Four of them one at a time ran at 3.3x.

The more texts run together, the slower each one is, prompt included. With 8, each one takes longer to make than to hear. The gain needs
enough texts to keep the batch full.

## Limits

- **A seed repeats its take only with `--no-cpu-experts`.** The processor rounds activations to 8 bits, and which experts it gets depends
  on the free VRAM and on the texts spoken before.
- **Quality against Fish's own runtime is not measured**, nor scored by listeners: [what was checked](../precision/drama-3.md#speech-checks).
- **Linux is not tested.** Neither is any other GPU, nor the DGX Spark.
- **English, Spanish and Mandarin** are the only languages tried.
- **Fish's tags** reach the model unchanged. In 30 takes with the ten tags that the Voices page offers, none was read aloud and
  `<whisper>` whispered each time. How good the other sounds are was not evaluated.
- **License:** the model and any pack made from it are under the Fish Audio Community License. Among other terms, commercial use needs a
  yearly revenue below USD 500,000, a hosted service needs a separate agreement, and the speech may not be used to train other speech
  models. This is no legal advice: read `LICENSE` in the release or `license/LICENSE` in the pack.

## Test

With the pack and the Fish environment, on an idle GPU:

```powershell
$env:BASALT_DRAMA3_PACK = (Resolve-Path $pack).Path
$env:BASALT_DRAMA3_PYTHON = (Resolve-Path $py).Path
ctest --test-dir build -C Release -R '^qwen35_drama3_' --no-tests=error --output-on-failure
.\build\Release\qwen35_moe_parity_test.exe $pack 256
```

- `qwen35_drama3_pack_test`: the speech sections and the geometry, on the processor.
- `qwen35_drama3_session_test`: a known first code, and bitwise agreement of token ids, embeddings, single rows, long prompts and texts
  that run together, on host and CUDA buffers.
- `qwen35_drama3_speech_test`: retries, the web console, the HTTP server, the codebook decoder against Fish's code, whole WAV files, and
  a kept voice against a fresh one in a batch.
- `qwen35_moe_parity_test`: experts copied from RAM or computed by the processor against the same ones resident in VRAM.

Without the two variables the first three are skipped. The retry, console and server tests alone need no pack:

```powershell
& $py -B -m unittest discover -s tests/models/qwen35 -p "drama3_*.py"
```
