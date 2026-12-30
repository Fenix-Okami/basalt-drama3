# Fish Audio Drama 3 on Basalt

Built with Fish Audio.

Run offline speech synthesis on one Blackwell GPU. The `.basalt` file holds the native Qwen3.5
MoE backbone, the tokenizer, all 192 BF16 codebook decoder tensors, configuration, waveform
codec, license and notice. After conversion the original checkpoint folder can stay offline.
The speech command requires the Basalt library and the Fish Speech Python environment below.
It has no chat server dependency.

## Synthesize

Run from the repository root in PowerShell with an idle GPU. Use new output filenames.

```powershell
$py = '..\Speech\envs\drama3\Scripts\python.exe'
$pack = '..\Speech\models\Drama-3-NVFP4.basalt'
& $py -m src.models.qwen35.drama3 --model $pack --seed 42 `
  --text "The sun is shining, and it's a beautiful day." --out .\sun.wav
```

For several independent files, repeat `--text` and `--out` in order. This shares one load of the
backbone and codebook decoder. Each text gets its own history and starts at the specified seed.
The waveform codec stays loaded during generation so that the command can detect stalls.

```powershell
& $py -m src.models.qwen35.drama3 --model $pack `
  --text 'Good morning.' --out .\morning.wav `
  --text 'Good night.' --out .\night.wav
```

Within one text, Fish speaker tags `<|speaker:0|>` through `<|speaker:15|>` identify turns.
Speaker changes start new chunks. Fish carries recent audio and text into the next prompt.
These tags do not specify a reference voice. The CLI and `SpeechSession` use Fish's reference
sampler with temperature 1, top-p 1, no top-k cap and a main-token epsilon cutoff of 0.001.
Repeated main-token draws use the most likely replacement. The sampler restricts residual
codes to the codec's vocabulary.

The default limit is 600 frames (about 28 seconds) per attempt. Set `--max-frames` or
`SpeechSession(max_frames=...)` to any integer from 1 to 2048. If a chunk reaches the
limit, ends without audio or contains four seconds of continuous near-silence, the
generator discards that take and retries the chunk in two parts at the sentence
boundary nearest its midpoint. A split must leave at least three letters or digits on
each side, so short greetings keep their context. With no safe boundary the generator
retries the chunk intact. Each part gets one attempt with its own reproducible seed.
Only completed turns enter the history. If recovery fails, the error includes the request,
chunk, seed and stop reason. No WAVs from that generation batch are written.

After about five seconds of generated audio, the decoder checks the last six seconds
roughly once per second. It also checks each completed chunk before accepting it.
The detector treats a 20 ms interval as quiet below 10% of the speech level, estimated
from the loudest second. A deliberate long pause can trigger a retry.

Listen for long pauses and skipped words. The model can emit an end token after speaking
only part of the text. Neither the CLI nor the session runs a speech recognizer.

Each frame contains one semantic code and nine residual codes. The codec produces 2048 samples
per frame at 44,100 Hz, mono PCM16. Divide the reported decode frames per second by 21.53
to get the fraction of real time. Decode timing includes in-flight silence checks.
Prompt processing, final waveform synthesis, retries and startup take additional time.
Use `Measure-Command` around the whole command for wall time.

## Keep the model loaded between requests

For text arriving one line at a time in a Python application, open a `SpeechSession` in the
Fish environment. Each call finishes its WAV before returning. Use one caller at a time.

```python
from src.models.qwen35.drama3 import SpeechSession

with SpeechSession("../Speech/models/Drama-3-NVFP4.basalt") as speaker:
    speaker.speak("Did you hear that?", "question.wav")
    speaker.speak("It was just the wind.", "reply.wav")
```

The first call warms the CUDA graphs. The session reserves room for the waveform codec
and a full dialogue prompt, so fewer expert layers may fit on the GPU. Each call resets
the history and seed. Pass both speaker tags in one call to carry dialogue history.
Exiting the context releases the model and codec.

## Windows build and runtime

Start with the [build prerequisites](../building.md). These commands use Visual Studio 2026
Build Tools, CUDA 13.5 and the release preset for SM120. Use the Visual Studio developer shell
with CMake on the path.

```powershell
cmake --preset release -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen35moe `
  -DBASALT_BUILD_DRAMA3=ON -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF
cmake --build build --config Release --parallel 8 --target basalt-drama3 `
  qwen35_drama3_pack_test qwen35_drama3_session_test qwen35_moe_parity_test
```

The command loads `bin\basalt-drama3.dll`. Keep the Fish Speech and converter environments
separate. For a new speech environment on Windows x64, install the CUDA PyTorch wheels and
the [pinned Fish source](https://github.com/fishaudio/fish-speech/tree/0f8a12e8a651062fdee9c33a894bdccd3a8513f1).
Use the source tree because the runtime needs both the model modules and the DAC YAML file.

```powershell
$envDir = '..\Speech\envs\drama3'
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
& $py -m src.models.qwen35.drama3 --help
```

## Source checkpoints

Both community conversions of [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) use
ModelOpt `W4A16_NVFP4` for the routed experts. The remaining tensors, including the audio decoder, use BF16.
The sizes below cover the safetensors shards. Each version uses the same 1.87 GB codec and tokenizer.

| Role | Pinned checkpoint | Experts per layer | Active | Shards | Weight size |
| --- | --- | ---: | ---: | ---: | ---: |
| Full model | [Full](https://huggingface.co/dangvansam/drama-3-nvfp4/tree/386b159c3aae0fe0626076b3cc60079d40ea60b7) | 256 | 8 | 6 | 23.8 GiB |
| Comparison | [Pruned](https://huggingface.co/dangvansam/drama-3-pruned-192e-nvfp4/tree/70e28ae228ef87450436b3c2ecafe0c3a4af30e1) | 192 | 8 | 5 | 19.5 GiB |

The [pruning method](https://huggingface.co/dangvansam/drama-3-pruned-192e-nvfp4#what-changed) uses routing
statistics from Vietnamese sentences. Use the full model first and check the transcript of any pruned output. Keep each checkpoint's `LICENSE` and `NOTICE` with its files.

## Stage and verify the full model

From the repository root in PowerShell, set `$dir` to a separate model directory. These commands use the Hugging Face
CLI. They only download and hash files. The pinned revision has 16 runtime and attribution files at its root.

```powershell
$repo = 'dangvansam/drama-3-nvfp4'
$rev = '386b159c3aae0fe0626076b3cc60079d40ea60b7'
$dir = '..\Speech\models\drama-3-nvfp4'
hf download $repo --revision $rev --local-dir $dir --exclude '*/*' --exclude '.gitattributes'
hf cache verify $repo --revision $rev --local-dir $dir
```

Expect 16 matches, including all six shards, the index, configuration, tokenizer, template and `codec.pth`.
The CLI may report the excluded subdirectories and `.gitattributes` as missing and its own `.cache` files
as extra. A hash mismatch or a missing checkpoint file needs investigation. The converter checks the pinned codec digest before copying it.

## Convert and test

The converter recognizes `fish_omni` in `config.json`. It checks the shard index, geometry,
special tokens, tower and codec. Use a separate converter environment with Basalt's locked
dependencies. The dry run checks the checkpoint without writing a pack.

```powershell
uv sync --locked --group test --python 3.12
$convert = '.\.venv\Scripts\python.exe'
$dir = '..\Speech\models\drama-3-nvfp4'
$pack = '..\Speech\models\Drama-3-NVFP4.basalt'
& $convert tools\convert\convert.py --checkpoint $dir --dry-run
& $convert tools\convert\convert.py --checkpoint $dir --workers 6 --out $pack
& $convert -m pytest -q tools\convert\test_checkpoint_drama3.py
```

For the pruned version, use the corresponding pinned checkpoint above, set `$dir` to
`..\Speech\models\drama-3-pruned-192e-nvfp4` and choose `Drama-3-192E-NVFP4.basalt` for the filename.
Keep large weights outside Git. Allow disk space for the original checkpoint and another
23.84 GiB for the full pack or 19.61 GiB for the pruned one.

With `$py` pointing to the Fish environment, run the model tests on an idle GPU.

```powershell
$env:BASALT_DRAMA3_PACK = (Resolve-Path $pack).Path
$env:BASALT_DRAMA3_PYTHON = (Resolve-Path $py).Path
ctest --test-dir build -C Release -R '^qwen35_drama3_' --no-tests=error --output-on-failure
```

The pack test checks the speech sections and geometry on the CPU. The native session test checks
a known semantic prediction and agreement between token IDs, embeddings and cached steps on
host and CUDA streams. The speech test checks recovery, CUDA graph sampling against eager
Fish sampling, and both WAV headers and lengths across reuse.
Listen to the result or transcribe it separately to check the words.

For recovery tests alone, leave `BASALT_DRAMA3_PACK` unset and use the Fish Python environment.
The CUDA graph test will be skipped.

```powershell
& $py -B -m unittest discover -s tests/models/qwen35 -p drama3_reliability.py
```

For the 256-expert pack, run the routed expert test on an idle GPU. It compares single rows
staged from mapped RAM with a batch using the same experts already resident in VRAM.

```powershell
.\build\Release\qwen35_moe_parity_test.exe $pack 256
```

## Model interface

The [converter](../../tools/convert/checkpoint_drama3.py) preserves the original E2M1 codes,
per-16 UE4M3 scales and FP32 matrix scales of every routed projection. It reorders them into
Basalt's gate, up and down layout and adds 128 zero bytes per expert to reach the 1,769,616-byte
stride. The backbone uses Q8_0 projections, BF16 token embeddings and an FP8 output head.
The [Qwen3.5 MoE engine](qwen36-35b-a3b.md) places as many expert layers as fit in VRAM
and maps the remaining layers in system RAM. For each of these layers, the speech decoder
gathers just the eight selected expert blobs into a 13.5 MiB region of the unused prompt
workspace. It runs the same W4A16 products from these slots, then reuses them for the next
layer. Routing and the gather stay inside the native CUDA graph. Leave enough free RAM for
the mapped layers and the audio runtime.

The [native API](../../include/basalt/models/qwen35/drama3.h) adapts the
[Basalt-ERIS interface](https://github.com/Fenix-Okami/Basalt-ERIS/blob/ca446fdc06ad450278e8c765724c0efa10ccf607/docs/model-file/drama3.md).
Each prefill resets the 40-layer hybrid decoder. It returns normalized 2048-wide hidden rows
and the last row's 4097 logits, ordered as EOS followed by semantic IDs 248099 through 252194.
Each step takes one embedding with audio feedback. The [speech command](../../src/models/qwen35/drama3.py)
uses Fish's tokenizer and PyTorch codebook decoder to produce that feedback. A separate CUDA
graph replays the codebook decoder with a masked attention cache sized for the current
sequence. Capture preserves the sampling state and replay checks the logits from every head.
The command verifies the embedded codec digest, loads weights only and uses the installed
Fish configuration to decode PCM.
