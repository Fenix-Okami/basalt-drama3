# Fish Audio Drama 3 pack

The pack (`Drama-3-NVFP4.basalt`, 23.84 GiB) is built from Fish Audio's release alone
([fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3/tree/9718202c34c295af2c12a665b715f2669797a2c3), revision
`9718202c34c295af2c12a665b715f2669797a2c3`, Fish Audio Community License), whose weights are of October 29, 2026.
Nothing is pruned: all 256 experts of each of the 40 layers are kept, and only their precision changes.
[checkpoint_drama3.py](../../tools/convert/checkpoint_drama3.py) is what `convert.py --checkpoint` runs on a directory whose
`config.json` says `fish_omni`. The built pack is on [Hugging Face](https://huggingface.co/Fenix-Okami/Drama-3-Basalt), SHA-256
`a274d5813366585f16fe7727e3768a18c05655b9fa669024a91cf2cf9c78cac3`. How to run it: [guide](../models/drama-3.md).

## Convert

The release takes 36.9 GiB, its codec another 1.87 GB. From the repository root in PowerShell, with the Hugging Face CLI and `uv`:

```powershell
$rev = '9718202c34c295af2c12a665b715f2669797a2c3'
hf download fishaudio/drama-3 --revision $rev --local-dir ..\drama-3\release --exclude '.gitattributes'
hf cache verify fishaudio/drama-3 --revision $rev --local-dir ..\drama-3\release

uv sync --locked --group test --python 3.12
New-Item -ItemType Directory -Force models | Out-Null
.\.venv\Scripts\python.exe tools\convert\convert.py --checkpoint ..\drama-3\release --dry-run
.\.venv\Scripts\python.exe tools\convert\convert.py --checkpoint ..\drama-3\release --workers 6 --out models\Drama-3-NVFP4.basalt
```

`hf cache verify` should report `checked=24`. It may list `.gitattributes` as missing and its own `.cache` files as extra. A hash
mismatch or another missing file needs a new download. The dry run checks the release and writes nothing. The conversion runs on the
processor and took 12 minutes with 12 workers on a 16-core Ryzen 9 5900XT. After it, the release can be deleted: the pack holds
everything the speech command reads.

## Only this release

Fish's first release has the same tensor names, shapes and configuration but other weights, so the converter hashes the release's
one-dimensional tensors, of which every shard holds some, and refuses any other weights. It also refuses another codec, geometry,
tokenizer layout or special token, and it does not read community NVFP4 conversions.

To move to a newer release, set `NAME`, `REVISION` and `WEIGHTS_SHA256` in the converter, then convert and run the
[tests](../models/drama-3.md#test). The refusal prints the digest it found.

## What the file holds

| Part | Release | Pack |
| --- | --- | --- |
| Routed experts of the 40 layers (256 a layer, 8 used) | FP8 (E4M3), one scale per 128 x 128 block | NVFP4, 16.88 GiB |
| Attention, GDN and shared-expert projections | BF16 | Q8_0 |
| Output head | BF16 | F8_E4M3 with an FP32 scale per row |
| Token embedding, routers, shared-expert gates | BF16 | BF16, as stored |
| Norms and the other small tensors | BF16 | F32, widened without rounding |
| Codebook decoder, 192 tensors | BF16 | BF16, as stored (2.28 GiB) |
| Waveform codec | `codec.pth` | the same file |

The experts are rounded twice: by Fish from its own weights to FP8, and here from FP8 to NVFP4. Fish publishes no BF16 experts. What
each rounding costs: [precision](../precision/drama-3.md).

## Sections

- `experts`, `experts.layout`: the experts in the `qwen35moe` form of the [Qwen3.6-35B-A3B pack](qwen36-35b-a3b.md): gate, up and down
  with one FP32 scale a matrix and a UE4M3 scale per 16 values, chosen for the least squared error. 128 zero bytes bring an expert to
  its 1,769,616-byte stride.
- `gguf`: the rest of the backbone under Basalt's `qwen35moe` names.
- `fish/tower.safetensors`: the codebook decoder. The speech command [rounds it to INT8](../precision/drama-3.md) at load.
- `fish/codec.pth`, `fish/tokenizer.json`: the release's files, unchanged. `fish/config.json` is the release's configuration with the
  experts' new format.
- `tokenizer/*`: the vocabulary, merges, token types, tokenizer file and chat template.
- `license/LICENSE`: Fish's license. `license/NOTICE`: the attribution it requires and what was changed. The release has no notice
  file, so the converter writes it.
- `meta`: the settings, the tensor table, the sources with a fingerprint of each shard, and `fish_omni` with the special token ids.

Keep both license sections, and "Built with Fish Audio", with any copy of the pack that you share.

## Verify

Every section has a SHA-256 in the pack. The speech command checks those of `meta`, the codebook decoder, the configuration and the
tokenizer each time it opens a pack, and the codec against a pinned digest. It does not hash the backbone or the experts. After
copying a pack, check every section. This prints `[]` when all of them match:

```powershell
.\.venv\Scripts\python.exe -c "from tools.model_file import ModelFile as M; f = M(r'models\Drama-3-NVFP4.basalt'); print([n for n in f.names() if not f.verify(n)])"
```

`convert.py --verify` does not take this pack.

`tools/convert/test_checkpoint_drama3.py` converts a small synthetic release, reads every section back, and checks that other
weights and incompatible inputs are refused:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tools\convert\test_checkpoint_drama3.py
```
