# What this fork changes

basalt-drama3 is [Basalt](https://github.com/jesdga95/basalt) at commit
[`f06297c55`](https://github.com/jesdga95/basalt/commit/f06297c55) of 2027-01-01, after 0.12.0, with speech synthesis by
[Fish Audio Drama 3](models/drama-3.md) added. No model of Basalt is removed.

`main` keeps every Basalt commit and its author. Every change of this fork is a commit on top that can be read by itself:

```sh
git log f06297c55..origin/main
git diff f06297c55 origin/main --stat
```

Until 2027-01-01 `main` started from one commit with all of Basalt's files. That version is kept as `main-snapshot` and gets no updates.
A clone of it can't pull the new `main`: clone again.

## Added

| Part | Where |
| --- | --- |
| Speech command and Python session | [drama3.py](../src/models/qwen35/drama3.py) |
| Library `basalt-drama3`: C interface to the backbone and the codebook decoder | [drama3.h](../include/basalt/models/qwen35/drama3.h), `src/models/qwen35/drama3.cpp`, `drama3_tower.cu` |
| HTTP speech endpoint whose requests share a batch | [drama3_server.py](../src/models/qwen35/drama3_server.py) |
| Drama 3 in the web console: the page, its state stream, the requests and the expert map | [drama3_console.py](../src/models/qwen35/drama3_console.py), `drama3_map` and `drama3_load_progress` in the library |
| Saved voices: the folder, its routes and the console's Voices page | [drama3_voices.py](../src/models/qwen35/drama3_voices.py), `serve/web/voices.js` |
| Converter for Fish's release | [checkpoint_drama3.py](../tools/convert/checkpoint_drama3.py) |
| Rows of embeddings in, hidden rows and scores out, for a model that is not a chat model | `src/dense/forward_features.cpp` |
| The processor's share of the missing experts | `src/dense/host_experts.cpp` |
| Tests | `tests/models/qwen35/drama3_*`, `tools/convert/test_checkpoint_drama3.py`, cases in the `qwen35moe` and kernel parity tests |

The library is built only with `-DBASALT_BUILD_DRAMA3=ON`, off by default.

## Changed in shared code

These reach beyond Drama 3 and are in every build that has the model named:

- **`qwen35moe`, so [Qwen3.6-35B-A3B](models/qwen36-35b-a3b.md):** experts that do not fit in VRAM stay in page-locked RAM, whole layers
  of them, where Basalt refuses to start. `--gpu-plan` counts them the same way. Tested with the Drama 3 pack and the placement test, not
  with a Qwen3.6 pack.
- **Q8_0 rounding in every converter:** a block whose FP32 scale is subnormal is written as zeros, without dividing by that scale. Its
  FP16 scale was zero before too.
- **`src/dense` and `moe_ffn.cu`:** the entry points for the features above. A session that does not ask for feature rows takes Basalt's
  paths.

## Checked

On Windows 11 with an RTX 5070 Ti:

- The build of `qwen35moe` with the Drama 3 library, its three test programs, the routed expert test on the Drama 3 pack, and the engine
  tests that build holds, on the processor and on one GPU. Tests that need another pack or a second GPU were skipped.
- The Python tests of the server, the converter and the tools, and the tests of the web console. Six Python tests fail on that computer,
  the same six as in Basalt at the commit above.
- After taking in that commit: 22 takes with `--no-cpu-experts` are the same to the last bit as before, at the same speed.
- The source checks `check_file_lines`, `check_heavy_headers`, `check_stderr_logging`, `check_model_layering`, `check_cu_includes`,
  `check_platform_boundary` and `check_changelog`.

Not checked: a default build with all models, any other Basalt model, the server and web console with one, Linux, Arm64, and the source
checks that need `objdump` or a Ninja build. GitHub Actions is turned off in this repository. For anything but Drama 3, use Basalt
itself.

## Origins

- The Drama 3 interface comes from [Basalt-ERIS](https://github.com/Fenix-Okami/Basalt-ERIS), the expert placement in RAM and the rest of
  the Drama 3 work from [Basalt-SOTERIA](https://github.com/Fenix-Okami/Basalt-SOTERIA). That fork also runs MiniCPM-o, which is left out
  here.
- The codebook decoder's kernels are adapted from [drama-rs](https://github.com/apiplant/drama-rs) (Apache-2.0). Notices:
  [THIRD_PARTY_LICENSES](../THIRD_PARTY_LICENSES).
- The commits were written with AI coding tools, named in each commit's `Co-Authored-By` lines.

## Take in a newer Basalt

```sh
git remote add upstream https://github.com/jesdga95/basalt.git
git fetch upstream main
git switch main
git merge upstream/main
```

Conflicts are most likely in the README, `src/dense` and `src/models/qwen35`. Then rebuild and run the [Drama 3 tests](models/drama-3.md#test)
and the parity tests, and update the commit at the top of this page.

Don't use **Sync fork** on GitHub for this. Its update skips the tests, and it can offer to discard the fork's commits.
