# Development

Run commands from the repository root. The application currently resolves palette
files and neural weights relative to the working directory.

## Environment and checks

Activate an environment with the project dependencies and run the following checks.

```powershell
python -m unittest discover -s tests -v
python -X utf8 dither_pie.py --help
python dither_pie.py --example-config
```

Run `python -X utf8 tools/ci_tests.py` to reproduce the CI groups locally.
Both suites run even if the first fails. Reports are written under
`__temp__/ci-reports/`. GitHub Actions adds a summary per OS and uploads a
14-day diagnostic artifact on test failure with the combined log, FFmpeg
versions, tracebacks and, when available, screenshots of failing GUI tests.
Window capture runs only on GitHub-hosted runners. New pushes cancel older
test runs for the same branch. Release packaging has its own workflow.

Install `requirements.txt` for the standard runtime, including PyTorch and
torchvision. Use `requirements-core.txt` for a lightweight environment.
Run `python dither_pie.py --download-models` for real neural inference.
The requirements files list dependencies without locking versions. FFmpeg and
ffprobe are external executables required for video processing. Numba is optional;
the dithering library falls back to its Python implementations when unavailable.

The tests generate small images in temporary directories. They cover all dithering
modes, alpha preservation, palette masking, CLI image processing and validation,
frame workers, command-line entry points, and GUI helpers. Preview workflow tests
use simulated widgets and slow background jobs; they check Apply/Cancel and
settings changes without opening windows. When FFmpeg and ffprobe are available,
the video tests generate tiny clips to check streaming, audio/subtitles, rotation,
variable and fractional rates, interruption, and cleanup. They do not download
weights or process the user's media.

Visual GUI behavior and actual neural inference still require separate checks.
The neural video test uses a substitute model to verify model reuse and scheduling;
it does not validate model weights or GPU behavior.

## Module ownership

| Module | Responsibility |
| --- | --- |
| `dither_pie.py` | Select CLI or GUI entry point |
| `models/verify_models.py` | Check neural model weights with `python -m models.verify_models` |
| `ditherpie/recipes.py` | Portable presets and recipe validation |
| `ditherpie/render_engine.py` | Render requests and palette generation |
| `ditherpie/dither_cli.py` | Arguments, logging, batch orchestration, and CLI output |
| `ditherpie/processing_config.py` | Load and validate processing jobs; detect input mode |
| `ditherpie/config_manager.py` | Persistent GUI preferences and recent files |
| `ditherpie/dithering_lib.py` | Dithering strategies, palette reduction, gamma, and alpha handling |
| `ditherpie/pixelization.py` | Shared regular/neural pixelization used by images and video |
| `ditherpie/neural_runtime.py` | On-demand PyTorch for packaged releases; inactive in a checkout |
| `ditherpie/updates.py` | New-version notice and in-place update for packaged releases, from their `VERSION` file; inactive in a checkout |
| `ditherpie/pixel_snapper.py` | Still-image grid recovery, color reduction, and dominant-cell sampling |
| `ui/pixel_snapper.py` | Snapper settings and preview lifecycle |
| `ditherpie/video_processor.py` | Frame processing, multiprocessing, and FFmpeg orchestration |
| `ditherpie/video_snapper.py` | Clip-wide fractional grid/palette analysis and reusable frame plans |
| `ditherpie/gif_processor.py` | Bounded GIF export with shared palettes, timing, looping, and transparency |
| `ui/modern/app.py` | Main window, application state and preferences |
| `ui/modern/operations.py` | Background jobs and image/video export |
| `ui/modern/palette_panel.py` | Palette browsing, import and swatch generation |
| `ui/image_view.py` | Editor and Snapper image display helpers |
| `ui/pixelization_editor.py` | Pixel editor canvas and dialog |
| `ui/palettes.py` | Palette widgets and palette creation dialogs |
| `ui/modern/viewer.py` | Main canvas, zoom, pan and before/after comparison |
| `ui/preview_jobs.py` | Latest-request preview scheduling, independent of Tk |
| `ditherpie/utils.py` | Palette storage/import and file-format helpers |

Use `python dither_pie.py` for the desktop and add arguments for the CLI.
Existing desktop shortcuts can also use `dither_pie_gui.py`.

Scripts that imported processing modules from the repository root now need
the `ditherpie.` prefix. For example, use `from ditherpie.dithering_lib import DitherMode`.
Keep `ditherpie/__init__.py` lightweight so importing one module does not
initialize the GUI or load optional neural dependencies.

Processing-job configuration and GUI preferences are separate concerns: the former
describes a requested operation, while the latter stores interface state and defaults.
Do not make processing validation depend on a running window or CLI logger.

## Reliability behavior

- Neural pixelization checks free memory before each run, since the network
  works at four times the shorter edge. The per-megapixel figures in
  `ditherpie/pixelization.py` were measured on CPU and on an RTX 3060. On
  Windows a GPU run may spill into system memory, so both count there.
- Palettes remain in sRGB. Gamma processing uses floating-point linear values until
  final encoding, preserving the selected palette's exact RGB values and alpha.
- Previews allow one active job and one replaceable pending request. Workers never
  access Tk; the UI thread polls results and rejects stale work. Apply waits for
  the selected result, and closing the dialog invalidates outstanding work.
- Job validation normalizes integer strings, rejects fractions/booleans as integer
  settings, and requires pixelization sizes of at least 2. Validation leaves the
  caller's configuration unchanged.
- Batches return success only when all files succeed. Interruption stops the batch
  and propagates to the CLI's exit code 130; partial failure exits with code 1.
- Video metadata comes from named ffprobe JSON fields, including exact rational
  frame rates and displayed dimensions after rotation. Invalid essential metadata
  produces an error instead of invented values.
- Video frames flow through FFmpeg pipes in bounded batches. One CPU worker pool
  is reused per video; neural inference stays in the calling process with one model.
  The batch limit targets at most 64 MiB of input/output pixel payloads (or one frame
  if larger); process overhead and algorithm workspaces are additional.
- Video input with variable frame timing is resampled to its average frame rate.
  Constant fractional rates are preserved exactly. Original variable timestamps
  are not retained. Audio/subtitles are copied when the destination container
  supports their codecs, trimmed to the rendered video duration.
- Only compressed intermediate video and mux output are staged on disk. The output
  is replaced after success. Failed frames fail the operation instead of silently
  substituting frozen frames. Errors and interruption reap workers/FFmpeg and remove
  staging files, preserving an existing destination.

Keep future behavior changes separate from structural moves and add a regression
case for each fix.

## Release builds

A release is a private Python (python-build-standalone), a copy of the
tracked source and a launcher. The source is not changed for packaging.
Everything release-specific is switched on by `DITHER_PIE_HOME`, which only
the launcher sets. It names the folder for settings, palettes, weights and
PyTorch. Without it the code behaves as a plain checkout, and
`tests/test_neural_runtime.py` checks that.

```powershell
python tools/build_release.py                # build and test for this platform
python tools/build_release.py --neural-test  # also download PyTorch and the weights, run a neural job
```

The script builds under `__temp__/release-*/`, copies the result into a
path with spaces and runs `tools/launch.py --offline-test` there. On
Windows it compiles `tools/launcher/launcher.c` with the Visual Studio C++
build tools. Pass `--no-launcher` to write a `.cmd` instead. Linux needs a
display, for example `xvfb-run`.

Pushing a tag such as `v1.2.0` runs `.github/workflows/release.yml`, which
builds on Windows, Linux and macOS and publishes the files. Windows and
Linux must pass. macOS is attached when it builds. Run the workflow manually
for a dry run that only uploads artifacts.

PyTorch is not bundled. `requirements-neural.lock.json` pins the wheels a
release downloads on demand, by URL, size and SHA-256. It has a CPU build
for each platform and a CUDA build for Windows and Linux, offered when
`nvidia-smi` reports a GPU. To move to a newer PyTorch edit the versions at
the top of `tools/lock_neural.py`, run it on Windows, run
`python3 tools/lock_neural.py linux-x64-cuda` on Linux or WSL, and then
`python tools/build_release.py --neural-test`. pip downloads every wheel to
hash it, several GB for the GPU builds. The GPU build stays on CUDA 12
because CUDA 13 needs a 580-series driver and drops older cards. The
`--neural-test` run installs the GPU build when the machine has an NVIDIA
GPU, and the CPU build otherwise. The bundled Python version
and its hashes are constants at the top of `tools/build_release.py`. Keep
its minor version equal to `python` in the lock file.

## Additional checks

Test on a real desktop for multi-monitor scaling and native window behavior.
The automated video tests use a substitute for neural inference. Test real
inference separately with PyTorch, torchvision and both verified model files.
See [the audit](audit.md) for measurements and remaining work.
