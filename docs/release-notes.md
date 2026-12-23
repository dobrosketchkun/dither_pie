# Dither Pie desktop update

## Try it

1. Drop a file on the canvas or paste an image with Ctrl+V.
2. Apply Game Boy DMG from Source → Processing presets.
3. Open Dither → Browse algorithms and pick a mode in each pane.
   Use the wheel to zoom and drag to pan both panes together. Choose 1:1
   for actual pixels or Fit to frame the entire image.
4. Apply a mode and right-click a detail to inspect it at actual size.
5. Open Processing history to restore an earlier result or export variations.
6. Press Ctrl+C to copy the current view. Save an edited preset to reuse it
   with another image, the batch dialog or the CLI.

## Changes

- Start a still-image batch directly from a saved or built-in preset. Review
  files, settings, destination and naming before starting. Output options
  include PNG, lossless WebP and TIFF.

- Open images and videos directly from the empty canvas.
- The gallery finishes its layout before appearing and renders only the
  algorithms on screen. Draft sheets still include all requested modes.
- Settings and custom palettes use staged writes. Failed changes can be
  retried. Move aside or repair malformed files before saving again.
- Still export, draft previews and large-image downsampling run in workers.
  Changing a setting discards outdated work. The history cache keeps up to
  24 completed revisions with an estimated 192 MiB image budget per session.
- The palette studio can pin colors during regeneration, sort and edit
  swatches, merge near matches, and exchange HEX, GPL, ACT and PNG strips.
- Eight experimental modes bring the total to 21. Color matching offers
  RGB, linear RGB, CIELAB and OKLab. The Yliluoma and Knoll variants use
  bounded approximations. The default algorithm and existing modes remain.
- Timeline controls include source scrubbing, a short processed preview,
  clip palette sampling, in/out points and local encoder detection.
- GIFs preserve variable delays. Animated PNG, WebP and numbered PNG
  outputs are silent. Sequences include millisecond timing metadata.
  MP4 uses a constant rate, copying compatible audio and subtitle streams.
- Standard installations include PyTorch and torchvision. The desktop asks
  before downloading missing or damaged neural models from Hugging Face.
  Downloads support cancellation, resume and SHA-256 verification. Use
  Preferences → Neural models to manage them or run `python dither_pie.py
  --download-models` before CLI jobs. Existing model directories still work
  with `DITHER_PIE_WEIGHTS`.
- Ready-made downloads for Windows, Linux and Apple Silicon Macs contain
  their own Python. They leave out PyTorch and offer to install it the
  first time you use neural pixelization: the NVIDIA GPU version where a
  GPU is found, or the smaller CPU version. Settings, palettes,
  weights and PyTorch are kept when you update. See the README's Download
  section. The PyInstaller build script is gone.
- Lists scroll with a touchpad and by holding the wheel button and moving
  the pointer. Before, a touchpad did nothing on Windows, and on macOS and
  Linux downloads neither the touchpad nor the wheel scrolled a list.
- A download shows a button in the top bar when a newer version has been
  published. It offers to update in place (download, check, restart into
  the new version, keeping settings, palettes, models and PyTorch) or to
  open the downloads page. Preferences can
  turn the check off. A clone never checks.

- Neural pixelization declines a size that cannot fit in free memory or
  video memory and suggests one that does. Before, such a run could swap
  until the computer stalled.

## Limits

Gallery drafts are previews. Diffusion, scale-dependent patterns and fine
detail can change at full resolution. History is local to the open session.
Manual painting and grid corrections need a flattened source for portable
recipes. Batch cancellation finishes the current still first. Video cancellation
can wait for the current decode, inference or encoding call. Hardware encoder
availability depends on the local driver, FFmpeg build and output dimensions.

## Reproducibility

Run `python -X utf8 -m unittest discover -s tests -v` in an interactive
desktop session. Run `python tools/benchmark.py` from a fresh process for
startup, two image loads, panel switching, preview, video throughput and
peak process memory. Add `--output report.json` to keep a result.
`python tools/benchmark.py --gpu` compares one- and two-neighbor queries
including transfers and tie resolution. It checks exact CPU parity. The
first CUDA query includes initialization. With DITHER_PIE_CUDA=1, the
optional CUDA test also compares complete RGBA results for nearest-color,
Bayer and blue-noise output. Run `python tools/benchmark.py --cancel`
to measure pool cleanup from a cancellation callback through return and
verify that an existing destination remains intact. Repeat timings with the machine
idle before comparing revisions.

The CI workflow runs the suite on Windows, macOS and Linux. Pushing a
version tag builds, tests and publishes the downloads for all three.
