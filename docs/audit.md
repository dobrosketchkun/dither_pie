# Dither Pie audit

Reviewed on Windows against local commit `4b8d916`. The review covers the desktop
application, CLI, configuration, palette algorithms, Snapper, video and GIF
pipelines, and neural inference. The timings below are local measurements.
They describe individual operations, not full application throughput.

## Findings that affect users

| Area | Observed behavior | Change |
| --- | --- | --- |
| Source safety | A folder job targeting its own input directory could rewrite each original image. A failed encode could leave a partial destination. | The CLI rejects identical image or directory paths. Image saves stage the encode on the destination volume and replace the target only on success. |
| Preview and export | A failed open could leave the previous result marked stale. A save during the first preview could capture the source. | Retain the previous result on load failure, block premature saves and clear render, palette and clip state together on source changes. |
| Editor | Editing the alpha of a derived image could change neural eligibility for the original source. | Keep eligibility tied to source transparency. Include transparency detected on later animation frames. |
| Palette size | Median Cut rounded requests down to powers of two. Empty buckets introduced black. K-means could request more clusters than visible pixels. | Split proportional buckets, cap counts at available colors and return small exact palettes directly. |
| Palette consistency | K-means selected an unseeded sample before fitting with a fixed seed. The preview could differ from the selected swatches. | Seed sampling and reuse swatches for the current source and count. The generated colors can differ from earlier versions. |
| Video | The CLI wrote the first frame to a temporary PNG and converted transparent GIFs to RGB before palette extraction. | Read frames through the clip reader, preserve GIF alpha and apply regular pixelization before palette selection. |
| CLI | Direct calls could fail in the error logger. Redirected help could fail under a legacy Windows encoding. Relative palette paths depended on the launch directory. | Initialize a fallback logger, use UTF-8 for redirected CLI output and resolve reference images from the job directory. |
| Neural inference | The loader allocated a classifier, loaded redundant VGG weights, re-encoded a fixed reference and wrote three PNGs per frame. Failed model loads could poison the singleton. | Use the generator's embedded VGG weights, cache the style code, process PIL images in memory and cache only successfully loaded models by device. |

## Desktop consolidation

The sole desktop window in `ui/modern/app.py` derives directly from CustomTkinter.
The existing design flags and the `dither_pie_gui.py` launcher open it. The old
window, duplicate editor layout, legacy settings and status dialogs, spinner
resource and `gui_components.py` exports are removed. External Python callers
using those old classes must migrate. The GUI and CLI remain separate entry
paths. Existing user preferences, palettes and model files were left on disk.

The modern app no longer hashes full input images for a cache it never read.
Downloads and reference-palette extraction use the worker queue. Progress
updates are coalesced before drawing. Pixel editor sampling, transparency
helpers and Snapper controls remain shared with the desktop.

## Measurements

| Operation | Before | After | Method |
| --- | ---: | ---: | --- |
| Median Cut, 16 colors | 2.44 s | 0.15–0.21 s | Same seeded 800 × 600 RGB array, original reducer from Git and updated reducer in one interpreter |
| Snapper distinct colors | 370 ms | 33 ms | 480,000 seeded RGB triplets, equal sorted arrays, excluding grid analysis |
| Neural model initialization | 34.36 s | 7.55 s | Real local weights, CPU, two Torch threads, one run per version |
| Second neural frame | 1.21 s | 0.59 s | Same 128 × 96 gradient, shorter edge 24, 32 × 24 output |

The neural output matched byte for byte on this fixture. Its raw RGB SHA-256 was
`24834de846c31604fd4a29f981431aeced14355e19737885ecf7a91c199fb27c`.
Initialization includes Python imports and is sensitive to file caching.
More images, devices and resolutions are needed to establish broader parity.

On a 16-logical-CPU machine, querying two neighbors among 16 colors took a
median 1.45 ms with one thread versus 3.64 ms with all threads for 4,096 pixels.
At 262,144 pixels it took 97.1 ms versus 22.6 ms. The query budget now scales
with the input and is divided among frame workers. No end-to-end video speedup
is claimed.

## Verification

The original suite passed 141 tests. The final suite passed 148 tests in
202.7 seconds with Python 3.10 and CustomTkinter 6.0.0 in `general_env_1`.
The counts differ because tests for retired dialogs were removed and new
coverage was added for the surviving desktop, color reduction, output safety,
CLI encoding, model retries and palette paths.

Run `python -X utf8 -m unittest discover -s tests -v` from the repository root.
The suite includes Windows widget checks and FFmpeg integration. Neural video
tests use a substitute model. The real CPU measurements above were separate.
Ruff checks E9, F821, F823, B006, B012 and B023 passed across tracked Python
sources. These checks cover selected bug patterns, not every style rule.

## Remaining risks, in priority order

1. **Neural runtime availability.** In `general_env_1`, even an isolated
   `import torch` fails with Windows error 1114 while loading `c10.dll` or a
   dependency. CPU inference was verified in the existing `whisper_env`.
   In `general_env_2` (Python 3.14.6, PyTorch 2.11.0 with CUDA 12.8), both
   direct inference and the GUI's Neural Pixelize worker produced a 32 × 24
   RGB image on an RTX 3060 Laptop GPU. Long-running neural video processing
   remains unverified.
2. **Settings and palette durability.** `ConfigManager.save` and
   `save_palettes_to_file` still write JSON directly. A failed write can
   truncate the file, and a palette write error is printed without reaching
   the dialog. Stage JSON writes, preserve unreadable originals, and test
   failed writes and retries before changing the persistence behavior.
3. **Large-image responsiveness.** The main canvas resizes images and creates
   Tk photos on the UI thread. Large still-image exports also resize and encode
   synchronously. Measure with large RGBA sources, then move PIL work to a
   bounded worker while keeping Tk object creation on the UI thread.
4. **Cancellation latency.** Video processing checks cancellation at progress
   boundaries. A slow pool batch or blocked subprocess can delay shutdown.
   Test cancellation during decoding, inference, encoding and muxing.
5. **Compatibility and visual QA.** Check the single desktop on mixed-DPI
   monitors and other operating systems. Live Lospec downloads and external
   callers of removed GUI classes were outside the automated checks.
   Review generated palettes on representative artwork before release.
