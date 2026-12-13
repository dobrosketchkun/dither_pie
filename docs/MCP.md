# Local MCP server

Dither Pie runs as a child process of an MCP client over standard input and
output. The client can request PNG previews and export media without starting
the GUI. There is no listening port or Dither Pie API key. A connected client
can receive filenames, settings and image content, so choose a trusted client
and point it at a dedicated folder of trusted media.

## Setup

From the repository root, install the optional SDK into the Python environment
you use for Dither Pie.

```sh
python -m pip install -r requirements.txt -r requirements-mcp.txt
```

You can substitute `requirements-core.txt` for `requirements.txt` if you do
not use neural pixelization. Video requires FFmpeg and ffprobe on the client's
PATH. Neural processing uses already installed weights. Downloads require explicit opt-in. This integration runs from source.

Create your input folder and add some images. Configure a stdio server in
your client. Use absolute paths for the Python executable, repository working
directory and media folders. The output directory is created if missing.

```json
{
  "mcpServers": {
    "dither-pie": {
      "command": "C:/envs/art/python.exe",
      "cwd": "D:/code/dither_pie",
      "args": [
        "-X", "utf8", "-m", "ditherpie.mcp_server",
        "--input-dir", "D:/art/sources",
        "--output-dir", "D:/art/exports"
      ]
    }
  }
}
```

For a client using TOML, the same stdio configuration looks like this.

```toml
[mcp_servers.dither-pie]
command = "C:/envs/art/python.exe"
cwd = "D:/code/dither_pie"
args = ["-X", "utf8", "-m", "ditherpie.mcp_server", "--input-dir", "D:/art/sources", "--output-dir", "D:/art/exports"]
```

The client starts the process. Running the command manually waits for MCP
messages. To check the installation without connecting a client, run
`python -m ditherpie.mcp_server --help` or run the integration tests with
`python -m unittest discover -s tests -p test_mcp_server.py -v`.

By default the server reads saved presets from `config.json` and palettes
from `palette.json` in the working directory. Use `--settings-dir` to select
another desktop settings folder. Both are read-only by default. Optional launch flags
grant additional capabilities.

- `--allow-library-writes` permits adding new names to desktop `palette.json`.
  Close the desktop app before editing its library and reopen it afterward.
- `--allow-model-downloads` enables the model installer. Check the download
  size with diagnostics and ask the user before requesting installation.

## Start with a comparison

> Detect the pixel grid in cactus.png. Compare that estimate with 2, 4 and 6
> pixel cells. Keep the original colors. Show me the results before exporting.

> Inspect three frames of walk.gif. Try a manual 3.5 pixel grid and a
> 16-color Octree palette. Compare it with Median Cut using the same grid.
> Export the selected look as a PNG sequence with the original frame delays.

### Using Pixel Snapper

Call `analyze_snapper` with a `source` filename. Omit `snapper` for automatic
detection. The result includes a preview, measured cell size, logical
dimensions, ordered hex swatches, color notes and warnings. Request
`include_grid: true` for the column and row boundaries. For a video or GIF
select a zero-based `frame`. The grid and palette apply to the entire clip.
If the grid is ambiguous, try a manual size.

Use `compare_variations` to test 2–6 settings on one image or video frame.

```json
{
  "source": "cactus.png",
  "variations": [
    {"snapper": {"pixel_size": 2}},
    {"snapper": {"pixel_size": 4}},
    {"snapper": {"pixel_size": 6}},
    {"snapper": {"pixel_size": 4, "num_colors": 8, "quantizer": "octree"}}
  ]
}
```

Each variation is also a valid `settings` object for `process_image`,
`process_batch`, `preview_video` or `process_video`. Snapper accepts the
following options.

| Option | Meaning |
| --- | --- |
| `pixel_size` | Manual cell spacing in source pixels, including fractions from 1 up to the shorter edge. Omit for automatic. |
| `num_colors` | 1–256. Omit for automatic color handling, including preservation of clean artwork. |
| `quantizer` | `median_cut`, `kmeans` or `octree`. |
| `colors` | Optional ordered hex swatches to apply on the detected grid. |
| `palette_mode` | `replace` recolors the original clusters in order and requires the same swatch count. `custom` (default) remaps to a new palette of any supported size. |

Use `{"snapper": {}}` or `{"pixelization": "snapper"}` for automatic snapping.
Snapper alone skips the subsequent dithering stage. Set `dither` explicitly
when combining stages. Nested `snapper.colors` changes grid sampling colors.
Top-level `colors` supplies the final dithering palette.

```json
{
  "source": "sprite.png",
  "settings": {
    "snapper": {"pixel_size": 3.5, "quantizer": "kmeans", "num_colors": 32},
    "dither": true, "algorithm": "bayer", "parameters": {"size": "2x2"},
    "palette": "PICO-8", "scale": 4
  },
  "output": "sprite-retro.png"
}
```

## Processing controls

Ordinary settings start with Bayer and 16 generated colors. Select a `preset`
and override only the fields you want to change. Use `list_algorithms` to
discover parameters. For temporal dithering, use
`{"algorithm":"temporal","parameters":{"strength":0.5}}`.

- `dither: false` bypasses all palette reduction after pixelization.
  Algorithm `none` still maps pixels to their nearest palette color.
- `pixelization` accepts `none`, `regular`, `neural` or `snapper`. Set `edge` for
  the shorter edge of regular or neural processing. Neural requires opaque input.
- Choose a named `palette`, a fixed list of hex `colors`, or a generated
  `num_colors` with `generator` set to `median_cut`, `kmeans` or `uniform`.
  Set `gamma` for gamma correction. Generated colors adapt to each image.
- Use an integer `scale` from 1–64 or an exact still-image `size` of
  `[width, height]`. Exact sizes use nearest-neighbor scaling and may change
  aspect ratio. Processing limits are 40 million pixels and 32,768 pixels per
  side. The larger neural input is also checked.

## Inspect, edit and reuse images

Use plain filenames within the input directory. Use `output:example.png` for
a previous export, or pass a returned `history:…` identifier to reuse a
session result. Directory paths, duplicate batch targets and existing output
names are rejected.

| Tool | Behavior |
| --- | --- |
| `list_inputs` | List top-level input media, palette candidates and output files. |
| `inspect_media` | Get dimensions, frame count, timing and available transparency data. |
| `preview_image` | View the original or processed result. Supply `region` as [x, y, width, height], integer `zoom` from 1–64, `tiles` of 1, 2, 3 or 5, `outline` or `before_after`. |
| `process_image` | Get a preview and history ID. Supply `output` for full-resolution PNG, lossless WebP, TIFF, BMP or JPEG. Alpha-incompatible saves are rejected. |
| `edit_pixels` | Apply ordered edits and return a new history ID. Use `paint` for one pixel, `fill` for a connected area, `replace` for matching RGB throughout, and `offset` for grid alignment with transparent padding. |
| `list_history` | Review up to 24 session results with a 192 MiB cache budget. Pass an ID to `process_image` without settings to restore its exact pixels. |
| `compare_results` | Compare 2–6 originals, exports or history IDs. Both comparison tools accept `tiles`, `region` and an optional sheet output filename. |
| `list_presets`, `save_preset` | Desktop-compatible recipes use `name.recipe.json` and `export:name`. Snapper, exact size and disabled dithering use `name.mcp.json` and `mcp:name` for lossless MCP reuse. |

Preview responses fit within 1280 pixels per side. Crop small regions to
inspect individual pixels. Tiling and zoom never modify the underlying image.
A sample `edit_pixels` call follows.

```json
{
  "source": "output:sprite-retro.png",
  "edits": [
    {"operation":"offset","x":1,"y":0},
    {"operation":"replace","match":"#ffffff","color":"#ffeedd","tolerance":4},
    {"operation":"fill","x":3,"y":5,"color":"#223344"},
    {"operation":"paint","x":1,"y":1,"color":"#ff0000"}
  ]
}
```

## Palettes

- `list_palettes` returns bundled and desktop swatches. `extract_palette`
  generates colors from one still.
- `shared_palette` combines up to 256 sources. It samples up to 12 evenly
  spaced frames per video, with 512 total samples. For regeneration, pass
  `pinned` colors to keep them first. Use the returned `colors` in batch or
  video settings to lock the same palette throughout.
- `palette_usage` estimates visible pixel percentages by nearest RGB color.
  `merge_palette` merges near matches by OKLab distance and accepts `pinned`.
- `import_palette` and `export_palette` support HEX, GPL, ACT and PNG strips.
  `save_palette` adds a new desktop palette when library writes are enabled.

## Batches, video and diagnostics

`process_batch` accepts 1–1000 explicit filenames, a common recipe and
optional suffix and format. Defaults to `_dithered.png`.

```json
{
  "sources": ["forest.png", "stone.png"],
  "settings": {"edge": 128, "colors": ["#14213d", "#fca311", "#ffffff"]},
  "suffix": "_retro",
  "format": "webp"
}
```

`preview_video` samples 1–12 frames. Pass `indices` to select zero-based
frames or `count` for evenly spaced samples. Omit settings for original frames.
Supply `output` to export one full frame or a contact sheet.

`process_video` accepts optional `start` and `end` in seconds. MP4 and MKV
accept `codec` and `quality` (0–51). Use `diagnostics` with
`probe_encoders: true` to test available encoders. The default is libx264
at quality 18. A generated dithering palette uses the first frame. For
clip-wide color sampling use `shared_palette` first. Silent alternatives are
animated WebP, APNG, GIF from GIF input, or a new `.frames` directory of
numbered PNGs and `durations_ms.json`. Animated WebP and APNG buffer up to
256 MiB of raw frames.

`diagnostics` reports dependencies, GPU availability and missing or invalid
neural weights. `download_models` requires the startup flag, explicit user
consent and `confirm: true`. Downloads use the same pinned files and SHA-256
verification as the desktop installer.

One background batch, export or download can run at a time. Poll
`get_job_status` with the returned `job_id` for progress, completed files
and errors. `cancel_job` requests a stop at the next progress checkpoint.
Completed files remain. Keep the client connected until the job reaches
`completed`, `failed` or `cancelled`. The last 50 jobs are held in memory.
