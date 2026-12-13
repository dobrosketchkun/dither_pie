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
PATH. Neural processing uses already installed weights. The server never
starts a model download. This integration runs from source.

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
another desktop settings folder. Neither file is modified.

## Try it

> Show me the available images. Compare PC-98, Game Boy DMG and Retro anime
> on the first one. Wait for me to pick a look before exporting anything.

> Extract 12 colors from forest.png, use that exact palette for every texture
> with Bayer dithering at a 128-pixel short edge, and save lossless WebPs.
> Report any failed files.

## Tools

| Tool | Behavior |
| --- | --- |
| `list_inputs` | Lists supported stills and videos in the input folder, top level only. |
| `list_algorithms` | Lists modes and their parameter schemas. |
| `list_presets` | Returns built-in, desktop and previously exported recipes. |
| `list_palettes` | Returns named hex swatches from the bundled and desktop libraries. |
| `extract_palette` | Returns reusable `colors` from a still using Median Cut or K-means. |
| `process_image` | Returns a PNG preview up to 1280 pixels. Supply `output` to also write a full-size PNG, lossless WebP or TIFF. |
| `compare_variations` | Renders two to six settings on one still and returns a numbered sheet. |
| `save_preset` | Writes a new `name.recipe.json` in the output folder. Use `export:name` immediately or import the file in desktop Processing presets. |
| `process_batch` | Takes 1–1000 explicit still filenames, a common recipe, optional suffix and format. Defaults to `_dithered.png`. |
| `process_video` | Writes MP4 or MKV. Optional `start` and `end` are seconds. Generated palettes use the source's first frame. |
| `get_job_status` | Returns fractional progress, state, completed filenames and errors for a job ID. |
| `cancel_job` | Requests a stop between images or at the next video progress update. Finished files remain. |

Use plain filenames. Directory components, missing inputs, duplicate batch
destinations and existing outputs are rejected. The server accepts one
background batch or video at a time. Poll its `job_id` until the state is
`completed`, `failed` or `cancelled`. The last 50 jobs are held in memory.
Keep the client connected until processing finishes.

### Example tool arguments

For `compare_variations`, send an array of settings in display order.

```json
{
  "source": "forest.png",
  "variations": [
    {"preset": "PC-98"},
    {"preset": "PC-98", "algorithm": "error_diffusion"},
    {"edge": 128, "algorithm": "bayer", "parameters": {"size": "2x2"}, "palette": "PICO-8"}
  ]
}
```

For `process_batch`, reuse the selected settings.

```json
{
  "sources": ["forest.png", "stone.png"],
  "settings": {"preset": "PC-98", "edge": 128, "colors": ["#14213d", "#fca311", "#ffffff"]},
  "suffix": "_retro",
  "format": "webp"
}
```

Settings start with the chosen preset, or Bayer with 16 generated colors and
no pixelization. Override `algorithm`, `parameters`, `gamma`, `pixelization`
(`none`, `regular`, `neural`), `edge` or integer export `scale`. Choose one of
`palette` (named), `colors` (fixed hex list), or `num_colors` (generated per
image). Setting `edge` enables pixelization. Output is limited to 40 million
pixels and 32,768 pixels per side. Neural inference also checks the larger
model input against the pixel budget.
