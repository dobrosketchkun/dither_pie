# Dither Pie - Advanced Image & Video Dithering Tool

A Python application for dithering and pixelizing images and videos, with a desktop GUI and a CLI for batch processing.

## 🎯 Key Features

### Interfaces
- 🖥️ **GUI Mode**: Interactive interface with live preview and visual palette selection
- 💻 **CLI Mode**: Batch processing with JSON configs, progress bars, and automation support
- **[Local MCP server](docs/MCP.md)** for assistant-driven previews, comparisons, image batches and video exports.

### Image & Video Processing
- ✅ **Images**
- ✅ **Videos**
- ✅ **Batch Processing**: Process entire folders with progress tracking
- ✅ **Random Frame Preview**: Test settings on any video frame (GUI)
- ✅ **Multi-core Processing**: Fast video rendering with multiprocessing

### Pixelization Methods
- **Regular**: Fast nearest-neighbor downsampling for classic pixel art
- **Neural**: AI-powered artistic pixelization using PyTorch models
- **Pixel Snapper**: Recover pixel grids in images, videos, and animated GIFs, with automatic/manual sizing and configurable color reduction
- **Pixelization Editor**: Manually align, sample, and edit a pixel grid

### 21 Dithering Algorithms

Additional experimental modes include color_match (RGB, linear RGB, CIELAB
or OKLab nearest swatch), yliluoma (a two-color approximation using up to
six nearby candidates), knoll (16 feedback steps), void_cluster, dot_diffusion,
clustered, structure (edge-sensitive) and temporal (frame-varying thresholds).
Temporal strength zero keeps a fixed pattern. Other algorithms retain their
original color handling.

**Export → Batch images** processes still images with a built-in preset, a saved
preset or the current settings. See [Batch images](#batch-images).

- **Bayer** - Ordered dithering with configurable matrix size (2x2, 4x4, 8x8, 16x16)
- **Error Diffusion** - 8 classic algorithms in one: Floyd-Steinberg, JJN, Stucki, Burkes, Atkinson, Sierra (3 variants)
- **Ostromoukhov** - Adaptive error diffusion with variable coefficients
- **Riemersma** - Hilbert curve-based space-filling error diffusion
- **Blue Noise** - High-quality spatial distribution with configurable seed
- **IGN (Interleaved Gradient Noise)** - Deterministic hash noise with configurable scale/seed
- **Polka Dot** - Retro circular threshold patterns
- **Halftone** - Newspaper-style printing simulation with rotating screens
- **Wavelet** - Multi-scale frequency decomposition dithering
- **Adaptive Variance** - Context-aware dithering based on local variance
- **Perceptual** - Luminance-preserving error diffusion
- **Hybrid** - Separates luminance/color channels for detail preservation

### Advanced Features
- 🚀 **Smart Caching**: Re-dither without re-pixelizing, blue noise matrices cached in memory
- 👁️ **Live Palette Preview**: See results in main window before applying (GUI)
- 🔄 **Toggle View During Preview**: Compare original with preview while selecting palette (GUI)
- ⚙️ **Configurable Algorithms**: Fine-tune parameters for 10+ dithering modes in the Dither panel
- 🌀 **Animated Status Bar**: Progress and processing feedback
- 💾 **Persistent Settings**: Window position, defaults, and paths remembered
- 🎨 **Custom Palettes**: Create, import from lospec.com, or extract from images

---

## 📸 Screenshots

### Main interface

![Dither Pie desktop window](misc/new_GUI.png)

### Live Palette Preview

This recording shows the previous interface.

https://github.com/user-attachments/assets/9e1bd1a9-f81e-43a7-9194-3f3f029deb61

### Before/After Comparison Grid

[<img src="misc/before_after_reg_neur.png" alt="Before/After Comparison Grid" />](## "Before/After Comparison Grid")  


### Dithering Modes and Palettes Showcase

[<img src="misc/pallete_and_dither.png" alt="Dithering and Palettes Showcase" />](## "Dithering and Palettes Showcase")  


### Custom Palette Dialog
[<img src="misc/pallete_dialogue.png" alt="Dithering and Palettes Showcase" />](## "Dithering and Palettes Showcase")  


### Video Processing Preview

https://github.com/user-attachments/assets/fa8d2a63-8821-4859-96f5-7cb6e32af45d

https://github.com/user-attachments/assets/b83c9bc7-1f2e-4d47-862d-5a9e9aa5f928

https://github.com/user-attachments/assets/0557a0a1-9d8f-44cf-821c-738b1224cc36

---

## 🚀 Installation

### Prerequisites
- Python 3.10 or higher
- FFmpeg (in system PATH for video processing)

### Required Packages
```bash
pip install -r requirements.txt
```

The standard install includes PyTorch and torchvision. For a smaller install
without neural pixelization, use `pip install -r requirements-core.txt` instead.
The older `requirements-neural.txt` command still works.

### Optional MCP server

Install `requirements-mcp.txt` alongside the desktop dependencies. Connect an
MCP client over stdio to compare automatic and manual Pixel Snapper grids,
inspect tiled previews, edit pixels, sample shared palettes and export images,
video clips or frame sequences. See the [setup guide and tool examples](docs/MCP.md).

### Neural models

Open an opaque image or video and click **Neural pixelize**. Dither Pie
checks for existing models locally. If either file is missing or invalid,
choose **Download and continue**. The two files total 186 MB. Dither Pie
downloads only the files it needs, checks their SHA-256 hashes, then
continues the requested operation. Cancel leaves the image unchanged.
Interrupted transfers can resume on the next attempt.

Use **Preferences → Neural models** to check, download or repair the files
ahead of time. For CLI automation, run `python dither_pie.py --download-models`
once before processing. Normal CLI processing never downloads models.

The default location is `models/weights/`, with a per-user data folder as
a fallback for read-only installs. Existing files beside the launcher or
in the working directory still work. Set `DITHER_PIE_WEIGHTS` to use a
specific directory for both lookup and installation.

For offline setup, copy `160_net_G_A.pth` and `alias_net.pth` from
[Hugging Face](https://huggingface.co/ashleykleynhans/pixelization/tree/ff185de03d570da176c1ca96846ff76fe8d38efe)
or the [MEGA mirror](https://mega.nz/folder/mdtnQT4K#ZkoSrVAIubonAzZuJ9QUlA).
Run `python -m models.verify_models` to verify them. The generator checkpoint
includes the VGG weights, and the reference image ships with Dither Pie.

### Optional CUDA palette queries

Set `DITHER_PIE_CUDA=1` before launch to try CUDA for large integer RGB
nearest-color and matrix dithering operations. This requires CUDA-enabled
PyTorch. Small images, fractional colors, pool workers and environments
without CUDA use SciPy. Leave the variable unset for CPU palette matching.
Neural pixelization chooses its device independently.

### Download

If you do not want to install Python, get a ready-made build from the
[latest release](https://github.com/dobrosketchkun/dither_pie/releases/latest).
Each one contains its own Python and this source code. Running from a
clone, as described above, remains the main way to use Dither Pie.

| System | File | Start | First launch |
| --- | --- | --- | --- |
| Windows 10 or 11, 64-bit | `DitherPie-Windows.zip` | Extract the folder, run **DitherPie.exe** | SmartScreen: **More info → Run anyway** |
| Linux x64 | `DitherPie-Linux.tar.gz` | Extract, run `./DitherPie` | — |
| macOS 14+, Apple Silicon | `DitherPie-macOS.zip` | Extract, move **DitherPie.app** to Applications, open it | **System Settings → Privacy & Security → Open Anyway**, or run `xattr -dr com.apple.quarantine DitherPie.app` |

The builds are not code-signed, hence the warnings. The macOS build has
had less testing on real hardware than the other two.

The downloads leave out PyTorch. The first time you use **Neural
pixelize**, Dither Pie offers to download it along with the two model
files. It verifies each file and keeps them in its own data folder.

| PyTorch version | Offered when | Download |
| --- | --- | --- |
| NVIDIA GPU (CUDA 12.6) | Windows or Linux with a working NVIDIA driver | 2.6 GB on Windows, 3.7 GB on Linux |
| CPU | always | about 140 MB on Windows and macOS, 235 MB on Linux |

The GPU version is many times faster. It is installed only if PyTorch can
actually use the GPU. Otherwise Dither Pie reports the problem and you can
update the driver or choose the CPU version. If you started with the CPU
version, **Preferences → Neural models** offers the switch.

Neural pixelization needs a lot of memory: the network works at four times
the shorter edge. Dither Pie declines a size that cannot fit in free memory
or video memory and suggests one that does. This also applies when running
from a clone.

On Windows and Linux the data folder is the extracted folder itself:
`config.json`, `palette.json`, `weights/` and `runtime/` sit beside the
launcher. To update, extract a newer release over it. Only `python/` and
`app/` are replaced. On macOS the data is in
`~/Library/Application Support/DitherPie`, so updating means replacing the app.

A download asks GitHub once at start whether a newer version exists and, if
so, shows a button in the top bar. It offers two ways: update here, which
downloads that version, checks it and restarts Dither Pie into it, or open
the downloads page and update by hand. Settings, palettes, neural models and
PyTorch are kept either way. Nothing is downloaded until you choose. On macOS
updating here needs the app moved out of Downloads first, for example to
Applications; otherwise the button opens the downloads page. **Preferences → Behaviour →
Check for new versions** turns the check off. A clone does not check; update
it with `git pull`.

For the command line, use `DitherPie-cli.cmd`, `./ditherpie-cli` or
`DitherPie.app/Contents/MacOS/ditherpie-cli` in place of
`python dither_pie.py`. Run it from the data folder to use named palettes.
Video processing needs FFmpeg and FFprobe on PATH. The MCP server runs
from source only.

---

## 📖 Quick Start Guide

### Launching the Application

**GUI Mode:**
```bash
python dither_pie.py
```

Older desktop shortcuts using `--old-design`, `--new-design`, their underscore
variants, or `dither_pie_gui.py` open the same five-panel interface.

**CLI Mode (with config file):**
```bash
python dither_pie.py config.json
```

**CLI Mode (with input override):**
```bash
python dither_pie.py config.json input_image.png
```

### Presets and files

Drop one image, GIF or video on the viewer. Open **Source → Processing presets**
to apply a starting look, save the current settings, rename a saved look or
exchange JSON recipes. Apply a look and edit it in the normal panels.
Use `python dither_pie.py recipe.json input.png` to reuse it in the CLI.
Generated palettes adapt to the source. Custom colors travel inside the file.
For manual edits or Snapper, copy the Pixelized view and paste as a new source
before saving a recipe.

### Batch images

1. Open **Source → Processing presets**, select a preset and click **Batch…**.
   You can do this without opening an image. Alternatively, open **Export →
   Batch images** to use your current settings or select a preset there.
2. Click **Add files** or **Add folder**. Folder scans include supported still
   images in that folder only. Add more files or folders as needed. Select rows
   and press **Delete** to remove them from the queue.
3. Review the processing settings, choose an output folder and set the suffix
   and format. The default turns `scene.jpg` into `scene_dithered.png`.
   Lossless WebP and TIFF are also available.
4. Click **Start batch**. Dither Pie checks for filename conflicts before
   writing. Existing files are protected. **Stop** finishes the current image.
   Select a failed row to see the error.

The batch uses one set of settings for all files. Generated palettes adapt to
each image. Choose a preset with embedded colors for a consistent palette.
Animations and multi-page files are excluded from still-image processing.

### Palette studio

Choose **Palette → Edit or lock colors** to change swatches, pin colors
during regeneration, merge near matches in OKLab, or read and write HEX,
GPL, ACT and single-row or single-column PNG palettes. Usage estimates count
visible source pixels by nearest RGB swatch. **Use and lock colors** keeps
these colors when opening other files. Choose a generated palette to unlock.

### Timeline and animation

In **Source → Timeline and clip settings**, scrub the original, preview up
to 12 processed frames, or lock a palette sampled at 12 positions across
the video. Save in/out times in seconds and choose an encoder tested on
the current machine. Encoder quality scales vary. Smaller numbers generally
give higher quality. MP4 retains compatible sound and subtitle tracks and
uses the average frame rate. Scrubbing video uses that same rate.

**Process and save video** also offers silent animated WebP, APNG and a
new `.frames` directory containing numbered PNGs and `durations_ms.json`.
These use source frame times rounded to milliseconds. GIF input also
supports GIF export. The animated WebP/APNG paths limit raw frames to
256 MiB. Use a shorter clip or a sequence for larger jobs.

### Tile preview

Press **T** or click **Tile** in the main viewer or algorithm gallery to
see a 3×3 repeat. Use the arrow beside the button to choose 2×2, 3×3 or
5×5 and turn **Outline one tile** on or off. The outline marks the center
tile, or the upper-left tile in a 2×2 layout.

Zoom in and pan across an edge to check the seam. **1:1** shows actual
pixels and **Fit** shows the whole repeat. In the gallery, all panes share
the layout, zoom and pan. In the main viewer, **C** compares both sides
of the split with the same repeats. Press **T** again to return to one image.

Tiling only affects the preview. Processing, copying, saving and contact
sheets still use the individual images.

### Comparing looks

**Dither → Browse algorithms** opens two synchronized previews. Choose
one, two or four panes. Pick algorithms from the menus or use the arrow
keys to page through them. Zoom with the wheel and drag to pan all views.
Double-click or press F to fit. Enable **Full resolution** to render visible
modes using the original processing dimensions. **Apply** uses the mode
above that pane. **Save sheet** includes favorites or all modes in draft
view, and the visible modes in full-resolution view. Browsing renders only
visible previews. Saving a draft sheet renders any missing previews in the
background, so you can close the gallery while it finishes.

**Processing history** keeps up to 24 recent results in memory within an
estimated 192 MiB image budget. Restore a thumbnail and change a setting to
branch, or select versions to compare and export as individual PNGs.
Right-click the viewer to inspect a region at 1:1 and press F to fit again.

### GUI Basic Workflow
1. In **Source**, open an image, video or animated GIF.
2. Optionally use **Pixelize** to set the shorter edge, recover a pixel grid or edit a still image.
3. Open **Palette** to generate swatches or pick saved colors.
4. Pick an algorithm in **Dither** and check the preview.
5. In **Export**, save the image or process the video.

Still images resize and save in the background. You can keep editing while
the selected result saves. Closing the window waits for the write to finish.

Use **Ctrl+V** in the main window to paste an image. On Windows you can
also paste a single copied image file. **Ctrl+C** copies the active Original,
Pixelized or Dithered image at its own resolution, without zoom, comparison
overlays or export scaling. Text fields keep their usual shortcuts.
On Windows, apps that accept clipboard PNG can keep transparency. Apps that
read only the bitmap fallback receive RGB. Linux copy requires wl-copy or xclip.

### Pixel Snapper (GUI)

Open **Pixel Snapper…** from the **Pixelize** panel.
It opens its own settings and comparison dialog.

1. Use automatic grid detection, or enter a source cell size in pixels (fractional sizes are supported).
2. Use **Auto color count**, or enter a manual count from 1–256. Choose Median Cut, K-means, or Octree for reduction when needed.
3. Click **Update preview** to compare the source with the snapped result. Zoom and pan are synchronized and retained when updating the preview.
4. Click **Apply** to return the result to the main window. Settings changes require a fresh preview before applying; Cancel leaves the main image untouched.

Click any palette swatch to edit its color. Palette edits, additions, deletions,
and resets take effect in the image only when you click **Update preview**.
**Apply** is disabled until that preview is current.
Changing the color-reduction algorithm or color
count clears palette edits; **Reset** also restores the generated palette.
Auto preserves every exact source color when the visible image has up to 256
colors. This avoids reducing the palette of clean, enlarged pixel art. For
sources with more colors (including JPEG/compression noise), Auto estimates a
count from a bounded sample and reports it as an estimate. It cannot guarantee
recovery of a palette that was changed by compression. Auto starts enabled,
including for older settings that only saved a manual count. Choosing manual
mode and applying it remembers that choice for later sessions.
For compressed, enlarged pixel art with a strongly aligned regular grid,
Auto recovers colors from block interiors and merges only small RGB variations.
This retains small accents that can be lost in a palette chosen mainly for
large background areas. The preview labels this as approximate block-color
recovery; uncertain or uneven grids continue through the general snapping path.
Use **+** to add a color and **−** to delete the selected swatch (at least one
color remains). The color dialog includes HSV/RGB/HEX controls and **Pick from
image**: click either preview to sample its actual image color, then confirm
with **OK**. Escape cancels sampling. Adding or deleting colors remaps the
source to the edited palette while retaining the detected grid.

Snapping is intended for artwork that already has an implied pixel grid. If
automatic detection cannot find repeated boundaries, set a manual cell size.
The result keeps its logical grid dimensions, including odd dimensions.
You can then dither it, export it, or open the separate Pixelization Editor,
which uses the snapped image as its source. The editor retains its existing
alpha-cutoff and manual-conversion behavior.

For videos and animated GIFs, the same dialog analyzes representative frames
and locks one fractional grid and color strategy for the entire clip. Preview
and export use that same plan, including any edited colors. **Process and save video**
works directly after applying Snapper; an additional dithering pass is optional.
Auto preserves small source palettes and retains full sampled RGB colors for
videos with more shades, avoiding forced palette banding. The suggested palette
becomes active if you edit it. GIF output uses a shared palette of up to 256 colors.
You can choose a manual color count or source cell size instead.

Animated GIFs loaded through either file picker are recognized as animations.
GIF exports stream frames with their original durations, loop setting, and
binary transparency. GIF input can also export as MP4. MP4 exports preserve
the streaming pipeline's frame-rate, audio/subtitle, cancellation, and failure
cleanup behavior. Odd logical dimensions are edge-padded for video codecs;
integer upscaling preserves the recovered pixel grid.

Clip-wide settings work best on a consistent grid. Clips with changing scenes,
camera scale, or heavy noise may need a manual size or separate processing.
See `examples/video_snapper.json` for a CLI starting point.

The approach is inspired by [Sprite Fusion Pixel Snapper](https://github.com/Hugo-Dz/spritefusion-pixel-snapper)
by Hugo Duprez. See [third-party notices](docs/pixel-snapper-notice.txt).

### Pixelization Editor (GUI)
Choose **Open editor** in **Pixelize** (images only). This dialog lets you position the source image over a square grid, pixelize with the fixed Neighbor method, and edit the result directly.

https://github.com/user-attachments/assets/7a26f44f-6032-4eb3-b00c-0ed4de707431

**Editor workflow:**
1. **Target size** → Sets grid resolution (aspect ratio preserved)
2. **Fit to grid** → Fits grid + image to the window
3. **Pixelize** → Converts the current view to pixels
4. **Edit tools** → Brush, Wand, Pick (color from image/canvas)
5. **Apply** → Sends the pixelized image back to the main window

**Shortcuts and modifiers:**
- `Ctrl+Z` / `Ctrl+Y` / `Ctrl+Shift+Z` → Undo / Redo
- `Shift + mouse wheel` → Fine zoom increments
- `Alt + mouse wheel` → Zoom image + grid together (preview mode)
- `Shift + drag` → Move grid with the image (preview mode)
- `Alt (hold)` → Temporary color picker while using Brush

### CLI Basic Workflow
1. **Create config** → Generate example: `python dither_pie.py --example-config`
2. **Edit settings** → Modify JSON with your parameters
3. **Process** → Run: `python dither_pie.py your_config.json`
4. **Batch process** → Point input to folder for batch processing

### Example Workflows

#### Classic pixel art

Open the image in **Source**, set the shorter edge to 64 in **Pixelize** and click
**Pixelize**. Choose 16 colors in **Palette** and select Bayer in **Dither**.
Use **Integer upscale** in **Export** to enlarge the result by 2× or 4×.

#### Neural pixelization

For an opaque image, try **Neural pixelize** at 128 pixels. Select 32 colors
and **Gamma correction** in **Palette**, then choose Blue Noise in **Dither**.
Press **C** to compare the output with the original or pixelized image.

#### Dithering at full resolution

Skip pixelization, choose a reference image with the dropper in **Palette**,
then select Hybrid in **Dither**. Leave integer upscaling off when saving.

#### Batch Processing (CLI)
```bash
# Create config
python dither_pie.py --example-config > my_settings.json

# Edit settings in my_settings.json
# Set desired dithering mode, colors, etc.

# Process folder
python dither_pie.py my_settings.json my_photos/
# Creates my_photos_processed/ with all results
```

---

## 🎨 Palette Management

### Built-in Palette Generation
- **Median Cut**: Classic color quantization algorithm
- **K-means**: Machine learning-based clustering
- **Uniform**: Evenly distributed color space

### Custom Palettes
1. **Manual Creation**: HSV color picker with RGB/HEX input
2. **Import from Lospec.com**: Paste URL, instant import
3. **Extract from Image**: K-means clustering on reference image

### Palette File
The `palette.json` file contains an array of palettes.

```json
[
  {
    "name": "gameboy_dmg",
    "colors": ["#0f381f", "#306230", "#8bac0f", "#9bbc0f"]
  }
]
```

### Live preview

Selecting a palette or algorithm starts a preview. Switch between Original,
Pixelized and Dithered to compare results at the same zoom and pan. Press **C**
for a split view. With live preview disabled, use **Update preview** after
changing the parameters.

---

## 💻 CLI Mode - Command Line Interface

Dither Pie includes a powerful CLI for automation, batch processing, and scripting workflows.

### CLI Features
- 📁 **Batch Processing**: Process entire folders automatically
- 📊 **Progress Tracking**: Rich progress bars and status updates
- 🔧 **JSON Configuration**: Reusable config files for consistent results
- 🎨 **Full Feature Access**: All GUI features available via CLI
- 📝 **Verbose Logging**: Optional detailed output and log files
- ⚡ **Smart Filename Generation**: Auto-generates descriptive output names
- 🔄 **Input Override**: Apply same settings to different files easily

### Basic Usage

```bash
# Show help and available options
python dither_pie.py --help

# Generate example configuration file
python dither_pie.py --example-config > my_config.json

# Process with config file
python dither_pie.py my_config.json

# Process specific file with config settings (auto-generates output name)
python dither_pie.py config.json input_image.png

# Process entire folder (creates processed folder)
python dither_pie.py config.json input_folder/

# Verbose output with log file
python dither_pie.py -v --log-file processing.log config.json
```

### Example Configuration

```json
{
    "input": "path/to/input.png",
    "output": "path/to/output.png",
    "pixelization": {
        "enabled": true,
        "method": "regular",
        "max_size": 128
    },
    "dithering": {
        "enabled": true,
        "mode": "bayer",
        "parameters": {}
    },
    "palette": {
        "source": "median_cut",
        "num_colors": 16,
        "use_gamma": false
    },
    "final_resize": {
        "enabled": false,
        "multiplier": 2
    }
}
```

### Palette Sources

- `"median_cut"` - Classic color quantization
- `"kmeans"` - ML-based clustering
- `"uniform"` - Evenly distributed color space
- `"file:path.png"` - Extract from another image
- `"gameboy_dmg"` - Palette name from `palette.json`
- Any custom palette name saved in GUI

### Command Line Options

| Option | Description |
|--------|-------------|
| `--help`, `-h` | Show help message |
| `--example-config` | Generate example configuration |
| `--verbose`, `-v` | Enable verbose (DEBUG) logging |
| `--quiet`, `-q` | Quiet mode (errors only) |
| `--log-file FILE` | Write log to file |

### Batch Processing Example

```bash
# 1. Create a config for your desired settings
python dither_pie.py --example-config > batch_settings.json

# 2. Edit batch_settings.json with your preferred dithering settings

# 3. Process entire folder
python dither_pie.py batch_settings.json my_images/
# Output: my_images_processed/ folder created with all processed files

# 4. Review results with summary statistics
```

See the [CLI guide](docs/CLI_USAGE.md) for detailed usage.

### Example Configuration Files

The `examples/` folder contains ready-to-use configuration files:

- `image_basic.json` - Basic image dithering (median cut palette)
- `image_pixelized.json` - Regular pixelization + dithering
- `image_neural.json` - Neural pixelization + dithering
- `image_custom_palette.json` - Using custom palettes from palette.json
- `video_basic.json` - Video processing example
- `batch_folder.json` - Batch folder processing setup
- `settings_override.json` - Example of settings override pattern

Copy and modify these for your needs!

---

## 🎛️ Configuration System (GUI)

User preferences automatically saved to `config.json` when using GUI mode:

```json
{
  "window": {
    "width": 1400,
    "height": 900,
    "x": 100,
    "y": 50,
    "maximized": false
  },
  "defaults": {
    "max_size": 640,
    "num_colors": 16,
    "dither_mode": "bayer",
    "use_gamma": false
  },
  "modern_gui": {
    "live_preview": true,
    "video_workers": 4
  },
  "paths": {
    "last_image_dir": "C:/Users/...",
    "last_video_dir": "C:/Videos/..."
  },
  "recent_files": []
}
```


---

## 🎥 Video Processing Details

### Features
- Frame-by-frame processing with dithering
- Audio stream preserved
- Subtitle track support
- H.264 encoding with yuv420p
- Even dimension enforcement (codec compatibility)
- Bounded frame streaming with one persistent worker pool
- Existing output preserved if processing fails or is interrupted

Variable-frame-rate input is resampled to its average frame rate. Audio and subtitle
streams are copied when compatible with the destination container; codec/container
mismatches fail with FFmpeg diagnostics. Temporary files contain compressed video,
not an extracted PNG for every frame.


### Video Workflow
1. Load video → Shows first frame
2. Test on random frames
3. Configure settings with live preview
4. "Apply to Video" → Choose output path
5. Multi-core processing with progress bar

---

## ⚙️ Configurable Dithering Parameters

Many dithering modes include adjustable parameters accessible via the **⚙️ settings button** next to the dithering mode dropdown.

### Algorithms with Settings

| Algorithm | Configurable Parameters | Description |
|-----------|------------------------|-------------|
| **Bayer** | Matrix | Choose 2x2, 4x4, 8x8, 16x16, or PSX 4x4 (default: 4x4) |
| **Error Diffusion** | Variant, Serpentine Scan | 8 algorithms: Floyd-Steinberg, JJN, Stucki, Burkes, Atkinson, Sierra (3 variants). Toggle serpentine scanning for artifact reduction. |
| **Ostromoukhov** | Serpentine Scan | Adaptive error diffusion with optional serpentine scanning |
| **Blue Noise** | Matrix Size, Random Seed | Size (64-512), seed for reproducible patterns |
| **Polka Dot** | Tile Size, Gamma | Dot pattern size and gamma adjustment |
| **Halftone** | Cell Size, Screen Angle, Dot Gain, Dot Size Range, Shape, Sharpness | Full control over newspaper-style halftone printing |
| **Wavelet** | Wavelet Type, Subband Quantization | Choose wavelet family (haar, db1-10) and quantization strength |
| **Adaptive Variance** | Variance Threshold, Window Radius | Context-awareness sensitivity and local analysis window |
| **Hybrid** | Luminance Factor, Color Factor | Balance between luminance and color channel processing |

### How to use settings

Choose an algorithm in **Dither**. The Parameters card shows its controls.
Use **Reset mode parameters** to restore the current mode’s defaults.
Dither Pie remembers the settings for each mode when you close the window.

---

## 💡 Tips & Best Practices

### For Best Quality
- ✅ Use **Neural pixelization** for organic subjects (faces, nature)
- ✅ Use **Regular pixelization** for geometric/UI elements
- ✅ Enable **Gamma correction** for accurate color perception
- ✅ Try **Blue Noise**, **Error Diffusion (Atkinson)**, or **Hybrid** for smooth gradients
- ✅ Use **Halftone** for authentic newspaper/magazine printing effects
- ✅ Use **Riemersma** or **Error Diffusion (Floyd-Steinberg)** for detailed line art
- ✅ Adjust algorithm parameters in the Dither panel for fine control (GUI) or JSON config (CLI)

### Performance Tips
- ✅ Test on random frames before processing full video (GUI)
- ✅ Test on single file before batch processing (CLI)
- ✅ Use lower max_size for faster neural processing
- ✅ Choose regular pixelization for the quickest resize
- ✅ Preview different palettes without re-pixelizing (uses cache in GUI)
- ✅ Use CLI batch mode for processing large folders (pre-loads neural models once)

### Workflow Tips
- ✅ **GUI for experimentation**: Live preview helps find perfect settings
- ✅ **CLI for production**: Use settings from GUI experiments in JSON configs
- ✅ **Batch processing**: Test settings on one file, then apply to folder via CLI
- ✅ **Save configurations**: Create reusable JSON configs for different styles

### Common Use Cases
- **Print/Halftone Effects**: Halftone mode (no pixelization), adjust screen angle and dot size
- **8-bit Game Art**: Regular + Bayer (4x4), 4-16 colors, custom palette
- **Retro Mac Look**: Error Diffusion (Atkinson variant), serpentine off
- **Artistic Effects**: Neural + Blue Noise or Error Diffusion (JJN), 32-64 colors, gamma on
- **Newspaper Style**: Halftone mode with 6-8 colors, angle 45°, gamma on
- **Web Optimization**: Dither + resize for smaller file sizes with preserved detail
- **Batch Photo Processing**: Use CLI with JSON config for consistent results across many files

---

## 🔧 Technical Details

### Architecture

| Path | Purpose |
| --- | --- |
| [dither_pie.py](dither_pie.py) | Launch the desktop app or run a CLI job |
| [ditherpie/](ditherpie/) | CLI, processing settings, palettes, pixelization, dithering and video processing |
| [ui/](ui/) | Desktop interface, editors and preview scheduling |
| [models/](models/) | Neural pixelization and model verification |
| [examples/](examples/) | Sample CLI configurations and recipes |
| [tools/](tools/) | Benchmarks, gallery generation and release packaging |
| [tests/](tests/) | Processing, CLI and desktop tests |

### Dependencies
- **GUI**: customtkinter, tkinter
- **CLI**: rich (terminal output, progress bars, logging)
- **Image**: Pillow, numpy
- **ML**: PyTorch, scikit-learn
- **Video**: FFmpeg (subprocess), opencv-python
- **Math**: scipy, pywavelets

### Technical Highlights
- **Dual Interface Architecture**: Single entry point routes to GUI or CLI based on arguments
- **Strategy Pattern**: Each dithering algorithm is a separate strategy class
- **Metadata-Driven UI**: Parameter controls generated from algorithm metadata (`get_parameter_info()`)
- **Separation of Concerns**: GUI, CLI, and core algorithms are fully decoupled
- **Smart Caching**: Reuse the pixelized image and generated swatches
- **Live Preview System**: Non-blocking preview generation with threading (GUI)
- **Rich Terminal Output**: Beautiful CLI with progress bars, spinners, and colored logging
- **Config Validation**: Comprehensive JSON schema validation with helpful error messages
- **Animated Feedback**: Status bar and progress indicator for long jobs
- **State Management**: Stale preview results are discarded after a new source loads

### Key Design Decisions
- **Single Entry Point**: `dither_pie.py` routes to GUI (no args) or CLI (with args)
- **Shared Core Library**: Both GUI and CLI use identical dithering algorithms
- **Per-mode settings** persist in GUI preferences.
- **Shared palettes** keep generated swatches and rendered previews in sync.
- **In-Memory Blue Noise**: Generated matrices cached during session, not persisted
- **Serpentine Off by Default**: Cleaner look for most use cases, easily toggled in settings
- **Path Resolution**: CLI config paths resolved relative to config file location

### Credits
Neural pixelization models from:
- [arenasys/pixelization_inference](https://github.com/arenasys/pixelization_inference)
- [WuZongWei6/Pixelization](https://github.com/WuZongWei6/Pixelization)

## Development

See [the development guide](docs/DEVELOPMENT.md) for module ownership, environment setup,
regression tests, and processing behavior.
