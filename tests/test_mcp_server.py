"""End-to-end MCP checks with an actual stdio connection and temporary media."""

import asyncio
import base64
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image


@unittest.skipUnless(
    importlib.util.find_spec("mcp"), "Install requirements-mcp.txt for MCP tests"
)
class ServerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inputs = self.root / "in"
        self.outputs = self.root / "out"
        self.inputs.mkdir()
        Image.new("RGBA", (32, 24), (120, 200, 85, 120)).save(self.inputs / "one.png")
        Image.new("RGB", (32, 24), "blue").save(self.inputs / "two.jpg")

    def test_stdio(self):
        asyncio.run(self.session())

    async def session(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from ditherpie.recipes import starters

        (self.root / "config.json").write_text(
            json.dumps({"presets": {"Saved": starters()["PC-98"]}})
        )
        (self.root / "palette.json").write_text(
            json.dumps([dict(name="BW", colors=["#000000", "#ffffff"])])
        )
        args = [
            "-B",
            "-X",
            "utf8",
            "-m",
            "ditherpie.mcp_server",
            "--input-dir",
            str(self.inputs),
            "--output-dir",
            str(self.outputs),
            "--settings-dir",
            str(self.root),
        ]
        params = StdioServerParameters(command=sys.executable, args=args)
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            tools = await client.list_tools()
            self.assertEqual(len(tools.tools), 27)

            async def call(name, /, **kwargs):
                result = await client.call_tool(name, kwargs)
                self.assertFalse(
                    result.isError, result.content[0].text if result.isError else ""
                )
                return result.structuredContent or result.content

            async def finished(job):
                for _ in range(600):
                    status = await call("get_job_status", **job)
                    if status["state"] != "running":
                        self.assertEqual(status["state"], "completed", status)
                        return status
                    await asyncio.sleep(0.1)
                self.fail("Job timed out")

            self.assertEqual(
                (await call("list_inputs"))["images"], ["one.png", "two.jpg"]
            )
            self.assertIn("Saved", await call("list_presets"))
            self.assertIn("BW", await call("list_palettes"))
            self.assertIn("bayer", await call("list_algorithms"))
            colors = await call("extract_palette", source="one.png", count=2)
            self.assertTrue(colors["colors"])
            settings = dict(preset="Saved", edge=12, palette="BW")
            result = await call("process_image", source="one.png", settings=settings)
            with Image.open(BytesIO(base64.b64decode(result[1].data))) as im:
                self.assertEqual(im.size, (16, 12))
                self.assertEqual(im.getpixel((0, 0))[3], 120)
            result = await call(
                "compare_variations",
                source="two.jpg",
                variations=[settings, dict(algorithm="none", colors=colors["colors"])],
            )
            self.assertEqual(result[0].type, "image")
            self.assertEqual(list(self.outputs.iterdir()), [])
            saved = await call("save_preset", name="Test", settings=settings)
            await call(
                "process_image",
                source="one.png",
                output="saved.webp",
                settings={"preset": saved["preset"]},
            )
            with Image.open(self.outputs / "saved.webp") as im:
                self.assertEqual(im.size, (16, 12))
            denied = await client.call_tool(
                "process_image", dict(source="two.jpg", output="saved.webp")
            )
            self.assertTrue(denied.isError)
            result = await finished(
                await call(
                    "process_batch", sources=["one.png", "two.jpg"], settings=settings
                )
            )
            self.assertEqual(
                result["outputs"], ["one_dithered.png", "two_dithered.png"]
            )
            # Same manual grid and palette controls are available on stills and animations.
            pattern = Image.new("RGB", (8, 6))
            for y in range(6):
                for x in range(8):
                    pattern.putpixel((x, y), ((x + y) % 2 * 255, 0, 0))
            pattern = pattern.resize((32, 24), Image.Resampling.NEAREST)
            pattern.save(self.inputs / "grid.png")
            snap = dict(pixel_size=4, num_colors=2, quantizer="octree")
            opts = dict(snapper=snap)
            report = await call(
                "analyze_snapper", source="grid.png", snapper=snap, include_grid=True
            )
            details = json.loads(report[0].text)
            self.assertFalse(details["automatic"])
            self.assertEqual(details["columns"][-1], 32)
            self.assertEqual(len(details["colors"]), 2)
            self.assertEqual(
                (await call("inspect_media", source="one.png"))["width"], 32
            )
            result = await call("process_image", source="grid.png", settings=opts)
            revision = json.loads(result[0].text)["history"]
            self.assertIn(revision, await call("list_history"))
            edited = await call(
                "edit_pixels",
                source=revision,
                edits=[dict(operation="paint", color="#00ff00")],
            )
            branch = json.loads(edited[0].text)["history"]
            await call("compare_results", sources=[revision, branch], tiles=2)
            tiled = await call(
                "preview_image",
                source=branch,
                region=[0, 0, 2, 2],
                zoom=4,
                tiles=3,
                before_after=True,
            )
            self.assertEqual(len(tiled), 2)
            with Image.open(BytesIO(base64.b64decode(tiled[1].data))) as im:
                self.assertEqual(im.size, (24, 24))
                self.assertEqual(im.getpixel((0, 0))[:3], (0, 255, 0))
            await call(
                "compare_variations",
                source="grid.png",
                variations=[
                    opts,
                    dict(snapper=dict(pixel_size=2.5, quantizer="kmeans")),
                ],
            )
            custom = await call("save_preset", name="Manual", settings=opts)
            await call(
                "process_image",
                source="grid.png",
                settings=dict(preset=custom["preset"]),
                output="snapped.png",
            )
            with Image.open(self.outputs / "snapped.png") as im:
                self.assertEqual(im.size, (8, 6))
            colors = ["#ffffff", "#000000"]
            await call("export_palette", colors=colors, output="bw.gpl")
            self.assertEqual(
                (await call("import_palette", source="output:bw.gpl"))["colors"], colors
            )
            self.assertEqual(
                (await call("merge_palette", colors=colors + ["#fefefe"]))["colors"],
                colors,
            )
            self.assertEqual(
                sum(
                    (await call("palette_usage", source="grid.png", colors=colors))[
                        "percentages"
                    ]
                ),
                100,
            )
            pal = await call(
                "shared_palette",
                sources=["grid.png", "one.png"],
                pinned=["#ffffff"],
                count=4,
            )
            self.assertEqual(pal["colors"][0], "#ffffff")
            self.assertTrue(
                (
                    await client.call_tool(
                        "save_palette", dict(name="Extra", colors=colors)
                    )
                ).isError
            )
            self.assertTrue(
                (await client.call_tool("download_models", dict(confirm=True))).isError
            )
            pattern.save(
                self.inputs / "a.gif",
                save_all=True,
                append_images=[Image.new("RGB", pattern.size, "blue")],
                duration=[100, 200],
                loop=0,
            )
            await call("preview_video", source="a.gif", settings=opts, indices=[0, 1])
            await call(
                "preview_video",
                source="a.gif",
                settings=opts,
                indices=[0],
                output="still.png",
            )
            await call(
                "compare_variations",
                source="a.gif",
                frame=1,
                variations=[opts, dict(snapper=dict(pixel_size=2))],
            )
            await call("process_image", source=branch, output="restored.png")
            with Image.open(self.outputs / "restored.png") as im:
                self.assertEqual(im.getpixel((0, 0))[:3], (0, 255, 0))
            await call("analyze_snapper", source="a.gif", snapper=snap, frame=1)
            for suffix in ("frames", "apng", "webp", "gif"):
                name = "export." + suffix
                await finished(
                    await call(
                        "process_video", source="a.gif", output=name, settings=opts
                    )
                )
                if suffix == "frames":
                    self.assertEqual(
                        json.loads(
                            (self.outputs / name / "durations_ms.json").read_text()
                        ),
                        [100, 200],
                    )
                    with (
                        Image.open(self.outputs / name / "000001.png") as frame,
                        Image.open(self.outputs / "still.png") as still,
                    ):
                        self.assertEqual(still.size, (8, 6))
                        self.assertEqual(still.tobytes(), frame.tobytes())
                else:
                    with Image.open(self.outputs / name) as im:
                        self.assertEqual(im.n_frames, 2)
            if shutil.which("ffmpeg") and shutil.which("ffprobe"):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc2=size=32x24:rate=6:duration=1",
                        "-c:v",
                        "libx264",
                        str(self.inputs / "test.mp4"),
                    ],
                    check=True,
                )
                await finished(
                    await call(
                        "process_video",
                        source="test.mp4",
                        output="from-video.frames",
                        settings=dict(dither=False),
                        end=0.5,
                    )
                )
                self.assertEqual(
                    len(list((self.outputs / "from-video.frames").glob("*.png"))), 3
                )
                status = await finished(
                    await call(
                        "process_video",
                        source="test.mp4",
                        output="clip.mp4",
                        settings=settings,
                        end=0.5,
                    )
                )
                self.assertEqual(status["outputs"], ["clip.mp4"])
                self.assertGreater((self.outputs / "clip.mp4").stat().st_size, 0)

    def test_automatic_manual_and_custom_snapper(self):
        from ditherpie.mcp_server import Studio, Settings
        from ditherpie.mcp_media import SnapOptions
        from test_pixel_snapper import enlarged_sprite

        studio = Studio(self.inputs, self.outputs, self.root)
        self.addCleanup(studio.close)
        source, expected = enlarged_sprite()
        source.save(self.inputs / "sprite.png")
        report = studio.analyze_snapper("sprite.png")
        meta = json.loads(report[0])
        self.assertTrue(meta["automatic"])
        self.assertEqual((meta["width"], meta["height"]), expected.size)
        for method in ("median_cut", "octree", "kmeans"):
            with self.subTest(method=method):
                options = SnapOptions(
                    pixel_size=4,
                    quantizer=method,
                    num_colors=2,
                    colors=meta["colors"][::-1],
                    palette_mode="replace",
                )
                studio.process_image(
                    "sprite.png", Settings(snapper=options), method + ".png"
                )
                with Image.open(self.outputs / (method + ".png")) as im:
                    self.assertEqual(im.size, expected.size)
                    self.assertNotEqual(im.getpixel((0, 0)), expected.getpixel((0, 0)))
        studio.process_image(
            "sprite.png",
            Settings(
                snapper=SnapOptions(pixel_size=4, colors=["#123456"]), size=(11, 9)
            ),
            "custom.png",
        )
        with Image.open(self.outputs / "custom.png") as im:
            self.assertEqual(im.size, (11, 9))
            self.assertEqual(im.getcolors(), [(99, (18, 52, 86))])

    def test_quantizer_reduction_and_independent_stages(self):
        from ditherpie.mcp_server import Studio, Settings
        from ditherpie.mcp_media import SnapOptions
        from ditherpie.pixel_snapper import SnapSettings, snap_pixels

        studio = Studio(self.inputs, self.outputs, self.root)
        self.addCleanup(studio.close)
        source = Image.new("RGB", (16, 12))
        source.putdata(
            [(x * 16, y * 20, (x + y) * 8) for y in range(12) for x in range(16)]
        )
        source = source.resize((64, 48), Image.Resampling.NEAREST)
        source.save(self.inputs / "gradient.png")
        for method in ("median_cut", "kmeans", "octree"):
            with self.subTest(method=method):
                opts = SnapOptions(pixel_size=4, quantizer=method, num_colors=8)
                expected = snap_pixels(source, SnapSettings(8, method, 4))
                studio.process_image(
                    "gradient.png", Settings(snapper=opts), method + ".png"
                )
                with Image.open(self.outputs / (method + ".png")) as out:
                    self.assertEqual(out.size, expected.image.size)
                    self.assertEqual(out.tobytes(), expected.image.tobytes())
                    self.assertLessEqual(len(out.getcolors()), 8)
        studio.process_image(
            "gradient.png", Settings(edge=12, dither=False), "plain.png"
        )
        with Image.open(self.outputs / "plain.png") as out:
            self.assertEqual(len(out.getcolors()), 192)
        studio.process_image(
            "gradient.png",
            Settings(
                snapper=SnapOptions(pixel_size=4),
                algorithm="none",
                colors=["#000000", "#ffffff"],
            ),
            "bw.png",
        )
        with Image.open(self.outputs / "bw.png") as out:
            self.assertEqual(len(out.getcolors()), 2)

    def test_edits_and_formats(self):
        from ditherpie.mcp_server import Studio
        from ditherpie.mcp_tools import Edit

        studio = Studio(self.inputs, self.outputs, self.root)
        self.addCleanup(studio.close)
        colors = ["#110022", "#ff1177", "#ffffff"]
        for ext in ("hex", "act", "gpl", "png"):
            studio.export_palette(colors, "colors." + ext)
            self.assertEqual(
                studio.import_palette("output:colors." + ext)["colors"], colors
            )
        studio.edit_pixels(
            "one.png",
            [
                Edit(operation="replace", color=colors[0]),
                Edit(operation="offset", x=2),
                Edit(operation="fill", color=colors[1]),
            ],
            "edited.png",
        )
        with Image.open(self.outputs / "edited.png") as im:
            self.assertEqual(im.getpixel((1, 3)), (255, 17, 119, 255))
            self.assertEqual(im.getpixel((2, 3)), (17, 0, 34, 120))

    def test_opt_in_actions(self):
        from ditherpie.mcp_server import Studio
        from models import download, verify_models

        studio = Studio(
            self.inputs,
            self.outputs,
            self.root,
            allow_downloads=True,
            allow_library_writes=True,
        )
        self.addCleanup(studio.close)
        studio.save_palette("Ink", ["123456"])
        self.assertEqual(studio.list_palettes()["Ink"], ["#123456"])
        with self.assertRaises(ValueError):
            studio.save_palette("Ink", ["abcdef"])
        with self.assertRaises(ValueError):
            studio.download_models()
        with (
            patch.object(download, "check_runtime"),
            patch.object(
                verify_models, "missing_models", return_value=["alias_net.pth"]
            ),
            patch.object(verify_models, "destination", return_value=self.root),
            patch.object(download, "download") as transfer,
        ):
            job = studio.download_models(confirm=True)
            studio.pool.shutdown()
            transfer.assert_called_once()
            self.assertEqual(studio.get_job_status(**job)["state"], "completed")

    def test_bounds_and_cancellation(self):
        from ditherpie.mcp_server import Studio, Settings
        from ditherpie.processing_config import ConfigValidationError
        from threading import Event

        studio = Studio(self.inputs, self.outputs, self.root)
        self.addCleanup(studio.close)
        for name in (
            "../one.png",
            "/one.png",
            "bad:name.png",
            r"C:\temp\one.png",
            "output.json",
        ):
            with self.assertRaises(ValueError):
                studio.target(name)
        with self.assertRaises(ValueError):
            studio.process_batch(["one.png", "one.png"])
        with self.assertRaises(ValueError):
            studio.process_image("one.png", Settings(edge=8192, scale=64))
        with self.assertRaises(ConfigValidationError):
            studio.recipe(Settings(parameters={"bad": True}))
        ready, release = Event(), Event()

        def wait(*args):
            ready.set()
            release.wait(5)

        with patch.object(studio, "render", side_effect=wait) as render:
            job = studio.process_batch(["one.png", "two.jpg"])
            self.assertTrue(ready.wait(5))
            self.assertTrue(studio.cancel_job(**job)["cancellation_requested"])
            release.set()
            studio.pool.shutdown()
            self.assertEqual(render.call_count, 1)
            self.assertEqual(studio.get_job_status(**job)["state"], "cancelled")
