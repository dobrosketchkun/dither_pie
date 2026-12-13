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
            self.assertEqual(len(tools.tools), 12)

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
