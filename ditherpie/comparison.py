"""Shared contact sheets for desktop and MCP previews."""

from math import ceil

from PIL import Image, ImageDraw, ImageOps


def sheet(items, width=320, height=224, columns=3):
    cols = min(len(items), columns)
    out = Image.new('RGB', (cols * width, ceil(len(items) / cols) * height), '#202329')
    draw = ImageDraw.Draw(out)
    for i, (name, image) in enumerate(items):
        tile = ImageOps.contain(image, (width - 16, height - 36), Image.Resampling.NEAREST)
        x, y = (i % cols) * width, (i // cols) * height
        out.paste(
            tile,
            (x + (width - tile.width) // 2, y + 8),
            tile.getchannel('A') if 'A' in tile.getbands() else None,
        )
        draw.text((x + 10, y + height - 23), name, fill='white')
    return out
