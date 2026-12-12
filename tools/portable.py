"""Windowed launcher and offline smoke test for portable builds."""

import multiprocessing
import os
from pathlib import Path
import sys
import tempfile


def smoke():
    from PIL import Image
    from ui.modern.app import ModernApp
    from ui.modern.dialogs import gallery_images, ModeGallery
    from ditherpie.render_engine import DitherRequest
    from ditherpie.dithering_lib import DitherMode

    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            app = ModernApp()
            try:
                app.update()
                assert len(gallery_images()) == len(DitherMode)
                gallery = ModeGallery(app)
                gallery.update()
                gallery.draw()
                assert len(gallery.visible) == 2
                assert all(pane.photo is not None for pane in gallery.panes[:2])
                gallery.close()
                assert app.tk.call('package', 'present', 'tkdnd')
                source = Image.linear_gradient('L').resize((32, 32)).convert('RGB')
                from ditherpie.render_engine import generate_palette
                colors = tuple(generate_palette(source, 'K-means', 4))
                for mode in DitherMode:
                    image, _ = DitherRequest(mode.value, 4, False, 'Embedded', colors, {}).render(source)
                    assert image.size == source.size
                    image.save('result.png')
                    app._source_loaded(image, None)
                    app.update()
                assert Path('result.png').exists()
            finally:
                app.destroy()
        finally:
            os.chdir(Path(sys.executable).parent)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    if sys.stdout is None:
        sys.stdout = open(os.devnull, 'w')
    if sys.stderr is None:
        sys.stderr = open(os.devnull, 'w')
    if sys.argv[1:] == ['--offline-test']:
        try:
            smoke()
        except Exception:
            import traceback

            Path(sys.executable).with_suffix('.error.txt').write_text(
                traceback.format_exc(), encoding='utf-8'
            )
            sys.exit(1)
    else:
        os.chdir(Path(sys.executable).parent)
        from dither_pie import main

        main()
