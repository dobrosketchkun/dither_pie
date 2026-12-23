"""Entry point of packaged releases, and their offline smoke test.

The platform launcher sets DITHER_PIE_HOME to the folder that holds the
user's settings, palettes, weights and PyTorch. A source checkout does not
use this file: run dither_pie.py there.
"""

import os
from pathlib import Path
import shutil
import sys
import threading
import traceback

APP = Path(__file__).resolve().parents[1]


def prepare():
    for name in ('stdout', 'stderr'):  # Both are missing under pythonw.exe.
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, 'w'))
    home = os.environ.get('DITHER_PIE_HOME')
    if home and not Path(home, 'palette.json').exists():
        # The user's palette file is created once and never replaced by an update.
        shutil.copyfile(APP / 'palette.json', Path(home, 'palette.json'))
    from ditherpie import neural_runtime

    neural_runtime.activate()


def smoke():
    from importlib.util import find_spec
    import tempfile

    from PIL import Image
    from ditherpie import neural_runtime
    from ditherpie.dithering_lib import DitherMode
    from ditherpie.render_engine import DitherRequest, generate_palette
    from ui.modern.app import ModernApp
    from ui.modern.dialogs import gallery_images, ModeGallery

    assert Path('palette.json').exists()
    assert find_spec('torch') is None and neural_runtime.installable()
    start = Path.cwd()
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
            os.chdir(start)


def main():
    testing = sys.argv[1:] == ['--offline-test']
    sys.path.insert(0, str(APP))
    from ditherpie import updates

    if not sys.argv[1:] and updates.pending():
        # Downloaded earlier and left for the next start.
        updates.restart()
        return
    if not testing:
        # Deleting the previous Python takes minutes of disk time. Next to
        # start-up it kept the window from appearing for as long.
        cleaner = threading.Timer(90, updates.clean)
        cleaner.daemon = True
        cleaner.start()
    try:
        prepare()
        if testing:
            smoke()
            print('Offline test passed.')
            return
        sys.argv[0] = str(APP / 'dither_pie.py')
        from dither_pie import main as run

        run()
    except Exception:
        Path(os.environ.get('DITHER_PIE_HOME', '.'), 'DitherPie.error.txt').write_text(
            traceback.format_exc(), encoding='utf-8'
        )
        raise


if __name__ == '__main__':
    main()
