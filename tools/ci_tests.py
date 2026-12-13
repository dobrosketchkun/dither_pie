"""Run the complete unittest suite with separate processing and desktop reports."""

import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / '__temp__' / 'ci-reports'


class DesktopResult(unittest.TextTestResult):
    def capture(self, test):
        # Only capture on disposable GitHub hosts. Never capture a developer desktop.
        if os.environ.get('DITHERPIE_RUNNER') != 'github-hosted':
            return
        try:
            import tkinter as tk
            from PIL import ImageGrab
            root = tk._default_root
            if root is None:
                return
            window = root.grab_current() or root
            window = window.winfo_toplevel()
            x, y = window.winfo_rootx(), window.winfo_rooty()
            bounds = (x, y, x + window.winfo_width(), y + window.winfo_height())
            image = ImageGrab.grab(bbox=bounds)
            image.save(REPORTS / (test.id().split(' ')[0] + '.png'))
        except Exception as exc:
            print(f'Could not capture test window: {exc}', file=self.stream)

    def addFailure(self, test, err):
        self.capture(test)
        super().addFailure(test, err)

    def addError(self, test, err):
        self.capture(test)
        super().addError(test, err)

    def addSubTest(self, test, subtest, err):
        if err is not None:
            self.capture(test)
        super().addSubTest(test, subtest, err)


def cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases(item)
        else:
            yield item


def main():
    sys.path.insert(0, str(ROOT))
    REPORTS.mkdir(parents=True, exist_ok=True)
    suites = {'processing': unittest.TestSuite(), 'desktop': unittest.TestSuite()}
    for test in cases(unittest.defaultTestLoader.discover(str(ROOT / 'tests'))):
        module = test.id().split('.')[0]
        group = 'desktop' if 'gui' in module or module.startswith('test_ui_') else 'processing'
        suites[group].addTest(test)

    success = True
    for group, suite in suites.items():
        print(f'::group::{group} tests', flush=True)
        runner = unittest.TextTestRunner(
            verbosity=2, resultclass=DesktopResult if group == 'desktop' else unittest.TextTestResult)
        result = runner.run(suite)
        print('::endgroup::', flush=True)
        passed = result.wasSuccessful() and result.testsRun > 0
        success &= passed
        summary = (f"{group} — {'PASS' if passed else 'FAIL'} — {result.testsRun} tests, "
                   f"{len(result.failures)} failures, {len(result.errors)} errors, "
                   f"{len(result.skipped)} skipped")
        print(summary, flush=True)
        if os.environ.get('GITHUB_STEP_SUMMARY'):
            with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as output:
                print(f'- {summary}', file=output)
        with (REPORTS / f'{group}.txt').open('w', encoding='utf-8') as report:
            print(summary, file=report)
            for test, detail in result.failures + result.errors:
                print(test, detail, sep='\n', file=report)
            for test, reason in result.skipped:
                print('Skipped', test, reason, file=report)
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
