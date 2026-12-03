"""Tests that dashboard pages expose a "Data last updated" footer."""

from __future__ import annotations

import os
import re
import subprocess
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
PUBLIC_DATA_ROOT = "https://raw.githubusercontent.com/xadupre/_public_data/main/"

# (page path relative to repo root, depth from repo root to the page's dir)
PAGES = [
    ("index_data.html", 0),
    ("dashboard/pypi-downloads.html", 1),
    ("dashboard/github-release-downloads.html", 1),
    ("dashboard/vscode-downloads.html", 1),
    ("dashboard/mbext/class-coverage.html", 2),
    ("dashboard/onnx/stats.html", 2),
    ("dashboard/onnx/pr-activity.html", 2),
    ("dashboard/onnx/backend-test-coverage.html", 2),
    ("dashboard/onnx/build-durations.html", 2),
    ("dashboard/onnxruntime/pr-activity.html", 2),
    ("dashboard/onnx-light/backend-test-coverage.html", 2),
    ("dashboard/onnx-light/build-durations.html", 2),
    ("dashboard/onnx-light/package-size.html", 2),
    ("dashboard/onnx-light/pr-stats.html", 2),
    ("dashboard/onnx-light/schema-comparison.html", 2),
    ("dashboard/onnx-light/shape-inference-coverage.html", 2),
    ("dashboard/onnx-light/inplace-reuse-coverage.html", 2),
    ("dashboard/onnx-light/release-after-coverage.html", 2),
    ("dashboard/onnx-light/constant-info-coverage.html", 2),
    ("dashboard/onnx-light/cgen-comparison.html", 2),
    ("dashboard/onnx-light/lost-compute.html", 2),
    ("dashboard/onnx-light-cpu/backend-end-coverage.html", 2),
    ("dashboard/onnx-light-cpu/cpu-benchmark.html", 2),
    ("dashboard/onnx-light-cpu/package-size.html", 2),
    ("dashboard/yet-another-onnx-builder/build-durations.html", 2),
    ("dashboard/yet-another-onnx-builder/model-validate.html", 2),
    ("dashboard/yet-another-onnx-builder/package-size.html", 2),
    ("dashboard/yet-another-onnx-builder/pr-stats.html", 2),
    ("dashboard/yet-another-onnx-builder/sklearn-coverage.html", 2),
    ("dashboard/yet-another-onnx-builder/torch-coverage.html", 2),
    ("dashboard/yet-another-onnxruntime-extensions/pr-stats.html", 2),
]

FOOTER_RE = re.compile(
    r'<footer\b[^>]*\bclass="data-updated"[^>]*\bdata-source="([^"]+)"'
)
SCRIPT_RE = re.compile(r'<script\s+src="((?:\.\./)*)assets/last-updated\.js"')


class TestLastUpdatedFooter(unittest.TestCase):
    def test_browser_behavior(self):
        result = subprocess.run(
            [
                "node",
                "--test",
                os.path.join(HERE, "last_updated.test.cjs"),
                os.path.join(HERE, "pypi_downloads.test.cjs"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_helper_script_exists(self):
        path = os.path.join(REPO_ROOT, "assets", "last-updated.js")
        self.assertTrue(os.path.isfile(path), f"missing helper: {path}")

    def test_pages_have_footer_and_script(self):
        for rel, depth in PAGES:
            with self.subTest(page=rel):
                full = os.path.join(REPO_ROOT, rel)
                self.assertTrue(os.path.isfile(full), f"missing page: {rel}")
                with open(full, encoding="utf-8") as fh:
                    text = fh.read()

                m = FOOTER_RE.search(text)
                self.assertIsNotNone(m, f"{rel}: missing data-updated footer")
                sources = [s.strip() for s in m.group(1).split(",") if s.strip()]
                self.assertTrue(sources, f"{rel}: empty data-source")

                for src in sources:
                    self.assertTrue(
                        src.startswith(PUBLIC_DATA_ROOT),
                        f"{rel}: data-source is not in _public_data: {src}",
                    )

                s = SCRIPT_RE.search(text)
                self.assertIsNotNone(s, f"{rel}: missing last-updated.js include")
                expected_prefix = "../" * depth
                self.assertEqual(
                    s.group(1),
                    expected_prefix,
                    f"{rel}: wrong script path prefix",
                )

    def test_dashboard_data_files_do_not_use_relative_paths(self):
        paths = [os.path.join(REPO_ROOT, "index_data.html")]
        paths.extend(
            os.path.join(REPO_ROOT, "assets", name)
            for name in os.listdir(os.path.join(REPO_ROOT, "assets"))
            if name.endswith(".js")
        )
        for directory, _, filenames in os.walk(os.path.join(REPO_ROOT, "dashboard")):
            paths.extend(
                os.path.join(directory, name)
                for name in filenames
                if name.endswith(".html")
            )
        for path in paths:
            with self.subTest(path=path), open(path, encoding="utf-8") as stream:
                self.assertNotRegex(
                    stream.read(),
                    r"""["'`](?:\./|\.\./)+[^"'`]+\.(?:csv|json)(?:\.gz)?["'`]""",
                    path,
                )


if __name__ == "__main__":
    unittest.main()
