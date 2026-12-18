"""Tests for dashboards after collector migration and cleanup."""

import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PUBLIC_DATA = "https://raw.githubusercontent.com/xadupre/_public_data/main/"


class TestMigratedDashboardIntegration(unittest.TestCase):
    def test_browser_behavior(self):
        subprocess.run(
            [
                "node",
                "--test",
                *(
                    str(ROOT / "scripts/tests" / name)
                    for name in (
                        "github_release_downloads.test.cjs",
                        "github_stars.test.cjs",
                        "vscode_downloads.test.cjs",
                    )
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_downloads_and_stars_pages_use_public_data(self):
        for page, script, data in (
            (
                "github-release-downloads",
                "github-release-downloads",
                "github-release-downloads/index.json",
            ),
            ("github-stars", "github-stars", "github-stars.json"),
            ("vscode-downloads", "vscode-downloads", "vscode-downloads.json"),
        ):
            with self.subTest(page=page):
                text = (ROOT / "dashboard" / f"{page}.html").read_text(encoding="utf-8")
                self.assertIn(f"../assets/{script}.js", text)
                self.assertIn(PUBLIC_DATA + data, text)
        release_page = (ROOT / "dashboard/github-release-downloads.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("GitHub-generated source archives", release_page)

    def test_onnxruntime_package_size_dashboard(self):
        page = (ROOT / "dashboard/onnxruntime/package-size.html").read_text(
            encoding="utf-8"
        )
        self.assertIn(PUBLIC_DATA + "onnxruntime/release_sizes.json", page)
        self.assertIn("loadChartJs()", page)
        self.assertIn("row.package === select.value", page)
        self.assertIn("row.size / 1048576", page)
        self.assertIn("encodeURIComponent(row.version)", page)
        self.assertNotIn("innerHTML", page)

    def test_torch_coverage_source_link(self):
        page = (
            ROOT / "dashboard/yet-another-onnx-builder/torch-coverage.html"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "https://github.com/xadupre/_public_data/blob/main/scripts/record_torch_coverage.py",
            page,
        )


if __name__ == "__main__":
    unittest.main()
