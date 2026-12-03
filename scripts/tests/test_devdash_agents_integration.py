"""Tests for devdash-agents pull request statistics wiring."""

from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


class TestDevdashAgentsIntegration(unittest.TestCase):
    def test_obsolete_project_removed(self):
        for path in (
            "docs/arranged-agents",
            "dashboard/arranged-agents",
            ".github/workflows/build_arranged_agents_docs.yml",
        ):
            with self.subTest(path=path):
                self.assertFalse((ROOT / path).exists())

    def test_dashboard_uses_project_cache_and_shared_scripts(self):
        text = (
            ROOT / "dashboard/devdash-agents/pr-stats.html"
        ).read_text(encoding="utf-8")
        self.assertIn('const REPO = "devdash-agents";', text)
        self.assertIn(
            'const CSV_URL = "https://raw.githubusercontent.com/xadupre/_public_data/main/devdash-agents/pr_stats.csv";',
            text,
        )
        self.assertIn(
            'data-source="https://raw.githubusercontent.com/xadupre/_public_data/main/devdash-agents/pr_stats.csv"', text
        )
        self.assertIn('data-pr-activity="xadupre/devdash-agents"', text)
        self.assertIn('href="../../assets/pr-activity.css"', text)
        for script in (
            "chart-loader.js",
            "pr-review-stats.js",
            "pr-activity.js",
            "last-updated.js",
        ):
            with self.subTest(script=script):
                self.assertIn(f'src="../../assets/{script}"', text)
        self.assertIn("r.status === 404", text)
        self.assertIn("rows.length === 0", text)
        self.assertNotIn("onnx-light-viewer", text)

    def test_dashboard_preserves_existing_behavior(self):
        reference = (
            ROOT / "dashboard/onnx-light-viewer/pr-stats.html"
        ).read_text(encoding="utf-8")
        text = (
            ROOT / "dashboard/devdash-agents/pr-stats.html"
        ).read_text(encoding="utf-8")
        self.assertEqual(text, reference.replace("onnx-light-viewer", "devdash-agents"))

if __name__ == "__main__":
    unittest.main()
