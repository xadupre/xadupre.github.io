"""Model benchmark dashboard wiring and browser behavior."""

import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.scripts = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "script":
            self.scripts.append(attrs.get("src"))
        if tag == "a":
            self.links.append(attrs.get("href"))


class TestModelBenchmarkDashboard(unittest.TestCase):
    def test_dashboard_wiring(self):
        path = ROOT / "dashboard/onnx-light/model-benchmark.html"
        parser = PageParser()
        page = path.read_text(encoding="utf-8")
        parser.feed(page)
        self.assertTrue(
            {
                "scenario",
                "machine",
                "metric",
                "operations",
            }
            <= parser.ids
        )
        self.assertNotIn("operation", parser.ids)
        self.assertRegex(page, r'<select id="scenario">\s*<option value="">')
        self.assertEqual(
            parser.scripts,
            [
                "../../assets/chart-loader.js",
                "../../assets/model-benchmark.js",
                "../../assets/last-updated.js",
            ],
        )
        for reference in parser.scripts + parser.links:
            if not reference.startswith("https:"):
                self.assertTrue((path.parent / reference).is_file(), reference)
        self.assertIn("metadata-only", page)
        self.assertIn("onnx.helper", page)
        self.assertIn("model-benchmark.html", (ROOT / "index.html").read_text())

    def test_browser_behavior(self):
        result = subprocess.run(
            ["node", "--test", str(ROOT / "scripts/tests/model_benchmark.test.cjs")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
