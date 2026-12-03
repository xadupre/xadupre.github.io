import re
import unittest
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class RepositoryLinksParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.scripts = []
        self.current_link = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a":
            self.current_link = [attrs.get("href"), ""]
        elif tag == "script":
            self.scripts.append(attrs.get("src"))

    def handle_data(self, data):
        if self.current_link is not None:
            self.current_link[1] += data

    def handle_endtag(self, tag):
        if tag == "a" and self.current_link is not None:
            self.links.append((self.current_link[0], self.current_link[1].strip()))
            self.current_link = None


class TestHomepagePrLayout(unittest.TestCase):
    def test_workflow_badges_link_to_current_workflows(self):
        page = (ROOT / "index_data.html").read_text(encoding="utf-8")
        badges = re.findall(
            r'<a href="(https://github\.com/xadupre/[^"]+/actions/workflows/[^"]+\.yml)"'
            r'[^>]*><img src="([^"]+)"',
            page,
        )
        self.assertTrue(badges)
        migrated = False
        for href, image in badges:
            with self.subTest(href=href):
                self.assertEqual(image, href + "/badge.svg")
                if "/xadupre.github.io/" in href:
                    path = ROOT / ".github/workflows" / href.rsplit("/", 1)[-1]
                    self.assertTrue(path.is_file())
                elif "/_public_data/" in href:
                    migrated = True
        self.assertTrue(migrated)

    def test_only_requested_repositories_are_linked(self):
        parser = RepositoryLinksParser()
        parser.feed((ROOT / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(
            parser.links,
            [
                ("https://github.com/xadupre/onnx-light", "onnx-light"),
                ("https://github.com/xadupre/onnx-light-cpu", "onnx-light-cpu"),
                (
                    "https://github.com/xadupre/yet-another-onnx-builder",
                    "yet-another-onnx-builder",
                ),
            ],
        )
        self.assertEqual(parser.scripts, [])

    def test_sglang_dashboard_and_collection_use_same_repository(self):
        page = (ROOT / "dashboard/sglang/pr-activity.html").read_text(encoding="utf-8")
        self.assertIn('data-pr-activity="sgl-project/sglang"', page)
        self.assertIn('src="../../assets/chart-loader.js"', page)
        self.assertIn('href="../../assets/pr-activity.css"', page)
        self.assertIn('src="../../assets/pr-activity.js"', page)
        self.assertIn('src="../../assets/last-updated.js"', page)
        self.assertLess(page.index("pr-activity.js"), page.index("last-updated.js"))
        name = "record_sglang_pr_activity.yml"
        self.assertFalse((ROOT / ".github/workflows" / name).exists())
        self.assertIn(
            f"https://github.com/xadupre/_public_data/actions/workflows/{name}",
            (ROOT / "index_data.html").read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
