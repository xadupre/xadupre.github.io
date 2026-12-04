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
        self.navs = []
        self.current_nav = None
        self.link_images = []
        self.documentation_icons = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "nav":
            self.current_nav = (attrs.get("aria-label"), [])
            self.navs.append(self.current_nav)
        elif tag == "a":
            self.current_link = [attrs.get("href"), ""]
        elif tag == "img" and self.current_link is not None:
            self.current_link.append(attrs.get("src"))
        elif tag == "svg" and "documentation-icon" in attrs.get("class", "").split():
            self.documentation_icons.append(attrs.get("aria-hidden"))
        elif tag == "script":
            self.scripts.append(attrs.get("src"))

    def handle_data(self, data):
        if self.current_link is not None:
            self.current_link[1] += data

    def handle_endtag(self, tag):
        if tag == "a" and self.current_link is not None:
            link = (self.current_link[0], self.current_link[1].strip())
            self.links.append(link)
            if self.current_nav is not None:
                self.current_nav[1].append(link)
            if len(self.current_link) > 2:
                self.link_images.append((self.current_link[0], self.current_link[2]))
            self.current_link = None
        elif tag == "nav":
            self.current_nav = None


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

    def test_project_repositories_and_documentation_are_linked(self):
        parser = RepositoryLinksParser()
        parser.feed((ROOT / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(parser.navs[0][0], "Projects")
        self.assertEqual(parser.documentation_icons, ["true", "true", "true"])
        self.assertEqual(
            parser.navs[0][1],
            [
                ("https://github.com/xadupre/onnx-light", "onnx-light"),
                ("docs/onnx-light/", "Documentation"),
                ("https://github.com/xadupre/onnx-light-cpu", "onnx-light-cpu"),
                ("docs/onnx-light-cpu/", "Documentation"),
                (
                    "https://github.com/xadupre/yet-another-onnx-builder",
                    "yet-another-onnx-builder",
                ),
                ("docs/yet-another-onnx-builder/", "Documentation"),
            ],
        )
        for href, _ in parser.links:
            if href.startswith("docs/"):
                with self.subTest(href=href):
                    self.assertTrue((ROOT / href / "index.html").is_file())
        self.assertEqual(parser.scripts, [])

    def test_vscode_extensions_banner_follows_projects(self):
        parser = RepositoryLinksParser()
        parser.feed((ROOT / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(
            [nav[0] for nav in parser.navs],
            ["Projects", "VS Code extensions", "Dashboards"],
        )
        self.assertEqual(
            parser.navs[1][1],
            [
                ("https://github.com/xadupre/code-review-sankey", "Code Review Sankey"),
                ("https://github.com/xadupre/repro-data-viewer", "ReproDataViewer"),
            ],
        )
        self.assertEqual(
            parser.link_images[-2:],
            [
                (
                    "https://github.com/xadupre/code-review-sankey",
                    "https://raw.githubusercontent.com/xadupre/code-review-sankey/main/media/icon.svg",
                ),
                (
                    "https://github.com/xadupre/repro-data-viewer",
                    "https://raw.githubusercontent.com/xadupre/repro-data-viewer/main/media/icon.png",
                ),
            ],
        )
        self.assertEqual(parser.links, [link for _, links in parser.navs for link in links])

    def test_dashboard_banner_links_to_all_remaining_pages(self):
        parser = RepositoryLinksParser()
        parser.feed((ROOT / "index.html").read_text(encoding="utf-8"))
        label, links = parser.navs[2]
        self.assertEqual(label, "Dashboards")
        expected = {
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "dashboard").rglob("*.html")
        }
        self.assertTrue(expected)
        self.assertEqual({href for href, _ in links}, expected)
        self.assertEqual(len(links), len(expected))
        for href, text in links:
            with self.subTest(href=href):
                self.assertTrue(text)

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
