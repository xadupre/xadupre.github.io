import re
import subprocess
import unittest
import xml.etree.ElementTree as ET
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
        self.dashboard_groups = []
        self.current_dashboard_group = None
        self.current_heading = None
        self.dashboard_icon_links = []
        self.current_dashboard_icon_link = None
        self.table_bodies = []
        self.current_table_body = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "div" and "dashboard-group" in attrs.get("class", "").split():
            self.current_dashboard_group = {"title": "", "links": []}
            self.dashboard_groups.append(self.current_dashboard_group)
        elif tag == "h3" and self.current_dashboard_group is not None:
            self.current_heading = []
        elif tag == "nav":
            self.current_nav = (
                attrs.get("aria-labelledby") or attrs.get("aria-label"), []
            )
            self.navs.append(self.current_nav)
        elif tag == "tbody":
            self.current_table_body = []
            self.table_bodies.append((attrs.get("aria-labelledby"), self.current_table_body))
        elif tag == "a":
            self.current_link = [attrs.get("href"), ""]
            if self.current_dashboard_group is not None:
                self.current_dashboard_icon_link = {
                    "href": attrs.get("href"),
                    "label": attrs.get("aria-label"),
                    "title": attrs.get("title"),
                    "icons": [],
                }
        elif tag == "img" and self.current_link is not None:
            self.current_link.append(attrs.get("src"))
            if self.current_dashboard_icon_link is not None:
                self.current_dashboard_icon_link["icons"].append(
                    (attrs.get("alt"), attrs.get("src"))
                )
        elif tag == "svg" and "documentation-icon" in attrs.get("class", "").split():
            self.documentation_icons.append(attrs.get("aria-hidden"))
        elif tag == "script":
            self.scripts.append(attrs.get("src"))

    def handle_data(self, data):
        if self.current_link is not None:
            self.current_link[1] += data
        if self.current_heading is not None:
            self.current_heading.append(data)

    def handle_endtag(self, tag):
        if tag == "h3" and self.current_heading is not None:
            self.current_dashboard_group["title"] = "".join(self.current_heading).strip()
            self.current_heading = None
        elif tag == "a" and self.current_link is not None:
            link = (self.current_link[0], self.current_link[1].strip())
            self.links.append(link)
            if self.current_nav is not None:
                self.current_nav[1].append(link)
            if self.current_table_body is not None:
                self.current_table_body.append(link)
            if self.current_dashboard_group is not None:
                self.current_dashboard_group["links"].append(link)
            if len(self.current_link) > 2:
                self.link_images.append((self.current_link[0], self.current_link[2]))
            self.current_link = None
            if self.current_dashboard_icon_link is not None:
                self.dashboard_icon_links.append(self.current_dashboard_icon_link)
                self.current_dashboard_icon_link = None
        elif tag == "nav":
            self.current_nav = None
        elif tag == "tbody":
            self.current_table_body = None
        elif tag == "div" and self.current_dashboard_group is not None:
            self.current_dashboard_group = None


class TestHomepagePrLayout(unittest.TestCase):
    def test_library_heading_precedes_project_icons(self):
        page = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertRegex(
            page,
            r'<h2 id="libraries-title">C\+\+ / Python libraries</h2>\s*'
            r'<nav class="project-logos" aria-labelledby="libraries-title">',
        )

    def test_project_repositories_and_documentation_are_linked(self):
        parser = RepositoryLinksParser()
        parser.feed((ROOT / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(parser.navs[0][0], "libraries-title")
        self.assertEqual(parser.documentation_icons, ["true"] * 6)
        self.assertEqual(
            parser.navs[0][1],
            [
                ("https://github.com/xadupre/onnx-light", "onnx-light"),
                ("docs/onnx-light/", "Documentation"),
                ("https://github.com/xadupre/onnx-light-cpu", "onnx-light-cpu"),
                ("docs/onnx-light-cpu/", "Documentation"),
                ("https://github.com/xadupre/onnx-light-cuda", "onnx-light-cuda"),
                ("docs/onnx-light-cuda/", "Documentation"),
                (
                    "https://github.com/xadupre/onnx-light-kernel-images",
                    "onnx-light-kernel-images",
                ),
                ("docs/onnx-light-kernel-images/", "Documentation"),
                (
                    "https://github.com/xadupre/yet-another-onnx-builder",
                    "yet-another-onnx-builder",
                ),
                ("docs/yet-another-onnx-builder/", "Documentation"),
                ("https://github.com/xadupre/data-cube", "data-cube"),
                ("docs/data-cube/", "Documentation"),
            ],
        )
        self.assertIn(
            (
                "https://github.com/xadupre/data-cube",
                "https://raw.githubusercontent.com/xadupre/data-cube/main/docs/_static/logo.svg",
            ),
            parser.link_images,
        )
        for href, _ in parser.links:
            if href.startswith("docs/"):
                with self.subTest(href=href):
                    project = href.removeprefix("docs/").rstrip("/")
                    if project in {"onnx-light-cuda", "onnx-light-kernel-images"}:
                        self.assertTrue(
                            (ROOT / ".github/workflows" / f"doc_{project.replace('-', '_')}.yml").is_file()
                        )
                    else:
                        self.assertTrue((ROOT / href / "index.html").is_file())
        self.assertEqual(parser.scripts, [])

    def test_each_homepage_project_has_a_help_tooltip(self):
        page = (ROOT / "index.html").read_text(encoding="utf-8")
        parser = RepositoryLinksParser()
        parser.feed(page)
        projects = [
            (href, href.split("/")[1])
            for href, _ in parser.navs[0][1]
            if href.startswith("docs/")
        ] + parser.navs[1][1]
        tooltips = re.findall(
            r'<div class="project-with-help">\s*<a\b[^>]* href="([^"]+)"[^>]*>.*?</a>\s*'
            r'<span class="project-help" tabindex="0" role="img" aria-label="About ([^"]+)" '
            r'aria-describedby="(?P<description_id>[\w-]+)">\?</span>\s*'
            r'<span class="project-tooltip(?: with-snapshot)?" role="tooltip" id="(?P=description_id)">'
            r'\s*(?:<img class="tooltip-snapshot" src="https://raw\.githubusercontent\.com/[^"]+" alt="[^"]+" loading="lazy" />)?'
            r"([^<>]+)</span>\s*</div>",
            page,
            re.DOTALL,
        )
        self.assertEqual([(href, project) for href, project, _, _ in tooltips], projects)
        self.assertEqual(len({tooltip_id for _, _, tooltip_id, _ in tooltips}), len(projects))
        for _, project, _, description in tooltips:
            with self.subTest(project=project):
                self.assertTrue(description.strip())

    def test_vscode_extensions_banner_follows_projects(self):
        parser = RepositoryLinksParser()
        parser.feed((ROOT / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(
            [nav[0] for nav in parser.navs],
            ["libraries-title", "VS Code extensions", "Dashboards"],
        )
        self.assertEqual(
            parser.navs[1][1],
            [
                ("https://github.com/xadupre/code-review-sankey", "Code Review Sankey"),
                ("https://github.com/xadupre/repro-data-viewer", "ReproDataViewer"),
                ("https://github.com/xadupre/onnx-light-viewer", "onnx-light-viewer"),
            ],
        )
        extension_hrefs = {href for href, _ in parser.navs[1][1]}
        self.assertEqual(
            [image for image in parser.link_images if image[0] in extension_hrefs],
            [
                (
                    "https://github.com/xadupre/code-review-sankey",
                    "https://raw.githubusercontent.com/xadupre/code-review-sankey/main/media/icon.svg",
                ),
                (
                    "https://github.com/xadupre/repro-data-viewer",
                    "https://raw.githubusercontent.com/xadupre/repro-data-viewer/main/media/icon.png",
                ),
                (
                    "https://github.com/xadupre/onnx-light-viewer",
                    "https://raw.githubusercontent.com/xadupre/onnx-light-viewer/main/media/logo.svg",
                ),
            ],
        )
        self.assertEqual(parser.links, [link for _, links in parser.navs for link in links])
        extensions = (ROOT / "index.html").read_text(encoding="utf-8").split(
            'id="extensions-title"', 1)[1].split("</section>", 1)[0]
        self.assertEqual(extensions.count('class="project-tooltip with-snapshot"'), 3)
        self.assertEqual(extensions.count('class="tooltip-snapshot"'), 3)

    def test_dashboard_banner_links_to_all_remaining_pages(self):
        parser = RepositoryLinksParser()
        parser.feed((ROOT / "index.html").read_text(encoding="utf-8"))
        label, links = parser.navs[2]
        self.assertEqual(label, "Dashboards")
        expected = {
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "dashboard").rglob("*.html")
        }
        excluded = {
            "dashboard/onnx-light-viewer/build-durations.html",
            "dashboard/onnx-light-viewer/pr-stats.html",
            "dashboard/devdash-agents/pr-stats.html",
            "dashboard/onnx-light/lost-compute.html",
            "dashboard/onnx/lost-compute.html",
            "dashboard/onnx/build-durations.html",
            "dashboard/onnx-light/cgen-comparison.html",
            "dashboard/yet-another-onnx-builder/model-validate.html",
            "dashboard/benchmark-methodology.html",
        }
        self.assertTrue(expected)
        expected -= excluded
        self.assertEqual({href for href, _ in links}, expected)
        self.assertEqual(len(links), len(expected))
        for href, text in links:
            with self.subTest(href=href):
                self.assertTrue(text)
        pr_pages = {
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "dashboard").rglob("*.html")
            if path.name in {"pr-stats.html", "pr-activity.html"}
        }
        pr_pages -= excluded
        pr_group = next(
            group for group in parser.dashboard_groups
            if group["title"] == "Pull request activity"
        )
        self.assertEqual({href for href, _ in pr_group["links"]}, pr_pages)

    def test_project_releases_covers_homepage_libraries_and_extensions(self):
        homepage = RepositoryLinksParser()
        homepage.feed((ROOT / "index.html").read_text(encoding="utf-8"))
        projects = [
            link for _, links in homepage.navs[:2]
            for link in links if link[0].startswith("https://github.com/")
        ]
        overview = next(group for group in homepage.dashboard_groups if group["title"] == "Overview")
        page = "dashboard/project-releases.html"
        self.assertIn(page, [href for href, _ in overview["links"]])
        dashboard = RepositoryLinksParser()
        dashboard.feed((ROOT / page).read_text(encoding="utf-8"))
        self.assertEqual(dashboard.links[0], ("../index.html", "\u2190 back to home"))
        self.assertEqual(dashboard.table_bodies[0][1], projects)
        self.assertEqual(
            dashboard.scripts, ["../assets/github-latest-release.js", "../assets/project-releases.js"]
        )
        self.assertTrue((ROOT / "assets/project-releases.js").is_file())

    def test_release_environments_covers_homepage_projects(self):
        homepage = RepositoryLinksParser()
        homepage.feed((ROOT / "index.html").read_text(encoding="utf-8"))
        projects = [
            link for _, links in homepage.navs[:2]
            for link in links if link[0].startswith("https://github.com/")
        ]
        overview = next(group for group in homepage.dashboard_groups if group["title"] == "Overview")
        page = "dashboard/release-environments.html"
        self.assertIn(page, [href for href, _ in overview["links"]])
        source = (ROOT / page).read_text(encoding="utf-8")
        dashboard = RepositoryLinksParser()
        dashboard.feed(source)
        self.assertEqual(dashboard.links[0], ("../index.html", "\u2190 back to home"))
        self.assertEqual([links[0] for _, links in dashboard.table_bodies], projects)
        self.assertEqual(
            re.findall(r'data-repository="([^"]+)"', source),
            [href.removeprefix("https://github.com/") for href, _ in projects],
        )
        self.assertEqual(
            dashboard.scripts, ["../assets/github-latest-release.js", "../assets/release-environments.js"]
        )
        subprocess.run(
            [
                "node", "--test",
                *(str(ROOT / "scripts/tests" / name) for name in (
                    "github_latest_release.test.cjs",
                    "project_releases.test.cjs",
                    "release_environments.test.cjs",
                )),
            ],
            check=True, capture_output=True, text=True,
        )

    def test_project_releases_groups_external_projects_separately(self):
        page = (ROOT / "dashboard/project-releases.html").read_text(encoding="utf-8")
        dashboard = RepositoryLinksParser()
        dashboard.feed(page)
        label, links = dashboard.table_bodies[1]
        self.assertEqual(label, "external-projects-title")
        self.assertIn(f'<th id="{label}" scope="rowgroup" colspan="4">', page)
        repositories = [
            "onnx/onnx",
            "microsoft/onnxruntime",
            "microsoft/onnxruntime-genai",
            "microsoft/onnxruntime-extensions",
            "vllm-project/vllm",
            "localai-org/vllm.cpp",
            "sgl-project/sglang",
            "ollama/ollama",
            "ggml-org/llama.cpp",
            "scikit-learn/scikit-learn",
            "pytorch/pytorch",
            "tensorflow/tensorflow",
            "triton-lang/triton",
            "huggingface/transformers",
            "scikit-learn-contrib/category_encoders",
            "scikit-learn-contrib/imbalanced-learn",
            "jax-ml/jax",
            "microsoft/LightGBM",
            "google-ai-edge/LiteRT",
            "pandas-dev/pandas",
            "perpetual-ml/perpetual",
            "pola-rs/polars",
            "sebp/scikit-survival",
            "sktime/sktime",
            "statsmodels/statsmodels",
            "dmlc/xgboost",
        ]
        self.assertCountEqual(
            [href for href, _ in links],
            [f"https://github.com/{repo}" for repo in repositories],
        )

    def test_dashboard_links_have_accessible_icons(self):
        parser = RepositoryLinksParser()
        parser.feed((ROOT / "index.html").read_text(encoding="utf-8"))
        links = parser.navs[2][1]
        self.assertEqual(
            [icon["href"] for icon in parser.dashboard_icon_links],
            [href for href, _ in links],
        )
        icon_paths = set()
        for link in parser.dashboard_icon_links:
            with self.subTest(href=link["href"]):
                self.assertTrue(link["label"])
                self.assertEqual(link["title"], link["label"])
                self.assertEqual(len(link["icons"]), 1)
                alt, reference = link["icons"][0]
                self.assertEqual(alt, "")
                self.assertTrue(reference and reference.startswith("assets/icons/"))
                icon_paths.add(ROOT / reference)
        for path in icon_paths:
            with self.subTest(icon=path):
                self.assertEqual(
                    ET.parse(path).getroot().tag, "{http://www.w3.org/2000/svg}svg"
                )

    def test_shared_activity_dashboards_use_shared_assets(self):
        for project, repo in (
            ("onnxruntime", "microsoft/onnxruntime"),
            ("onnxruntime-genai", "microsoft/onnxruntime-genai"),
            ("onnxruntime-extensions", "microsoft/onnxruntime-extensions"),
            ("data-cube", "xadupre/data-cube"),
            ("sglang", "sgl-project/sglang"),
            ("vllm.cpp", "localai-org/vllm.cpp"),
            ("scikit-learn", "scikit-learn/scikit-learn"),
        ):
            with self.subTest(project=project):
                self._check_shared_activity_dashboard(project, repo)

    def _check_shared_activity_dashboard(self, project, repo):
        page = (ROOT / f"dashboard/{project}/pr-activity.html").read_text(
            encoding="utf-8"
        )
        self.assertIn(f'data-pr-activity="{repo}"', page)
        self.assertIn(f'href="https://github.com/{repo}/pulls"', page)
        self.assertIn('src="../../assets/chart-loader.js"', page)
        self.assertIn('href="../../assets/pr-activity.css"', page)
        self.assertIn('src="../../assets/pr-activity.js"', page)
        self.assertIn('src="../../assets/last-updated.js"', page)
        self.assertLess(page.index("pr-activity.js"), page.index("last-updated.js"))
        name = f"record_{project.replace('-', '_')}_pr_activity.yml"
        self.assertFalse((ROOT / ".github/workflows" / name).exists())


if __name__ == "__main__":
    unittest.main()
