"""Tests for pull request activity dashboards."""

from __future__ import annotations

import os
import re
import subprocess
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))


class TestPrActivityDashboard(unittest.TestCase):
    def test_browser_logic(self):
        subprocess.run(
            [
                "node",
                "--test",
                os.path.join(HERE, "pr_activity.test.cjs"),
                os.path.join(HERE, "lost_compute.test.cjs"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_onnx_lost_compute_uses_daily_pr_activity(self):
        root = os.path.dirname(os.path.dirname(HERE))
        path = os.path.join(root, "dashboard", "onnx", "lost-compute.html")
        with open(path, encoding="utf-8") as stream:
            page = stream.read()
        self.assertIn(
            'const PR_CSV_URL = "https://raw.githubusercontent.com/xadupre/_public_data/main/onnx/pr_activity.csv";',
            page,
        )
        self.assertIn('"merged_prs_1d"', page)
        self.assertIn("bucket.count += r.mergedCount;", page)
        self.assertNotIn("pr_stats.csv", page)

    def test_all_statistics_pages_include_activity(self):
        root = os.path.dirname(os.path.dirname(HERE))
        with open(
            os.path.join(root, "assets", "pr-activity.js"), encoding="utf-8"
        ) as stream:
            script = stream.read()
        with open(os.path.join(root, "index_data.html"), encoding="utf-8") as stream:
            linked_pages = re.findall(
                r'href="(dashboard/[^"/]+/pr-stats\.html)"', stream.read()
            )
        self.assertTrue(linked_pages)
        pages = set(Path(root, "dashboard").glob("*/pr-stats.html"))
        pages.update(Path(root, page) for page in linked_pages)
        pages = sorted(pages)
        self.assertTrue(pages)
        for path in pages:
            project = path.parent.name
            repository = f"xadupre/{project}"
            with self.subTest(project=project):
                with path.open(encoding="utf-8") as stream:
                    page = stream.read()
                self.assertIn(f'data-pr-activity="{repository}"', page)
                self.assertIn('src="../../assets/pr-activity.js"', page)
                self.assertIn('href="../../assets/pr-activity.css"', page)
                self.assertIn(
                    f"https://raw.githubusercontent.com/xadupre/_public_data/main/{project}/pr_stats.csv",
                    page,
                )
                self.assertIn('id="chartActivity"', page)
                self.assertIn('id="lastObservationsBody"', page)
                self.assertLess(
                    page.index("pr-activity.js"), page.index("last-updated.js")
                )
        for chart in ("chartOpen", "chartActivity", "chartAge", "chartAgeDistribution"):
            self.assertIn(f'data-id="{chart}"', script)
        self.assertIn('unit: "day"', script)
        self.assertIn('yAxisID: "yMerged"', script)
        self.assertIn("row[key] / 7", script)
        self.assertIn("10 latest open pull requests", script)
        self.assertIn("10 oldest open pull requests", script)
        self.assertIn("ages_days", script)
        self.assertIn("pr_activity.csv", script)
        self.assertIn("open_pulls.json", script)
        self.assertIn("root.querySelector", script)
        self.assertNotIn("document.getElementById", script)
        self.assertIn("link.textContent =", script)

    def test_dashboard_age_series_use_separate_axes(self):
        root = os.path.dirname(os.path.dirname(HERE))
        for project, options in (("onnx", "options"), ("onnxruntime", "commonOptions")):
            with self.subTest(project=project):
                page = os.path.join(root, "dashboard", project, "pr-activity.html")
                with open(page, encoding="utf-8") as stream:
                    text = stream.read()
                age_chart = text.split('getElementById("chartAge"), {', 1)[1].split(
                    'const body = document.getElementById("observationsBody")', 1
                )[0]
                self.assertIn('data: points("age"), yAxisID: "y"', age_chart)
                self.assertIn(
                    'data: points("mergedAge"), yAxisID: "yMerged"', age_chart
                )
                self.assertIn(f"...{options},", age_chart)
                self.assertIn(f"...{options}.scales,", age_chart)
                for axis, position, label in (
                    ("y", "left", "average open age (days)"),
                    ("yMerged", "right", "average merged age (365d, days)"),
                ):
                    self.assertRegex(
                        age_chart,
                        rf"{axis}: \{{\s*\.\.\.{options}\.scales\.y,\s*"
                        rf'position: "{position}",\s*'
                        rf'title: \{{ display: true, text: "{re.escape(label)}"',
                    )
                self.assertIn("grid: { drawOnChartArea: false }", age_chart)
                self.assertNotIn(
                    "yMerged", text.split('getElementById("chartAge"), {', 1)[0]
                )

    def test_dashboards_are_wired(self):
        root = os.path.dirname(os.path.dirname(HERE))
        for project in ("onnx", "onnxruntime", "vllm", "llama.cpp", "ollama"):
            page = os.path.join(root, "dashboard", project, "pr-activity.html")
            with open(page, encoding="utf-8") as stream:
                text = stream.read()
            self.assertIn("open_prs", text)
            self.assertIn("opened_prs_7d", text)
            self.assertIn("closed_prs_7d", text)
            self.assertIn("merged_prs_7d", text)
            self.assertIn("opened_prs_1d", text)
            self.assertIn("closed_prs_1d", text)
            self.assertIn("merged_prs_1d", text)
            self.assertIn("avg_open_age_days", text)
            self.assertIn("avg_merged_age_days_365d", text)
            self.assertNotIn("avg_merged_age_days_7d", text)
            self.assertIn('id="latestMergedAge"', text)
            self.assertIn('data: points("mergedAge")', text)
            self.assertIn('latest.mergedAge === null ? "N/A"', text)
            self.assertIn('row.mergedAge === null ? "N/A"', text)
            self.assertIn("average merged age (365d, days)", text)
            self.assertIn("rolling year (365 days)", text)
            self.assertIn("loadChartJs()", text)
            self.assertIn('unit: "day"', text)
            self.assertIn('id="chartOpen"', text)
            self.assertIn('id="chartActivity"', text)
            self.assertIn('id="chartAge"', text)
            self.assertIn('id="chartAgeDistribution"', text)
            self.assertIn("ages_days", text)
            self.assertIn(
                'for (const id of ["chartOpen", "chartActivity", "chartAge"])', text
            )
            self.assertRegex(
                text,
                r'(?s)getElementById\("chartOpen"\).*?'
                r'label: "open PRs".*?'
                r'getElementById\("chartActivity"\).*?'
                r'label: "opened per day".*?'
                r'label: "opened 7-day moving average"',
            )
            open_chart = re.search(
                r'(?s)getElementById\("chartOpen"\)(.*?)'
                r'getElementById\("chartActivity"\)',
                text,
            )
            self.assertIsNotNone(open_chart)
            self.assertNotIn("preceding 7 days", open_chart.group(1))
            self.assertIn("open_pulls.json", text)
            self.assertIn("10 latest open pull requests", text)
            self.assertIn("10 oldest open pull requests", text)

    def test_onnx_activity_uses_migrated_workflow(self):
        root = os.path.dirname(os.path.dirname(HERE))
        onnx_workflow = os.path.join(
            root, ".github", "workflows", "record_onnx_pr_activity.yml"
        )
        self.assertFalse(os.path.exists(onnx_workflow))
        with open(os.path.join(root, "index_data.html"), encoding="utf-8") as stream:
            self.assertIn(
                "https://github.com/xadupre/_public_data/actions/workflows/"
                "record_onnx_pr_activity.yml",
                stream.read(),
            )

    def test_llm_dashboards_use_public_data(self):
        root = os.path.dirname(os.path.dirname(HERE))
        with open(os.path.join(root, "index_data.html"), encoding="utf-8") as stream:
            index = stream.read()
        for project, repo in (
            ("vllm", "vllm-project/vllm"),
            ("llama.cpp", "ggml-org/llama.cpp"),
            ("ollama", "ollama/ollama"),
        ):
            name = f"record_{project.replace('.', '_')}_pr_activity.yml"
            path = os.path.join(root, ".github", "workflows", name)
            self.assertFalse(os.path.exists(path))
            if project in ("vllm", "ollama"):
                self.assertIn(
                    f"https://github.com/xadupre/_public_data/actions/workflows/{name}",
                    index,
                )
            page = os.path.join(root, "dashboard", project, "pr-activity.html")
            with open(page, encoding="utf-8") as stream:
                text = stream.read()
            self.assertIn(
                f"https://raw.githubusercontent.com/xadupre/_public_data/main/{project}/pr_activity.csv",
                text,
            )
            self.assertIn(f"https://github.com/{repo}/pull/", text)


if __name__ == "__main__":
    unittest.main()
