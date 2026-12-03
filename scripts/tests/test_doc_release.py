import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import doc_release


class TestDocRelease(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.versions = Path(self.temporary.name) / "versions.json"
        self.versions.write_text(
            json.dumps({project: "0.2.9" for project in doc_release.PROJECTS}),
            encoding="utf-8",
        )

    def run_command(self, command, *args):
        output = io.StringIO()
        with (
            patch.object(doc_release, "VERSIONS", self.versions),
            patch.dict(os.environ, {}, clear=True),
            patch.object(sys, "argv", ["doc_release.py", command, *args]),
            contextlib.redirect_stdout(output),
        ):
            doc_release.main()
        return output.getvalue()

    def test_check_compares_normalized_versions_and_avoids_downgrades(self):
        for tag, update in (
            ("v0.2.8", "false"),
            ("0.2.9", "false"),
            ("v0.2.10", "true"),
            ("1.0", "true"),
        ):
            with self.subTest(tag=tag), patch.object(
                doc_release, "latest_release", return_value=tag
            ):
                result = self.run_command("check", "onnx-light")
                self.assertIn(f"tag={tag}\n", result)
                self.assertIn(f"update={update}\n", result)

    def test_record_updates_only_the_selected_project(self):
        self.run_command("record", "onnx-light-cpu", "--tag", "v0.2.10")
        versions = json.loads(self.versions.read_text(encoding="utf-8"))
        self.assertEqual(versions["onnx-light-cpu"], "0.2.10")
        self.assertEqual(versions["onnx-light"], "0.2.9")
        with self.assertRaises(ValueError):
            self.run_command("record", "onnx-light-cpu", "--tag", "v0.2.9")
        self.assertEqual(json.loads(self.versions.read_text(encoding="utf-8")), versions)

    def test_invalid_releases_and_missing_markers_fail(self):
        for tag in ("", "nightly", "0.3.0rc1", "0.3.0.dev1", "0.3.0\nbad"):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                doc_release.release_version(tag)
        self.versions.write_text('{"onnx-light": "0.2.9"}', encoding="utf-8")
        with patch.object(doc_release, "latest_release", return_value="0.3.0"):
            with self.assertRaises(ValueError):
                self.run_command("check", "onnx-light")

    def test_github_errors_are_reported(self):
        failed = subprocess.CompletedProcess([], 1, "", "API unavailable")
        with patch.object(doc_release.subprocess, "run", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "API unavailable"):
                doc_release.latest_release("onnx-light")

    def test_github_output_contains_selected_tag_and_decision(self):
        target = Path(self.temporary.name) / "output"
        with (
            patch.object(doc_release, "VERSIONS", self.versions),
            patch.object(doc_release, "latest_release", return_value="v0.3.0"),
            patch.dict(os.environ, {"GITHUB_OUTPUT": str(target)}, clear=True),
            patch.object(sys, "argv", ["doc_release.py", "check", "onnx-light"]),
        ):
            doc_release.main()
        self.assertEqual(
            target.read_text(encoding="utf-8"),
            "tag=v0.3.0\nversion=0.3.0\nupdate=true\n",
        )


class TestReleaseDocumentationWorkflow(unittest.TestCase):
    def test_build_and_publish_are_gated_by_new_release(self):
        workflow = yaml.safe_load(
            (ROOT / ".github/workflows/build_release_docs.yml").read_text(
                encoding="utf-8"
            )
        )
        triggers = workflow.get("on", workflow.get(True))
        self.assertEqual(set(triggers), {"schedule", "workflow_dispatch"})
        self.assertEqual(triggers["schedule"], [{"cron": "0 6 * * 1"}])
        job = workflow["jobs"]["documentation"]
        self.assertEqual(job["strategy"]["matrix"]["project"], list(doc_release.PROJECTS))
        self.assertEqual(job["strategy"]["max-parallel"], 1)
        steps = job["steps"]
        site = next(step for step in steps if step["name"] == "Checkout site")
        self.assertEqual(site["with"]["ref"], "${{ github.event.repository.default_branch }}")
        check = next(i for i, step in enumerate(steps) if step.get("id") == "release")
        for step in steps[check + 1:]:
            with self.subTest(step=step["name"]):
                self.assertIn("steps.release.outputs.update == 'true'", step["if"])
        checkout = next(step for step in steps if step["name"] == "Checkout released project")
        self.assertEqual(checkout["with"]["ref"], "refs/tags/${{ steps.release.outputs.tag }}")
        publish = steps[-1]["run"]
        self.assertLess(publish.index("rsync "), publish.index("doc_release.py record"))
        self.assertLess(publish.index("doc_release.py record"), publish.index("git push"))


if __name__ == "__main__":
    unittest.main()
