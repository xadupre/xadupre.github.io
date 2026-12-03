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
    def test_each_project_has_a_separate_queued_workflow(self):
        workflows = {
            "doc_onnx_light.yml": "onnx-light",
            "doc_onnx_light_cpu.yml": "onnx-light-cpu",
            "doc_yet_another_onnx_builder.yml": "yet-another-onnx-builder",
        }
        for filename, project in workflows.items():
            with self.subTest(project=project):
                workflow = yaml.safe_load(
                    (ROOT / ".github/workflows" / filename).read_text(encoding="utf-8")
                )
                self.assertEqual(workflow["name"], f"DOC: {project}")
                triggers = workflow.get("on", workflow.get(True))
                self.assertEqual(set(triggers), {"schedule", "workflow_dispatch"})
                self.assertEqual(triggers["schedule"], [{"cron": "0 6 * * 1"}])
                self.assertEqual(
                    workflow["concurrency"],
                    {"group": "documentation-releases", "queue": "max"},
                )
                self.assertEqual(
                    workflow["permissions"], {"contents": "write", "pages": "write"}
                )
                job = workflow["jobs"]["documentation"]
                self.assertEqual(job["name"], f"DOC: {project}")
                site, action = job["steps"]
                self.assertEqual(
                    site["with"]["ref"],
                    "${{ github.event.repository.default_branch }}",
                )
                self.assertFalse(site["with"]["persist-credentials"])
                self.assertEqual(action["uses"], "./.github/actions/build-release-docs")
                self.assertEqual(action["with"]["project"], project)

    def test_build_is_gated_but_pages_can_recover_without_a_new_release(self):
        action = yaml.safe_load(
            (ROOT / ".github/actions/build-release-docs/action.yml").read_text(
                encoding="utf-8"
            )
        )
        steps = action["runs"]["steps"]
        check = next(i for i, step in enumerate(steps) if step.get("id") == "release")
        for step in steps[check + 1:-1]:
            with self.subTest(step=step["name"]):
                self.assertIn("steps.release.outputs.update == 'true'", step["if"])
        checkout = next(step for step in steps if step["name"] == "Checkout released project")
        self.assertEqual(checkout["with"]["ref"], "refs/tags/${{ steps.release.outputs.tag }}")
        publish = steps[-2]["run"]
        self.assertLess(publish.index("rsync "), publish.index("doc_release.py record"))
        self.assertLess(publish.index("doc_release.py record"), publish.index("git push"))
        self.assertIn("git pull --rebase", publish)
        self.assertEqual(steps[-1]["name"], "Ensure GitHub Pages is current")
        self.assertNotIn("if", steps[-1])
        self.assertIn("scripts/ensure_pages_build.py", steps[-1]["run"])


if __name__ == "__main__":
    unittest.main()
