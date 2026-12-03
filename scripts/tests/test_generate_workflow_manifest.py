import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import generate_workflow_manifest as generator


class TestGenerateWorkflowManifest(unittest.TestCase):
    def test_manifest_matches_workflow_files(self):
        manifest = generator.build_manifest()
        paths = {item["path"] for item in manifest}
        expected = {
            f".github/workflows/{path.name}"
            for path in (Path(ROOT) / ".github" / "workflows").glob("*.yml")
        }
        self.assertEqual(paths, expected)
        self.assertEqual(len(paths), len(manifest))
        self.assertTrue(all(item["name"] for item in manifest))

    def test_manifest_includes_names_and_schedules(self):
        with tempfile.TemporaryDirectory() as temporary:
            workflows = Path(temporary)
            (workflows / "daily.yml").write_text(
                'name: Daily\non:\n  schedule:\n    - cron: "0 2 * * *"\n',
                encoding="utf-8",
            )
            (workflows / "manual.yml").write_text(
                "on: workflow_dispatch\n", encoding="utf-8"
            )
            self.assertEqual(
                generator.build_manifest(workflows),
                [
                    {
                        "name": "Daily",
                        "path": ".github/workflows/daily.yml",
                        "crons": ["0 2 * * *"],
                    },
                    {
                        "name": "manual",
                        "path": ".github/workflows/manual.yml",
                        "crons": [],
                    },
                ],
            )

    def test_cli_writes_current_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = os.path.join(temporary, "manifest.json")
            subprocess.run(
                [sys.executable, generator.__file__, "--output", output],
                check=True,
                cwd=ROOT,
            )
            with open(output, encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), generator.build_manifest())

    def test_committed_manifest_is_current(self):
        path = os.path.join(ROOT, "assets", "workflow-manifest.json")
        with open(path, encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), generator.build_manifest())


if __name__ == "__main__":
    unittest.main()
