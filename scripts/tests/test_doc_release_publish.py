import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
ACTION = ROOT / ".github/actions/publish-release-docs/action.yml"


class TestDocReleasePublish(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.env = {
            **os.environ,
            "HOME": str(self.root),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
        }
        self.remote = self.root / "remote.git"
        self.seed = self.root / "seed"
        self.site = self.root / "site"
        self.other = self.root / "other"
        self.git(self.root, "init", "--bare", "--initial-branch=main", str(self.remote))
        self.git(self.root, "init", "--initial-branch=main", str(self.seed))
        self.configure(self.seed)

        (self.seed / "scripts").mkdir()
        shutil.copy2(ROOT / "scripts/doc_release.py", self.seed / "scripts")
        (self.seed / "docs/onnx-light").mkdir(parents=True)
        (self.seed / "docs/onnx-light/index.html").write_text("old", encoding="utf-8")
        (self.seed / "docs/data-cube").mkdir()
        (self.seed / "docs/data-cube/index.html").write_text("pending", encoding="utf-8")
        (self.seed / "docs/release-versions.json").write_text(
            json.dumps({
                "onnx-light": "0.2.9",
                "onnx-light-cpu": "0.2.9",
                "data-cube": None,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        self.git(self.seed, "add", ".")
        self.git(self.seed, "commit", "-m", "initial")
        self.git(self.seed, "remote", "add", "origin", str(self.remote))
        self.git(self.seed, "push", "origin", "main")
        self.git(self.root, "clone", str(self.remote), str(self.site))
        self.git(self.root, "clone", str(self.remote), str(self.other))
        self.configure(self.other)

        generated = self.site / "_documentation"
        generated.mkdir(parents=True)
        (generated / "index.html").write_text("new", encoding="utf-8")
        tools = self.root / "bin"
        tools.mkdir()
        gh = tools / "gh"
        gh.write_text("#!/bin/sh\n[ \"$1\" = auth ] && [ \"$2\" = setup-git ]\n")
        gh.chmod(0o755)
        self.env.update({
            "PATH": f"{tools}{os.pathsep}{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
            "PROJECT": "onnx-light",
            "RELEASE_TAG": "v0.2.10",
            "SOURCE_REF": "release",
            "DEFAULT_BRANCH": "main",
            "GH_TOKEN": "test-token",
        })

    def git(self, cwd, *args):
        return subprocess.run(
            ["git", *args], cwd=cwd, env=self.env, check=True,
            capture_output=True, text=True,
        ).stdout

    def configure(self, repo):
        self.git(repo, "config", "user.name", "Test")
        self.git(repo, "config", "user.email", "test@example.com")

    def run_publish(self):
        action = yaml.safe_load(ACTION.read_text(encoding="utf-8"))
        step = next(
            step for step in action["runs"]["steps"]
            if step["name"] == "Commit documentation and release marker"
        )
        return subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
            cwd=self.site, env=self.env, capture_output=True, text=True,
        )

    def test_publishes_on_top_of_an_intervening_commit(self):
        (self.other / "unrelated.txt").write_text("preserved", encoding="utf-8")
        self.git(self.other, "add", "unrelated.txt")
        self.git(self.other, "commit", "-m", "other change")
        self.git(self.other, "push", "origin", "main")

        result = self.run_publish()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.git(self.root, "--git-dir", str(self.remote), "show", "main:unrelated.txt"),
            "preserved",
        )
        self.assertEqual(
            self.git(self.root, "--git-dir", str(self.remote), "show", "main:docs/onnx-light/index.html"),
            "new",
        )
        versions = json.loads(
            self.git(self.root, "--git-dir", str(self.remote), "show", "main:docs/release-versions.json")
        )
        self.assertEqual(versions["onnx-light"], "0.2.10")

    def test_conflicting_release_update_fails_without_overwriting_remote(self):
        path = self.other / "docs/release-versions.json"
        versions = json.loads(path.read_text(encoding="utf-8"))
        versions["onnx-light"] = "0.3.0"
        path.write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")
        self.git(self.other, "add", "docs/release-versions.json")
        self.git(self.other, "commit", "-m", "newer release")
        self.git(self.other, "push", "origin", "main")

        result = self.run_publish()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CONFLICT", result.stdout + result.stderr)
        versions = json.loads(
            self.git(self.root, "--git-dir", str(self.remote), "show", "main:docs/release-versions.json")
        )
        self.assertEqual(versions["onnx-light"], "0.3.0")
        self.assertEqual(
            self.git(self.root, "--git-dir", str(self.remote), "show", "main:docs/onnx-light/index.html"),
            "old",
        )

    def test_publishes_first_data_cube_release(self):
        generated = self.site / "_documentation"
        (generated / "index.html").write_text("first release", encoding="utf-8")
        self.env.update({"PROJECT": "data-cube", "RELEASE_TAG": "v0.1.0"})

        result = self.run_publish()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.git(self.root, "--git-dir", str(self.remote), "show", "main:docs/data-cube/index.html"),
            "first release",
        )
        versions = json.loads(
            self.git(self.root, "--git-dir", str(self.remote), "show", "main:docs/release-versions.json")
        )
        self.assertEqual(versions["data-cube"], "0.1.0")

    def test_publishes_yobx_with_its_source_revision_without_changing_release_versions(self):
        project = "yet-another-onnx-builder"
        generated = self.site / "_documentation"
        (generated / "index.html").write_text("updated Yobx docs", encoding="utf-8")
        marker = "docs/yobx-source-revision.txt"
        release_versions = (self.site / "docs/release-versions.json").read_text(encoding="utf-8")
        revision = "b" * 40
        self.env.update({"PROJECT": project, "RELEASE_TAG": "", "SOURCE_REVISION": revision})

        result = self.run_publish()
        self.assertEqual(result.returncode, 0, result.stderr)
        remote = ("--git-dir", str(self.remote), "show")
        self.assertEqual(
            self.git(self.root, *remote, f"main:docs/{project}/index.html"), "updated Yobx docs"
        )
        self.assertEqual(
            self.git(self.root, *remote, f"main:{marker}"), revision + "\n"
        )
        self.assertEqual(
            self.git(self.root, *remote, "main:docs/release-versions.json"), release_versions
        )

    def test_publishes_branch_artifact_without_changing_release_versions(self):
        project = "onnx-light-cuda"
        generated = self.site / "_documentation"
        (generated / ".nojekyll").touch()
        release_versions = (self.site / "docs/release-versions.json").read_text(encoding="utf-8")
        self.env.update({"PROJECT": project, "SOURCE_REF": "main", "RELEASE_TAG": "main"})

        result = self.run_publish()
        self.assertEqual(result.returncode, 0, result.stderr)
        remote = ("--git-dir", str(self.remote), "show")
        self.assertEqual(
            self.git(self.root, *remote, f"main:docs/{project}/index.html"), "new"
        )
        self.git(self.root, *remote, f"main:docs/{project}/.nojekyll")
        self.assertEqual(
            self.git(self.root, *remote, "main:docs/release-versions.json"), release_versions
        )

    def test_missing_artifact_index_fails_without_publishing(self):
        (self.site / "_documentation/index.html").unlink()
        result = self.run_publish()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(
            self.git(self.root, "--git-dir", str(self.remote), "show", "main:docs/onnx-light/index.html"),
            "old",
        )


if __name__ == "__main__":
    unittest.main()
