import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import doc_release


GH_DOUBLE = """\
#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
if len(args) < 2 or args[0] != "api":
    sys.exit("Unexpected gh command: " + repr(args))
responses = json.loads(os.environ["TEST_GH_RESPONSES"])
response = responses.get(args[1])
if response is None:
    sys.exit("Unexpected gh endpoint: " + args[1])
sys.stderr.write(response.get("stderr", ""))
if response.get("returncode", 0):
    sys.exit(response["returncode"])
if "releases" in response:
    expected = [
        "--paginate", "--jq",
        ".[] | select(.draft == false and .prerelease == false) | .tag_name",
    ]
    if args[2:] != expected:
        sys.exit("Unexpected gh release query: " + repr(args))
    for release in response["releases"]:
        if not release["draft"] and not release["prerelease"]:
            print(release["tag_name"])
else:
    sys.stdout.write(response.get("stdout", ""))
"""


class TestDocRelease(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "scripts").mkdir()
        shutil.copy2(ROOT / "scripts/doc_release.py", self.root / "scripts")
        (self.root / "docs").mkdir()
        self.versions = self.root / "docs/release-versions.json"
        self.versions.write_text(
            json.dumps({project: "0.2.9" for project in doc_release.RELEASE_PROJECTS}),
            encoding="utf-8",
        )
        tools = self.root / "bin"
        tools.mkdir()
        gh = tools / "gh"
        gh.write_text(GH_DOUBLE, encoding="utf-8")
        gh.chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{tools}{os.pathsep}{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        }
        self.env.pop("GITHUB_OUTPUT", None)

    def run_command(self, command, *args, responses=None, github_output=None):
        env = {**self.env, "TEST_GH_RESPONSES": json.dumps(responses or {})}
        if github_output is not None:
            env["GITHUB_OUTPUT"] = str(github_output)
        return subprocess.run(
            [sys.executable, str(self.root / "scripts/doc_release.py"), command, *args],
            cwd=self.root, env=env, capture_output=True, text=True,
        )

    def set_version(self, project, version):
        versions = json.loads(self.versions.read_text(encoding="utf-8"))
        versions[project] = version
        self.versions.write_text(json.dumps(versions), encoding="utf-8")

    @staticmethod
    def latest_response(project, tag):
        return {f"repos/xadupre/{project}/releases/latest": {"stdout": tag + "\n"}}

    @staticmethod
    def no_latest_responses(project, releases):
        return {
            f"repos/xadupre/{project}/releases/latest": {
                "returncode": 1, "stderr": "gh: Not Found (HTTP 404)\n",
            },
            f"repos/xadupre/{project}/releases": {"releases": releases},
        }

    def test_check_compares_normalized_versions_and_avoids_downgrades(self):
        for tag, update in (
            ("v0.2.8", "false"),
            ("0.2.9", "false"),
            ("v0.2.10", "true"),
            ("1.0", "true"),
        ):
            with self.subTest(tag=tag):
                result = self.run_command(
                    "check", "onnx-light", responses=self.latest_response("onnx-light", tag)
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"tag={tag}\n", result.stdout)
                self.assertIn(f"update={update}\n", result.stdout)

    def test_record_updates_only_the_selected_project(self):
        result = self.run_command("record", "onnx-light-cpu", "--tag", "v0.2.10")
        self.assertEqual(result.returncode, 0, result.stderr)
        versions = json.loads(self.versions.read_text(encoding="utf-8"))
        self.assertEqual(versions["onnx-light-cpu"], "0.2.10")
        self.assertEqual(versions["onnx-light"], "0.2.9")
        result = self.run_command("record", "onnx-light-cpu", "--tag", "v0.2.9")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is not newer", result.stderr)
        self.assertEqual(json.loads(self.versions.read_text(encoding="utf-8")), versions)

    def test_invalid_releases_and_missing_markers_fail(self):
        for tag in ("", "nightly", "0.3.0rc1", "0.3.0.dev1", "0.3.0\nbad"):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                doc_release.release_version(tag)
        self.versions.write_text('{"onnx-light": "0.2.9"}', encoding="utf-8")
        result = self.run_command("check", "onnx-light")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid documentation release versions", result.stderr)
        self.versions.write_text(
            json.dumps({project: "0.2.9" for project in doc_release.RELEASE_PROJECTS}),
            encoding="utf-8",
        )
        self.set_version("data-cube", False)
        result = self.run_command("check", "data-cube")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid documentation release version", result.stderr)

    def test_github_errors_are_reported(self):
        latest = "repos/xadupre/data-cube/releases/latest"
        listing = "repos/xadupre/data-cube/releases"
        no_latest = {"returncode": 1, "stderr": "gh: Not Found (HTTP 404)\n"}
        cases = (
            ({latest: {"returncode": 1, "stderr": "API unavailable (HTTP 500)"}}, "API unavailable"),
            ({latest: no_latest, listing: {"returncode": 1, "stderr": "Forbidden (HTTP 403)"}}, "Forbidden"),
            ({latest: no_latest, listing: {"returncode": 1, "stderr": "Not Found (HTTP 404)"}}, "Cannot verify releases"),
            (
                self.no_latest_responses("data-cube", [
                    {"draft": False, "prerelease": False, "tag_name": "v0.1.0"},
                ]),
                "404 despite published stable releases",
            ),
        )
        for responses, message in cases:
            with self.subTest(message=message):
                result = self.run_command("check", "data-cube", responses=responses)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_github_output_contains_selected_tag_and_decision(self):
        target = self.root / "output"
        result = self.run_command(
            "check", "onnx-light", github_output=target,
            responses=self.latest_response("onnx-light", "v0.3.0"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            target.read_text(encoding="utf-8"),
            "tag=v0.3.0\nversion=0.3.0\nref=refs/tags/v0.3.0\nupdate=true\n",
        )

    def test_yobx_checks_the_default_branch_even_without_a_new_release(self):
        project = "yet-another-onnx-builder"
        revision = "a" * 40
        marker = self.root / "docs/yobx-source-revision.txt"
        endpoint = f"repos/xadupre/{project}/commits?per_page=1"
        responses = {endpoint: {"stdout": revision + "\n"}}
        for published, update in ((None, "true"), ("b" * 40, "true"), (revision, "false")):
            with self.subTest(published=published):
                if published is not None:
                    marker.write_text(published + "\n", encoding="utf-8")
                result = self.run_command("check", project, responses=responses)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"ref={revision}\nrevision={revision}\nupdate={update}\n", result.stdout)
        result = self.run_command("check", project, responses={endpoint: {"stdout": "main\n"}})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid documentation source revision", result.stderr)

    def test_no_stable_release_skips_publication(self):
        self.set_version("data-cube", None)
        cases = (
            [],
            [
                {"draft": True, "prerelease": False, "tag_name": "v0.2.0"},
                {"draft": False, "prerelease": True, "tag_name": "v0.1.0rc1"},
            ],
        )
        for releases in cases:
            with self.subTest(releases=releases):
                target = self.root / "output"
                target.unlink(missing_ok=True)
                result = self.run_command(
                    "check", "data-cube", github_output=target,
                    responses=self.no_latest_responses("data-cube", releases),
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("no stable release available", result.stdout)
                self.assertEqual(target.read_text(encoding="utf-8"), "update=false\n")
                self.assertIsNone(json.loads(self.versions.read_text())["data-cube"])

    def test_latest_requires_an_available_stable_release(self):
        result = self.run_command(
            "latest", "data-cube", responses=self.no_latest_responses("data-cube", [])
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No stable release is available", result.stderr)

    def test_published_project_requires_an_available_stable_release(self):
        result = self.run_command(
            "check", "data-cube", responses=self.no_latest_responses("data-cube", [])
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No stable release is available", result.stderr)

    def test_first_release_is_published_once(self):
        self.set_version("data-cube", None)
        responses = self.latest_response("data-cube", "v0.1.0")
        result = self.run_command("check", "data-cube", responses=responses)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("tag=v0.1.0\nversion=0.1.0\nref=refs/tags/v0.1.0\nupdate=true\n", result.stdout)

        result = self.run_command("record", "data-cube", "--tag", "v0.1.0")
        self.assertEqual(result.returncode, 0, result.stderr)
        versions = json.loads(self.versions.read_text(encoding="utf-8"))
        self.assertEqual(versions["data-cube"], "0.1.0")
        self.assertEqual(versions["onnx-light"], "0.2.9")

        result = self.run_command("check", "data-cube", responses=responses)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("update=false\n", result.stdout)
        result = self.run_command("record", "data-cube", "--tag", "v0.0.9")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is not newer", result.stderr)


class TestReleaseDocumentationWorkflow(unittest.TestCase):
    def test_each_project_has_a_separate_queued_workflow(self):
        workflows = {
            "doc_onnx_light.yml": "onnx-light",
            "doc_onnx_light_cpu.yml": "onnx-light-cpu",
            "doc_yet_another_onnx_builder.yml": "yet-another-onnx-builder",
            "doc_data_cube.yml": "data-cube",
            "doc_onnx_light_cuda.yml": "onnx-light-cuda",
            "doc_onnx_light_kernel_images.yml": "onnx-light-kernel-images",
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
                self.assertEqual(workflow["permissions"], {})
                job = workflow["jobs"]["documentation"]
                self.assertEqual(job["permissions"], {"contents": "read"})
                self.assertEqual(job["name"], f"DOC: {project}")
                site, action = job["steps"]
                self.assertEqual(
                    site["with"]["ref"],
                    "${{ github.event.repository.default_branch }}",
                )
                self.assertFalse(site["with"]["persist-credentials"])
                self.assertEqual(action["uses"], "./.github/actions/build-release-docs")
                self.assertEqual(action["with"]["project"], project)
                if project in {"data-cube", "onnx-light-cuda"}:
                    self.assertNotIn("python-version", action["with"])
                else:
                    self.assertEqual(action["with"]["python-version"], "3.14")
                self.assertEqual(
                    job["outputs"],
                    {
                        key: "${{ steps.build.outputs." + key + " }}"
                        for key in ("update", "tag", "revision")
                    },
                )
                publish = workflow["jobs"]["publish"]
                self.assertEqual(publish["needs"], "documentation")
                self.assertEqual(
                    publish["permissions"], {"contents": "write", "pages": "write"}
                )
                self.assertNotIn("if", publish)
                publish_site, publish_action = publish["steps"]
                self.assertFalse(publish_site["with"]["persist-credentials"])
                self.assertEqual(publish_action["uses"], "./.github/actions/publish-release-docs")
                self.assertEqual(publish_action["with"]["project"], project)
                for key in ("update", "tag", "revision"):
                    self.assertEqual(
                        publish_action["with"][key], "${{ needs.documentation.outputs." + key + " }}"
                    )
                if project in {"onnx-light-cuda", "onnx-light-kernel-images"}:
                    self.assertEqual(action["with"]["source-ref"], "main")
                    self.assertEqual(publish_action["with"]["source-ref"], "main")

    def test_build_is_gated_but_pages_can_recover_without_a_new_release(self):
        action = yaml.safe_load(
            (ROOT / ".github/actions/build-release-docs/action.yml").read_text(
                encoding="utf-8"
            )
        )
        steps = action["runs"]["steps"]
        check = next(i for i, step in enumerate(steps) if step.get("id") == "release")
        for step in steps[check + 1:]:
            with self.subTest(step=step["name"]):
                self.assertIn("steps.release.outputs.update == 'true'", step["if"])
        checkout = next(step for step in steps if step["name"] == "Checkout documentation source")
        self.assertEqual(
            checkout["with"]["ref"],
            "${{ steps.release.outputs.ref }}",
        )
        upload = steps[-1]
        self.assertEqual(upload["with"]["if-no-files-found"], "error")
        self.assertTrue(upload["with"]["include-hidden-files"])
        self.assertFalse(any("git push" in step.get("run", "") for step in steps))
        publish_action = yaml.safe_load(
            (ROOT / ".github/actions/publish-release-docs/action.yml").read_text(encoding="utf-8")
        )
        publish_steps = publish_action["runs"]["steps"]
        download = next(step for step in publish_steps if step["name"] == "Download generated documentation")
        self.assertEqual(download["with"]["name"], upload["with"]["name"])
        self.assertEqual(download["if"], "inputs.update == 'true'")
        publish_step = publish_steps[-2]
        self.assertEqual(publish_step["if"], "inputs.update == 'true'")
        publish = publish_step["run"]
        self.assertLess(publish.index("rsync "), publish.index("doc_release.py record"))
        self.assertLess(publish.index("doc_release.py record"), publish.index("git push"))
        self.assertIn("git pull --rebase", publish)
        self.assertIn("git diff --cached --quiet", publish)
        self.assertEqual(publish_steps[-1]["name"], "Ensure GitHub Pages is current")
        self.assertNotIn("if", publish_steps[-1])
        self.assertIn("scripts/ensure_pages_build.py", publish_steps[-1]["run"])

    def test_documentation_actions_default_to_python_315(self):
        build = yaml.safe_load(
            (ROOT / ".github/actions/build-release-docs/action.yml").read_text(encoding="utf-8")
        )
        self.assertEqual(build["inputs"]["python-version"]["default"], "3.15")
        self.assertEqual(
            build["runs"]["steps"][0]["with"]["python-version"],
            "${{ inputs.python-version }}",
        )
        publish = yaml.safe_load(
            (ROOT / ".github/actions/publish-release-docs/action.yml").read_text(encoding="utf-8")
        )
        self.assertEqual(publish["runs"]["steps"][0]["with"]["python-version"], "3.15")
        self.assertFalse(any("_sources/" in str(step) for step in publish["runs"]["steps"]))

    def test_yobx_resolves_and_installs_the_same_documentation_extras(self):
        action = yaml.safe_load(
            (ROOT / ".github/actions/build-release-docs/action.yml").read_text(encoding="utf-8")
        )
        steps = {step["name"]: step for step in action["runs"]["steps"]}
        extras_pattern = r"yet-another-onnx-builder\[([^]]+)\]"
        resolve = re.findall(extras_pattern, steps["Resolve builder release dependencies"]["run"])
        install = re.findall(extras_pattern, steps["Install builder documentation dependencies"]["run"])
        self.assertEqual(len(resolve), 1)
        self.assertEqual(resolve, install)
        self.assertIn("perpetual", install[0].split(","))

    def test_data_cube_builds_from_source_with_all_processors(self):
        action = yaml.safe_load(
            (ROOT / ".github/actions/build-release-docs/action.yml").read_text(
                encoding="utf-8"
            )
        )
        steps = {step["name"]: step for step in action["runs"]["steps"]}
        install = steps["Install data-cube documentation dependencies"]
        build = steps["Build data-cube extension"]
        documentation = steps["Build data-cube documentation"]
        for step in (install, build, documentation):
            self.assertIn("inputs.project == 'data-cube'", step["if"])
        self.assertNotIn("pip install -e", install["run"])
        self.assertEqual(build["working-directory"], "_sources/data-cube")
        self.assertIn('CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)"', build["run"])
        self.assertIn('build_ext --inplace --parallel "$(nproc)"', build["run"])
        self.assertEqual(documentation["working-directory"], "_sources/data-cube")
        self.assertEqual(
            documentation["env"]["PYTHONPATH"], "${{ github.workspace }}/_sources/data-cube"
        )
        self.assertEqual(documentation["env"]["MPLBACKEND"], "Agg")
        self.assertIn("python -m sphinx -b html docs dist/html -W --keep-going", documentation["run"])
        self.assertIn("inputs.project != 'data-cube'", steps["Build documentation"]["if"])

    def test_kernel_images_resolves_release_wheels_before_installing_docs(self):
        action = yaml.safe_load(
            (ROOT / ".github/actions/build-release-docs/action.yml").read_text(
                encoding="utf-8"
            )
        )
        steps = {step["name"]: step for step in action["runs"]["steps"]}
        resolve = steps["Resolve kernel-images release dependencies"]
        install = steps["Install project documentation dependencies"]
        self.assertIn("onnx-light-kernel-images[docs]", resolve["run"])
        self.assertIn("RUNNER_TEMP/onnx-light-wheels", resolve["run"])
        self.assertIn("resolve_onnx_light_dependencies.py", resolve["run"])
        self.assertLess(
            list(steps).index("Resolve kernel-images release dependencies"),
            list(steps).index("Install project documentation dependencies"),
        )
        self.assertIn("inputs.project != 'onnx-light-cuda'", install["if"])

    def test_cuda_docs_set_up_toolchain_before_building_package(self):
        action = yaml.safe_load(
            (ROOT / ".github/actions/build-release-docs/action.yml").read_text(
                encoding="utf-8"
            )
        )
        steps = action["runs"]["steps"]
        names = [step["name"] for step in steps]
        self.assertLess(names.index("Install CUDA toolkit"), names.index("Build CUDA package"))
        self.assertLess(
            names.index("Build onnx-light for CUDA documentation"),
            names.index("Build CUDA package"),
        )
        self.assertIn(
            "CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)",
            next(step for step in steps if step["name"] == "Set CUDA build parallelism")["run"],
        )
        self.assertEqual(
            next(step for step in steps if step["name"] == "Install CUDA toolkit")["uses"],
            "./_sources/onnx-light-cuda/.github/actions/setup-cuda",
        )


if __name__ == "__main__":
    unittest.main()
