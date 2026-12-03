import contextlib
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import ensure_pages_build as pages

REPOSITORY = "owner/site"
TARGET = "a" * 40
OLDER = "b" * 40
NEWER = "c" * 40


def build(number, status, commit, error=None):
    return {
        "url": f"https://api.github.com/repos/{REPOSITORY}/pages/builds/{number}",
        "status": status,
        "commit": commit,
        "error": {"message": error},
    }


class FakeGitHub:
    def __init__(self, builds, *, comparison="behind", site=None):
        self.builds = list(builds)
        self.comparison = comparison
        self.site = site or {
            "build_type": "legacy",
            "source": {"branch": "main", "path": "/"},
        }
        self.calls = []

    def __call__(self, endpoint, method="GET"):
        self.calls.append((method, endpoint))
        if endpoint.endswith("/pages"):
            return self.site
        if endpoint.endswith("/commits/main"):
            return {"sha": TARGET}
        if endpoint.endswith("/pages/builds/latest"):
            return self.builds.pop(0) if len(self.builds) > 1 else self.builds[0]
        if endpoint.endswith("/pages/builds") and method == "POST":
            return {"status": "queued"}
        if "/compare/" in endpoint:
            return {"status": self.comparison}
        self.fail(f"Unexpected API call: {method} {endpoint}")

    def fail(self, message):
        raise AssertionError(message)

    def requests(self):
        return [
            call for call in self.calls
            if call == ("POST", f"repos/{REPOSITORY}/pages/builds")
        ]


class TestEnsurePagesBuild(unittest.TestCase):
    def run_with(self, github, attempts=5):
        with patch.object(pages, "github_api", side_effect=github):
            with contextlib.redirect_stdout(io.StringIO()):
                pages.ensure_pages_build(REPOSITORY, "main", attempts=attempts, interval=0)

    def test_current_or_newer_build_needs_no_request(self):
        for commit, comparison in ((TARGET, "behind"), (NEWER, "ahead")):
            with self.subTest(commit=commit):
                github = FakeGitHub([build(1, "built", commit)], comparison=comparison)
                self.run_with(github)
                self.assertEqual(github.requests(), [])

    def test_outdated_site_is_requested_and_waits_until_published(self):
        github = FakeGitHub([
            build(1, "built", OLDER),
            build(1, "built", OLDER),
            build(2, "building", TARGET),
            build(2, "built", TARGET),
        ])
        self.run_with(github)
        self.assertEqual(len(github.requests()), 1)

    def test_existing_build_is_awaited_without_duplicate_request(self):
        github = FakeGitHub([
            build(1, "building", TARGET),
            build(1, "built", TARGET),
        ])
        self.run_with(github)
        self.assertEqual(github.requests(), [])

    def test_failed_previous_build_is_retried_without_rebuilding_docs(self):
        github = FakeGitHub([
            build(1, "errored", TARGET, "old failure"),
            build(1, "errored", TARGET, "old failure"),
            build(2, "queued", TARGET),
            build(2, "built", TARGET),
        ])
        self.run_with(github)
        self.assertEqual(len(github.requests()), 1)

    def test_new_build_failure_and_timeout_are_reported(self):
        github = FakeGitHub([
            build(1, "built", OLDER),
            build(2, "errored", TARGET, "invalid site"),
        ])
        with self.assertRaisesRegex(RuntimeError, "invalid site"):
            self.run_with(github)

        github = FakeGitHub([build(1, "building", TARGET)])
        with self.assertRaises(TimeoutError):
            self.run_with(github, attempts=2)

    def test_wrong_pages_source_is_rejected(self):
        for site in (
            {"build_type": "workflow", "source": {"branch": "main", "path": "/"}},
            {"build_type": "legacy", "source": {"branch": "other", "path": "/"}},
            {"build_type": "legacy", "source": {"branch": "main", "path": "/docs"}},
            {"build_type": "legacy", "source": None},
        ):
            with self.subTest(site=site):
                github = FakeGitHub([build(1, "built", TARGET)], site=site)
                with self.assertRaisesRegex(RuntimeError, "root of branch"):
                    self.run_with(github)
                self.assertEqual(github.requests(), [])

    def test_extra_pages_source_metadata_is_allowed(self):
        github = FakeGitHub(
            [build(1, "built", TARGET)],
            site={
                "build_type": "legacy",
                "source": {"branch": "main", "path": "/", "additional_field": True},
            },
        )
        self.run_with(github)
        self.assertEqual(github.requests(), [])

    def test_api_errors_are_reported(self):
        failed = subprocess.CompletedProcess([], 1, "", "forbidden")
        with patch.object(pages.subprocess, "run", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "forbidden"):
                pages.github_api("repos/owner/site/pages/builds", method="POST")


if __name__ == "__main__":
    unittest.main()
