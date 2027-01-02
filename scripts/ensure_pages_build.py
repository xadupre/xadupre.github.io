"""Ensure the default branch has been published by branch-based GitHub Pages."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from urllib.parse import quote


def github_api(endpoint: str, method: str = "GET") -> dict:
    result = subprocess.run(
        ["gh", "api", "--method", method, endpoint],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            f"GitHub API {method} {endpoint} failed: {result.stderr.strip()}"
        )
    data = json.loads(result.stdout)
    if not isinstance(data, dict):
        raise ValueError(f"Unexpected GitHub API response from {endpoint}")
    return data


def commit_sha(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError(f"Invalid commit SHA: {value!r}")
    return value


def includes_commit(repository: str, target: str, build: dict) -> bool:
    value = build.get("commit")
    if value is None:
        return False
    published = commit_sha(value)
    if published == target:
        return True
    comparison = github_api(f"repos/{repository}/compare/{target}...{published}")
    status = comparison.get("status")
    if status not in {"identical", "ahead", "behind", "diverged"}:
        raise ValueError(f"Unexpected commit comparison status: {status!r}")
    return status in {"identical", "ahead"}


def ensure_pages_build(
    repository: str, branch: str, *, attempts: int = 150, interval: float = 10
) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError(f"Invalid repository: {repository!r}")
    if not branch:
        raise ValueError("The default branch must not be empty")
    if attempts < 1 or interval < 0:
        raise ValueError("Invalid Pages polling configuration")

    base = f"repos/{repository}"
    site = github_api(f"{base}/pages")
    source = site.get("source")
    if (
        site.get("build_type") != "legacy"
        or not isinstance(source, dict)
        or source.get("branch") != branch
        or source.get("path") != "/"
    ):
        raise RuntimeError(
            f"GitHub Pages must publish from the root of branch {branch!r}"
        )
    target = commit_sha(github_api(f"{base}/commits/{quote(branch, safe='')}").get("sha"))
    latest = github_api(f"{base}/pages/builds/latest")
    previous_url = latest.get("url")
    if not isinstance(previous_url, str) or not previous_url:
        raise ValueError("GitHub Pages returned a build without a URL")

    status = latest.get("status")
    matches = includes_commit(repository, target, latest)
    if status == "built" and matches:
        print(f"GitHub Pages already includes {target}.")
        return

    requested = status not in {"queued", "building"} or not matches
    if requested:
        print(f"Requesting a GitHub Pages build including {target}.", flush=True)
        github_api(f"{base}/pages/builds", method="POST")
    else:
        print(f"Waiting for the existing GitHub Pages build for {target}.", flush=True)

    for attempt in range(attempts):
        build = github_api(f"{base}/pages/builds/latest")
        url = build.get("url")
        if not isinstance(url, str) or not url:
            raise ValueError("GitHub Pages returned a build without a URL")
        if not requested or url != previous_url:
            status = build.get("status")
            if status not in {"queued", "building", "built", "errored"}:
                raise ValueError(f"Unexpected GitHub Pages build status: {status!r}")
            if includes_commit(repository, target, build):
                if status == "built":
                    print(f"GitHub Pages published a build including {target}.")
                    return
                if status == "errored":
                    error = build.get("error")
                    message = error.get("message") if isinstance(error, dict) else error
                    raise RuntimeError(
                        f"GitHub Pages build failed: {message or 'no error details provided'}"
                    )
        if attempt + 1 < attempts:
            time.sleep(interval)
    raise TimeoutError(f"GitHub Pages did not publish {target} in time")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, help="GitHub owner/repository")
    parser.add_argument("--branch", required=True, help="Default branch published by Pages")
    args = parser.parse_args()
    ensure_pages_build(args.repository, args.branch)


if __name__ == "__main__":
    main()
