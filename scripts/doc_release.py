"""Check documentation sources and record published releases."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from packaging.version import Version


ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "docs" / "release-versions.json"
RELEASE_PROJECTS = ("onnx-light", "onnx-light-cpu", "data-cube")
YOBX = "yet-another-onnx-builder"
PROJECTS = (*RELEASE_PROJECTS, YOBX)


def check_yobx_source() -> None:
    # Without a sha parameter, the commits API lists the default branch.
    result = subprocess.run(
        ["gh", "api", f"repos/xadupre/{YOBX}/commits?per_page=1", "--jq", ".[0].sha"],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(f"Cannot retrieve the default branch for {YOBX}: {result.stderr.strip()}")
    revision = result.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Invalid documentation source revision for {YOBX}: {revision!r}")
    marker = ROOT / "docs" / "yobx-source-revision.txt"
    current = marker.read_text(encoding="utf-8").strip() if marker.exists() else None
    print(f"{YOBX}: documented={current}, default-branch={revision}", flush=True)
    output({"ref": revision, "revision": revision, "update": str(current != revision).lower()})


def release_version(tag: str) -> Version:
    version = Version(tag)
    if version.is_prerelease or version.is_devrelease:
        raise ValueError(f"Expected a stable release tag, got {tag!r}")
    return version


def latest_release(project: str) -> str | None:
    result = subprocess.run(
        [
            "gh", "api", f"repos/xadupre/{project}/releases/latest",
            "--jq", ".tag_name",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        if "(HTTP 404)" not in result.stderr:
            raise RuntimeError(
                f"Cannot retrieve the latest release for {project}: {result.stderr.strip()}"
            )
        releases = subprocess.run(
            [
                "gh", "api", f"repos/xadupre/{project}/releases", "--paginate",
                "--jq", ".[] | select(.draft == false and .prerelease == false) | .tag_name",
            ],
            capture_output=True,
            text=True,
        )
        if releases.returncode:
            raise RuntimeError(
                f"Cannot verify releases for {project}: {releases.stderr.strip()}"
            )
        if releases.stdout.strip():
            raise RuntimeError(
                f"Cannot retrieve the latest release for {project}: "
                "GitHub returned 404 despite published stable releases"
            )
        return None
    tag = result.stdout.strip()
    release_version(tag)
    return tag


def read_versions(path: Path | None = None) -> dict[str, str | None]:
    if path is None:
        path = VERSIONS
    versions = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(versions, dict) or set(versions) != set(RELEASE_PROJECTS):
        raise ValueError(f"Invalid documentation release versions in {path}")
    for version in versions.values():
        if version is None:
            continue
        if not isinstance(version, str):
            raise ValueError(f"Invalid documentation release version: {version!r}")
        release_version(version)
    return versions


def output(values: dict[str, str]) -> None:
    text = "".join(f"{key}={value}\n" for key, value in values.items())
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "latest", "record"))
    parser.add_argument("project", choices=PROJECTS)
    parser.add_argument("--tag")
    args = parser.parse_args()

    if args.project == YOBX:
        if args.command != "check" or args.tag is not None:
            parser.error(f"{YOBX} tracks its default branch; use check without --tag")
        check_yobx_source()
        return

    if args.command == "record":
        if not args.tag:
            parser.error("record requires --tag")
        versions = read_versions()
        version = release_version(args.tag)
        current = versions[args.project]
        if current is not None and version <= release_version(current):
            raise ValueError(f"Release {args.tag} is not newer than the documented version")
        versions[args.project] = str(version)
        VERSIONS.write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")
        return

    if args.tag:
        parser.error("--tag is only valid for record")
    current = read_versions()[args.project] if args.command == "check" else None
    tag = latest_release(args.project)
    if tag is None:
        if args.command == "latest" or current is not None:
            raise RuntimeError(f"No stable release is available for {args.project}")
        print(f"{args.project}: no stable release available; documentation unchanged", flush=True)
        output({"update": "false"})
        return
    version = release_version(tag)
    values = {"tag": tag, "version": str(version)}
    if args.command == "check":
        documented = release_version(current) if current is not None else None
        values["ref"] = f"refs/tags/{tag}"
        values["update"] = str(documented is None or version > documented).lower()
        print(f"{args.project}: documented={documented}, latest={version}", flush=True)
    output(values)


if __name__ == "__main__":
    main()
