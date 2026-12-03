"""Check and record the releases used to publish the documentation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

from packaging.version import Version


ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "docs" / "release-versions.json"
PROJECTS = ("onnx-light", "onnx-light-cpu", "yet-another-onnx-builder")


def release_version(tag: str) -> Version:
    version = Version(tag)
    if version.is_prerelease or version.is_devrelease:
        raise ValueError(f"Expected a stable release tag, got {tag!r}")
    return version


def latest_release(project: str) -> str:
    result = subprocess.run(
        [
            "gh", "api", f"repos/xadupre/{project}/releases/latest",
            "--jq", ".tag_name",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            f"Cannot retrieve the latest release for {project}: {result.stderr.strip()}"
        )
    tag = result.stdout.strip()
    release_version(tag)
    return tag


def read_versions(path: Path | None = None) -> dict[str, str]:
    if path is None:
        path = VERSIONS
    versions = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(versions, dict) or set(versions) != set(PROJECTS):
        raise ValueError(f"Invalid documentation release versions in {path}")
    for version in versions.values():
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

    if args.command == "record":
        if not args.tag:
            parser.error("record requires --tag")
        versions = read_versions()
        version = release_version(args.tag)
        if version <= release_version(versions[args.project]):
            raise ValueError(f"Release {args.tag} is not newer than the documented version")
        versions[args.project] = str(version)
        VERSIONS.write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")
        return

    if args.tag:
        parser.error("--tag is only valid for record")
    tag = latest_release(args.project)
    version = release_version(tag)
    values = {"tag": tag, "version": str(version)}
    if args.command == "check":
        current = release_version(read_versions()[args.project])
        values["update"] = str(version > current).lower()
        print(f"{args.project}: documented={current}, latest={version}", flush=True)
    output(values)


if __name__ == "__main__":
    main()
