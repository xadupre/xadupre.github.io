"""Add Subresource Integrity attributes to CDN scripts in generated Sphinx HTML."""

import argparse
import base64
import hashlib
import re
import urllib.parse
import urllib.request
from pathlib import Path

SCRIPT_TAG = re.compile(r"<script\b(?P<attrs>[^>]*)>", re.IGNORECASE)
REMOTE_SRC = re.compile(r"""\bsrc\s*=\s*["'](?P<url>https?://[^"']+)["']""", re.IGNORECASE)
INTEGRITY = re.compile(r"\bintegrity\s*=", re.IGNORECASE)
# Floating URLs such as ``mermaid/dist`` or ``mathjax@4`` change content over time,
# an integrity hash would break them, so only fully versioned URLs are pinned.
PINNED_VERSION = re.compile(r"\d+\.\d+\.\d+")


def compute_integrity(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        digest = hashlib.sha384(response.read()).digest()
    return "sha384-" + base64.b64encode(digest).decode("ascii")


def add_integrity(directory: Path) -> int:
    if not directory.is_dir():
        raise NotADirectoryError(f"Documentation directory not found: {directory}")

    hashes: dict[str, str] = {}

    def harden(match: re.Match) -> str:
        attrs = match.group("attrs")
        source = REMOTE_SRC.search(attrs)
        if source is None or INTEGRITY.search(attrs):
            return match.group(0)
        url = source.group("url")
        if not PINNED_VERSION.search(urllib.parse.urlsplit(url).path):
            return match.group(0)
        if url not in hashes:
            hashes[url] = compute_integrity(url)
        attrs = attrs.rstrip()
        if "crossorigin" not in attrs.lower():
            attrs += ' crossorigin="anonymous"'
        return f'<script{attrs} integrity="{hashes[url]}">'

    pages = 0
    modified = 0
    for path in directory.rglob("*.html"):
        pages += 1
        content = path.read_text(encoding="utf-8")
        updated = SCRIPT_TAG.sub(harden, content)
        if updated != content:
            path.write_text(updated, encoding="utf-8")
            modified += 1
    if not pages:
        raise ValueError(f"No HTML pages found in {directory}")
    return modified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Generated Sphinx HTML directory")
    args = parser.parse_args()
    print(f"Added CDN integrity checks to {add_integrity(args.directory)} HTML pages.")


if __name__ == "__main__":
    main()
