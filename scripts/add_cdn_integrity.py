"""Add Subresource Integrity attributes to CDN scripts in generated Sphinx HTML."""

import argparse
from pathlib import Path

INTEGRITY = {
    "https://code.jquery.com/jquery-3.7.0.js": (
        "sha384-ogycHROOTGA//2Q8YUfjz1Sr7xMOJTUmY2ucsPVuXAg4CtpgQJQzGZsX768KqetU"
    ),
    "https://cdn.datatables.net/1.13.6/js/jquery.dataTables.min.js": (
        "sha384-k5vbMeKHbxEZ0AEBTSdR7UjAgWCcUfrS8c0c5b2AfIh7olfhNkyCZYwOfzOQhauK"
    ),
    "https://cdn.datatables.net/1.13.6/js/dataTables.bootstrap5.min.js": (
        "sha384-PgPBH0hy6DTJwu7pTf6bkRqPlf/+pjUBExpr/eIfzszlGYFlF9Wi9VTAJODPhgCO"
    ),
    "https://cdn.datatables.net/v/dt/dt-2.3.5/datatables.min.js": (
        "sha384-qH0inyYSCOpaLgM/WSarLVnq0ULwworkGFzUI+E6bpx0DUCIsJePT0TRDnLnkcU1"
    ),
}
REPLACEMENTS = tuple(
    (
        f'<script src="{url}"></script>',
        f'<script src="{url}" integrity="{digest}" crossorigin="anonymous"></script>',
    )
    for url, digest in INTEGRITY.items()
)


def add_integrity(directory: Path) -> int:
    if not directory.is_dir():
        raise NotADirectoryError(f"Documentation directory not found: {directory}")

    pages = 0
    modified = 0
    for path in directory.rglob("*.html"):
        pages += 1
        content = path.read_text(encoding="utf-8")
        updated = content
        for old, new in REPLACEMENTS:
            updated = updated.replace(old, new)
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
