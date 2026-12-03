"""Harden Mermaid source restoration in generated Sphinx HTML."""

import argparse
from pathlib import Path

OLD_RESTORE = "el.innerHTML = el.getAttribute('data-original-code');"
OLD_SAVE = "el.setAttribute('data-original-code', el.innerHTML);"
REPLACEMENTS = (
    (OLD_RESTORE, "el.textContent = el.getAttribute('data-original-code');"),
    (OLD_SAVE, "el.setAttribute('data-original-code', el.textContent);"),
    (
        "Storing original code for first run: `, el.innerHTML",
        "Storing original code for first run: `, el.textContent",
    ),
    (
        "Storing original code for re-run: `, el.innerHTML",
        "Storing original code for re-run: `, el.textContent",
    ),
)


def harden_html(directory: Path) -> int:
    if not directory.is_dir():
        raise NotADirectoryError(f"Documentation directory not found: {directory}")

    pages = 0
    modified = 0
    for path in directory.rglob("*.html"):
        pages += 1
        content = path.read_text(encoding="utf-8")
        if OLD_RESTORE not in content:
            continue
        if OLD_SAVE not in content:
            raise ValueError(f"Unrecognized Mermaid source capture in {path}")
        for old, new in REPLACEMENTS:
            content = content.replace(old, new)
        path.write_text(content, encoding="utf-8")
        modified += 1
    if not pages:
        raise ValueError(f"No HTML pages found in {directory}")
    return modified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Generated Sphinx HTML directory")
    args = parser.parse_args()
    print(f"Hardened Mermaid restoration in {harden_html(args.directory)} HTML pages.")


if __name__ == "__main__":
    main()
