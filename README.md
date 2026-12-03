# xadupre.github.io

![Repo size](https://img.shields.io/github/repo-size/xadupre/xadupre.github.io)

Dashboard data are read from [`_public_data`](https://github.com/xadupre/_public_data).
Recorders not yet migrated there leave their snapshots stale or unavailable.
Update times use the GitHub commits API, which is rate-limited for anonymous visitors.

The documentation workflow checks the latest stable GitHub release of
`onnx-light`, `onnx-light-cpu` and `yet-another-onnx-builder` every Monday
at 06:00 UTC, or when launched manually. It builds only releases newer than
the versions in `docs/release-versions.json` and updates that file only when
the corresponding documentation is committed successfully. Manual runs must
target the default branch. The workflow does not configure GitHub Pages
deployment.
