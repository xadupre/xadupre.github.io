# xadupre.github.io

![Repo size](https://img.shields.io/github/repo-size/xadupre/xadupre.github.io)

Dashboard data are read from [`_public_data`](https://github.com/xadupre/_public_data).
Recorders not yet migrated there leave their snapshots stale or unavailable.
Update times use the GitHub commits API, which is rate-limited for anonymous visitors.

The `DOC:` workflows build documentation every Monday at 06:00 UTC, or when
launched manually. Workflows for `onnx-light`, `onnx-light-cpu`,
`yet-another-onnx-builder` and `data-cube` build newer stable releases and
record their versions in `docs/release-versions.json`; `onnx-light-cuda` and
`onnx-light-kernel-images` build from their `main` branches.
Manual runs must target the default branch. The workflows request a GitHub
Pages build after publishing and retry an outdated deployment on later runs;
Pages must remain configured to deploy from the root of the default branch.
