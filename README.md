# xadupre.github.io

![Repo size](https://img.shields.io/github/repo-size/xadupre/xadupre.github.io)

Dashboard data are read from [`_public_data`](https://github.com/xadupre/_public_data).
Recorders not yet migrated there leave their snapshots stale or unavailable.
Update times use the GitHub commits API, which is rate-limited for anonymous visitors.

The `DOC:` workflows check the latest stable GitHub release of `onnx-light`,
`onnx-light-cpu` and `yet-another-onnx-builder` every Monday at 06:00 UTC, or
when launched manually. Each builds only releases newer than the version in
`docs/release-versions.json` and updates that file with the documentation.
Manual runs must target the default branch. The workflows request a GitHub
Pages build after publishing and retry an outdated deployment on later runs;
Pages must remain configured to deploy from the root of the default branch.
