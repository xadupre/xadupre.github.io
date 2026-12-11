# xadupre.github.io

![Repo size](https://img.shields.io/github/repo-size/xadupre/xadupre.github.io)

Dashboard data are read from [`_public_data`](https://github.com/xadupre/_public_data).
Recorders not yet migrated there leave their snapshots stale or unavailable.
Update times use the GitHub commits API, which is rate-limited for anonymous visitors.

The `DOC:` workflows run every Monday at 06:00 UTC and can also be launched
manually. `onnx-light`, `onnx-light-cpu`, and `data-cube` build only stable
GitHub releases newer than the version in `docs/release-versions.json`. A
`null` version means documentation has not yet been published; the workflow
waits for the first stable release.

`yet-another-onnx-builder` (Yobx) builds the latest commit on its upstream
default branch, even when there is no new GitHub release. It records the
published commit in `docs/yobx-source-revision.txt` and skips rebuilding if the
commit is unchanged.

`onnx-light-cuda` and `onnx-light-kernel-images` build from their `main`
branches.

Documentation jobs use Python 3.15 by default. The `onnx-light`,
`onnx-light-cpu`, and Yobx builds stay on Python 3.14 for ONNX Runtime,
and `onnx-light-kernel-images` stays on 3.14 for the ONNX Light release wheel.
Generation runs with read-only repository permissions. Only a separate
publication job, on a fresh runner after a successful build, receives write
permissions for repository contents and GitHub Pages. It downloads the
generated HTML artifact without rebuilding or executing upstream project code.

Manual runs must target the default branch. The workflows request a GitHub
Pages build after publishing and retry an outdated deployment on later runs;
Pages must remain configured to deploy from the root of the default branch.
