# xadupre.github.io

![Repo size](https://img.shields.io/github/repo-size/xadupre/xadupre.github.io)

This repository hosts [Xavier Dupré's GitHub Pages site](https://xadupre.github.io/):
C++ and Python library documentation, links to VS Code extensions, and
dashboards for benchmarks, coverage, downloads, stars, and pull requests.

## Dashboards

The [homepage](https://xadupre.github.io/#dashboards-title) lists the dashboards.
Most read snapshots from [`xadupre/_public_data`](https://github.com/xadupre/_public_data).
Snapshot dates shown on the pages are looked up through the GitHub commits API
and may be unavailable when anonymous requests hit the rate limit.

- **Benchmarks and coverage:** [onnx-light benchmarks](dashboard/onnx-light/benchmark.html),
  [onnx-light-cpu examples](dashboard/onnx-light-cpu/cpu-benchmark.html), and
  coverage reports for ONNX, onnx-light, onnx-light-cpu, and Yobx.
- **Native C++ model benchmarks:** [history](dashboard/onnx-light/model-benchmark.html)
  and [performance by weight size and version](dashboard/onnx-light/model-benchmark-scaling.html).
  They cover graph manipulation, serialization and I/O using real weights,
  inline or external, and one or four requested threads.
- **Project tracking:** [project releases](dashboard/project-releases.html) looks up
  the latest stable release tag, its publication date, and the declared default-branch
  version (when available) for homepage projects and external libraries directly from GitHub
  (cached for one hour in the browser to stay under the GitHub API rate limit).
  [Release environments](dashboard/release-environments.html) lists the OS, architecture,
  minimum glibc/musl/macOS version and Python versions covered by the wheels and binaries
  attached to the latest release of each homepage project.
  Other dashboards cover [PyPI downloads](dashboard/pypi-downloads.html),
  [GitHub release downloads](dashboard/github-release-downloads.html),
  [VS Code extension downloads](dashboard/vscode-downloads.html),
  [GitHub stars](dashboard/github-stars.html), and PR activity for ONNX, the ONNX
  Runtime family, llama.cpp, Ollama, scikit-learn, SGLang, vLLM, and vllm.cpp.

## Documentation publishing

The [`DOC:` workflows](.github/workflows) run every Monday at 06:00 UTC and can
also be launched manually from the default branch.

| Projects | When documentation is built |
| --- | --- |
| [onnx-light](docs/onnx-light/index.html), [onnx-light-cpu](docs/onnx-light-cpu/index.html), [data-cube](docs/data-cube/index.html) | When a stable GitHub release is newer than the one recorded in [`docs/release-versions.json`](docs/release-versions.json). A `null` entry means no release has been published to the site yet. |
| [yet-another-onnx-builder (Yobx)](docs/yet-another-onnx-builder/index.html) | When `docs/yobx-source-revision.txt` is missing or its SHA differs from the upstream default-branch commit, regardless of releases. |
| [onnx-light-cuda](.github/workflows/doc_onnx_light_cuda.yml), [onnx-light-kernel-images](.github/workflows/doc_onnx_light_kernel_images.yml) | On every run, from the respective upstream `main` branches. |

The shared build and publish actions use Python 3.14. The build job has
read-only repository permissions and uploads the generated HTML. A separate
job on a fresh runner has write access to repository contents and GitHub Pages;
it publishes the artifact to `docs/<project>/` without executing upstream
project code.

GitHub Pages must deploy from the root of the default branch. The publication
job requests a Pages build when the deployment is out of date, so later runs can
retry it even when no new documentation was generated.
