# TensorPlay

TensorPlay is a learner-friendly, DIY-ready deep learning framework designed to make neural-network internals visible and custom hardware experimentation practical.

## Quick links

- [Documentation](https://tensorplay.cn)
- [Source code](https://github.com/lexing-2026/TensorPlay)
- [Issue tracker](https://github.com/lexing-2026/TensorPlay/issues)
- [Discussions](https://github.com/lexing-2026/TensorPlay/discussions)
- [Releases](https://github.com/lexing-2026/TensorPlay/releases)
- [Contributing guide](https://github.com/lexing-2026/TensorPlay/blob/main/CONTRIBUTING.md)
- [Security policy](https://github.com/lexing-2026/TensorPlay/blob/main/SECURITY.md)

## Architecture

- **tensorplay** — Python API for tensors, autograd, neural networks, optimizers, data loading, and serialization.
- **p10** — C++ core engine for tensor storage, memory management, and CPU/CUDA kernels.
- **tpx** — Explicit autograd and computation-graph execution layer.
- **stax** — JIT compiler playground for graph capture, lowering, and operator fusion.
- **tensorplay.nn** — Neural-network building blocks such as modules, layers, activations, and losses.
- **tensorplay.optim** — Optimizers and learning-rate scheduling.

## Development and releases

The `main` branch is the active development line. Release candidates use versions such as `X.Y.0rcN`; stable releases use `X.Y.0`; nightly builds use date-based development versions.

For contribution workflow, issue triage, release notes, and CI conventions, see the repository documentation and templates linked above.

## Community

Bug reports, feature requests, performance regressions, and configuration questions should use the appropriate issue template. Security vulnerabilities should be reported privately through GitHub's security reporting flow.