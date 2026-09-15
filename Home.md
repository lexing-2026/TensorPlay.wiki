> **Read the whole stack.** A learner-first, DIY-ready framework for tensors, kernels, and custom hardware.

TensorPlay is a learner-friendly, DIY-ready deep learning framework designed to make neural-network internals visible and custom hardware experimentation practical. The whole stack — Python API, C++ core, CUDA kernels, compiler — is engineered to be read: clean implementations, explicit computation graphs, and no black box between your model and the hardware.

## Wiki directory

| Page | Contents |
| --- | --- |
| [Getting Started](/lexing-2026/TensorPlay/wiki/Getting-Started) | Install (PyPI / CUDA / nightly / from source) and run the first examples |
| [Architecture](/lexing-2026/TensorPlay/wiki/Architecture) | The four pillars — tensorplay, p10, tpx, stax — and where to dig deeper |
| [FAQ](/lexing-2026/TensorPlay/wiki/FAQ) | Out-of-memory fixes, build troubleshooting, testing, release channels |

## Quick links

- [Documentation](https://tensorplay.cn)
- [Tutorials](https://www.tensorplay.cn/en/guide/tutorials) — linear regression from scratch, MNIST CNN, custom datasets, model saving/loading
- [Source code](https://github.com/lexing-2026/TensorPlay)
- [Issue tracker](https://github.com/lexing-2026/TensorPlay/issues)
- [Discussions](https://github.com/lexing-2026/TensorPlay/discussions)
- [Releases](https://github.com/lexing-2026/TensorPlay/releases)
- [White paper](https://github.com/lexing-2026/TensorPlay/blob/main/docs/whitepaper/main.pdf) — the whole stack with `path:line` citations
- [Blog series](https://github.com/lexing-2026/TensorPlay/tree/main/docs/blogs) — one pillar per post
- [Benchmarks](https://github.com/lexing-2026/TensorPlay/tree/main/benchmark)
- [Contributing guide](https://github.com/lexing-2026/TensorPlay/blob/main/CONTRIBUTING.md)
- [Security policy](https://github.com/lexing-2026/TensorPlay/blob/main/SECURITY.md)

## Architecture

- **tensorplay** — Python API for tensors, autograd, neural networks, optimizers, data loading, and serialization.
- **p10** — C++ core engine for tensor storage, memory management, and CPU/CUDA kernels.
- **tpx** — Explicit autograd and computation-graph execution layer.
- **stax** — JIT compiler playground for graph capture, lowering, and operator fusion.
- **tensorplay.nn** — Neural-network building blocks such as modules, layers, activations, and losses.
- **tensorplay.optim** — Optimizers and learning-rate scheduling.

See the [Architecture](/lexing-2026/TensorPlay/wiki/Architecture) page for the design rationale, benchmark highlights, and deep-dive material.

## Development and releases

The `main` branch is the active development line. Release candidates use versions such as `X.Y.0rcN`; stable releases use `X.Y.0`; nightly builds use date-based development versions. The package version lives in [`version.txt`](https://github.com/lexing-2026/TensorPlay/blob/main/version.txt), and the wheel matrix (platforms, CUDA variants, the ROCm channel) is documented in [`RELEASE.md`](https://github.com/lexing-2026/TensorPlay/blob/main/RELEASE.md).

For contribution workflow, issue triage, release notes, and CI conventions, see the repository documentation and templates linked above.

## Community

- [Discord](https://discord.gg/u6T5e2kGJm) — questions, ideas, showcase
- [Issue tracker](https://github.com/lexing-2026/TensorPlay/issues) — bug reports, feature requests, RFCs
- Email: feedback@tensorplay.cn

Bug reports, feature requests, performance regressions, and configuration questions should use the appropriate issue template. Security vulnerabilities should be reported privately through GitHub's security reporting flow.

## License

TensorPlay is licensed under the [Apache 2.0 License](https://github.com/lexing-2026/TensorPlay/blob/main/LICENSE).