# llama.cpp patches in the tuned runtime

`run-inkling`, `benchmarks/build-backend.py` and `benchmarks/compare.py` use llama.cpp tag `b12973` (commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`) with these three upstream pull requests applied. They are copied byte for byte from GitHub compare diffs. Applied in order to a clean checkout, they reproduce the six changed files of the local tuned tree exactly.

| File | Pull request | Compare range | SHA-256 | What it changes |
|---|---|---|---|---|
| `PR-33837.diff` | [#33837](https://github.com/ggml-org/llama.cpp/pull/33837) | `0c8a972…8febf30` | `ca75b227d5222de4c222df6f9a41a643e86f54499682123591faef650ab6d0ee` | ARM BF16 dot product (`vec.cpp`) |
| `PR-33872.diff` | [#33872](https://github.com/ggml-org/llama.cpp/pull/33872) | `2ed8d09…951e5b4` | `2181e9cdd8fd9787fc93b86378a2249bd7df9115f8392d8075eb5f1280a7898b` | Two-row i8mm Q5_K dot product and two-column routed-expert matmul (`quants.c`, `ggml-cpu.c`) |
| `PR-33873.diff` | [#33873](https://github.com/ggml-org/llama.cpp/pull/33873) | `2ed8d09…eae319b` | `e598479b803dc352524a76a33ef82aafd2fdfe1866460e544947b1e95e016359` | Qwen4 sparse-attention prefix bypass (`qwen4exp.cpp`, `llama-memory-hybrid-idx.*`). Inkling does not use this code. It is included so the tree matches the measured build. |

The same patches and hashes are pinned by the [Qwen4-35B-A3B project](https://github.com/JLuethe/S16-Qwen4-35B-A3B), whose `prepare.sh tuned` built the shared tree. The project's own CPU change is [`../wide-unary.patch`](../wide-unary.patch), which `benchmarks/build-backend.py` applies on top.

llama.cpp and these contributions are MIT licensed. See the upstream repository for authorship.
