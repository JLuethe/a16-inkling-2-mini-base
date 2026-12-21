# Expert prediction on unseen conversations

Each entry predicts **one expert** at a layer. It counts as a hit if the layer selects that expert among its routed set at the future position. This is fixed-text replay. An independent decoder may visit different histories.

The [three-model analysis](reuse-night.csv) covers two unseen texts per model. Threshold 0 always predicts the most frequent expert for that layer on a separate SQL conversation. For thresholds 1, 3 and 5, choose the most frequent currently active expert over the last five positions including the current one, breaking ties by smaller ID. Abstain if its count is too low. No history crosses conversations. Skip the first four positions and omit positions without a target. The estimated waste assumes one 64-byte line per wrong prediction. Cache hits and actual transfers are unknown.

| Model | Layer positions at distance 1 | Training-frequency hits | Threshold 1 hits | Threshold 3 precision / coverage | Threshold 5 precision / coverage |
|---|---:|---:|---:|---:|---:|
| Cascade V2a | 4,117 | 646 | 2,209 | 62.5% / 77.2% | 74.8% / 35.7% |
| Inkling Q4_K_M | 9,696 | 3,076 | 6,088 | 66.1% / 90.5% | 77.9% / 47.9% |
| Qwen4 IQ4_XS | 7,320 | 797 | 4,541 | 65.9% / 87.6% | 73.5% / 48.5% |

For Inkling, threshold 3 retained 5,799 of 6,088 hits and reduced the wrong-line estimate from 230,912 to 190,528 bytes. At distances 2 and 4 its precision fell to 60.2% and 56.2%. The high-confidence policy costs substantial coverage. No throughput claim follows from these traces.

## Reproduction

Use the [Cascade conversations](https://github.com/JLuethe/nemotron-cascade-3-snapdragon/blob/399b1c6/research/v3/conversations.txt), split on the three-dash separator with a trailing newline per text. Conversation 1 trains the static baseline. Conversations 4 and 7 evaluate all methods. Use the CPU-only [capture probe](ceiling/capture.cpp) on b12973 with two threads on cores 0 and 1, no repacking. For Qwen4 explicitly select LLAMA_LOAD_MODE_MMAP and LLAMA_LAZY_MODE_ON. The three arguments are the model, prompt file and /dev/null for unused logits. Save stdout and successful exit codes as out and exit in separate MODEL-ID folders under the input directory, with model keys cascade, inkling and qwen. Run benchmarks/reuse-night.py on that directory. Never include failed or incomplete traces.

A previous Inkling conversation 0 capture was interrupted when systemd-oomd killed the terminal scope. It is excluded. New captures ran one at a time with memory guardrails, using the isolated runner for all new requests after the interruption. Peak recorded temperature for the analysis set was 56.3°C.
