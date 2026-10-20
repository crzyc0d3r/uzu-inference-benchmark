# Uzu inference benchmark

Measure local text generation through the published Uzu Python binding, preserving engine-reported token counts, time to first token (TTFT), generation throughput, cache usage, and optional speculation statistics. A separate offline analytical demo explains acceptance arithmetic and candidate-prefix verification on any computer. It produces no hardware measurements or speedup claims.

The native runner downloads and loads one documented local model, performs an excluded warmup, resets conversation state before each request, then emits individual results and median statistics as JSON. This makes it possible to inspect throughput definitions and caching when measuring a compatible Mac.

## Requirements and verification status

- Python 3.12+ for the project. The offline path and tests have no external dependencies.
- Native path: Apple Silicon Mac, macOS **26.0+**, sufficient free memory/storage for the model, and `uzu==0.6.11`. The release's published wheels are `cp312-abi3-macosx_26_0_arm64` and `cp312-abi3-macosx_26_0_x86_64`; this runner deliberately targets Apple Silicon local inference.
- Network access is required for the initial model registry lookup/download. The default model is `alibaba:qwen3.5:0.8b:mirai:mirai-m:4`, as in the upstream quick start. No API key is required for this local model.
- Verified on Windows with offline deterministic tests and the analytical demo. **Native inference, model download, memory fit, Metal execution, and hardware throughput have not been tested.** Passing contract tests does not establish native wheel compatibility or reproduce a published benchmark.

## Run

From the project directory:

```text
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B benchmark.py demo
python -B benchmark.py demo --output results/analysis.json
```

On a supported Mac, using a Python 3.12+ virtual environment:

```text
python -m pip install -r requirements-macos.txt
python -B benchmark.py run --runs 5 --warmups 1 --token-limit 128 --output results/native.json
python -B benchmark.py run --prompt "Explain how a KV cache works." --runs 3 --warmups 1
```

To select a different size or quantization, pass `--model` with its exact Uzu registry identifier. The registry validates availability; remote models and models without chat support are rejected. The default 0.8B model is a quick-start choice, not a substitute for a 9B benchmark. The upstream native benchmark documentation references the model repository `trymirai/Qwen3.5-9B-M`, but a model repository name is not necessarily a Python registry identifier: use an actual identifier returned by Uzu's model registry rather than guessing one.

The `run` command disables Ollama and LM Studio discovery and never configures cloud credentials. Model download and loading, session reset, and warmups occur outside measured request intervals. The same loaded session is reused, and its `reset()` method is called before every request. This clears conversation state; inspect `cached_input_tokens` rather than assuming every request is uncached. There is no cold-cache comparison, model/quantization speed comparison, or competing-engine benchmark here.

JSON is printed to stdout and optionally saved to the requested path. Generated `results/`, model/data folders, Python caches, and environment files are ignored by Git. Native results contain the prompt and final reply, so review them before sharing.

## Optional upstream 9B native benchmark

For the current engine's 9B path, the pinned upstream repository provides its own Rust benchmark adapter. This is separate from this project's Python client and has **not been built or run here**. It requires a compatible Mac with Metal development tools and the upstream Rust nightly toolchain. Check the upstream build instructions and available memory before downloading the larger model.

On that Mac, check out the reviewed revision and launch the exact command documented upstream:

```text
git clone https://github.com/trymirai/uzu.git uzu-upstream
cd uzu-upstream
git checkout 319787f6cdf902f12744cba7c7e6863265c21884
cargo run --release -p benchmarks-uzu -- -m "trymirai/Qwen3.5-9B-M"
```

Once the adapter waits on standard input, enter a request on a single line:

```json
{"prompt_text": "Explain speculative decoding in three concise sentences.", "max_tokens": 128}
```

The upstream runner emits a JSON Lines result and waits for another request. Its documentation says the current configuration enables **DFlash only on M5, M5 Pro, and M5 Max**. Its source rejects `speculative_depth` overrides and uses the model default. This recipe therefore does not force Weaver, prove a 16-position configuration, or reproduce a particular speedup. Record the emitted native metrics and actual model/hardware configuration before drawing performance conclusions.

## Metrics and their boundaries

| Field | Meaning |
| --- | --- |
| `finish_reason` | Final native completion reason: only `Stop` (normal end) or `Length` (requested token limit) is accepted as a measured result. |
| `output_tokens` | `ChatReplyStats.tokens_count_output` from the final cumulative snapshot. Never whitespace counts and never a sum across snapshots. |
| `input_tokens`, `cached_input_tokens` | Native input/cache counters; unavailable values remain `null`. |
| `engine_ttft_seconds` | Native `time_to_first_token`. The inspected local implementation measures from prefill start to first token. |
| `client_first_output_snapshot_seconds` | Host wall time until the first snapshot reporting a positive output token count. This includes binding/stream overhead and can observe several tokens together. It is not a precise first-token timestamp. |
| `engine_generate_tokens_per_second` | Native `generate_tokens_per_second`. The inspected local implementation uses `(output_tokens - 1) / (last_token_time - first_token_time)` when at least two tokens and a positive interval exist. |
| `wall_seconds` | `perf_counter()` interval covering `reply_with_stream()` and draining its iterator. |
| `wall_output_tokens_per_second` | Final output tokens divided by host wall seconds, including prefill and binding overhead. It differs from the engine's generation-only rate. |
| `tokens_per_forward_pass` | Optional native speculation metric, copied without estimating acceptance from text. |
| `reported_decode_forward_passes` | Native `num_decode_forward_passes`. At the inspected SHA its producer actually adds prefill and decode pass counters; interpret this field with that implementation detail. |
| `memory_used_bytes` | Optional engine-reported memory use, not system-wide peak resident memory. |

The summary reports each median's available sample count and a token-weighted aggregate wall throughput (`sum(output_tokens) / sum(wall_seconds)`). Missing token counts keep the aggregate `null`. A final `Stop` or `Length` reason is required for every request, including warmups. `Cancelled`, `Rejected`, `ToolCalls`, `ContextLimitReached`, and a missing/nonterminal reason fail the run instead of entering a partial generation into its normal measurements. The tool-turn limit prevents automatic tool execution; it does not by itself guarantee a tool-free completion. Stream errors, missing reply snapshots, unexpected tool results, and multiple replies also fail the run. Greedy sampling and a token limit are explicit; reasoning tokens are included according to the engine's counters and may consume the limit.

## Weaver and the offline illustration

Uzu's current engine includes a Weaver draft module with configurable depth/candidate capacity, candidate-tree construction, and target verification machinery. Parallel proposals can expose more continuations to one target verification operation; the accepted prefix still depends on matching the target. A 16-position draft horizon is used here as an educational setting, not a universal property asserted for every Uzu model.

`demo` computes `E[K] = sum(product(p[0:k]))` for up to 16 independent proposed positions and then verifies hand-written candidate paths against a known target sequence. For equal acceptance probability `p`, this becomes `p + p^2 + ... + p^16`. A rejected proposal stops that path's accepted prefix; the illustration then commits the next token from its oracle target. Independence and fixed acceptance probabilities are simplifying assumptions, not a model of measured Weaver behavior. It implements neither a trained draft model, exact stochastic speculative sampling, GPU kernels, nor real parallel tree attention.

The published Python `ChatConfig` inspected for version 0.6.11 exposes context length and sampling seed, with no documented Weaver depth or enable/disable toggle. The native runner therefore benchmarks that public binding as configured by Uzu. Its default model is not asserted to use Weaver. Any optional speculation metrics are reported if present; no causal speedup is inferred. Reproducing a specific Weaver result requires the appropriate engine revision, model/speculator weights, settings, hardware, and a controlled baseline outside this project's scope.

```mermaid
flowchart LR
    CLI[benchmark.py] --> Mode{Command}
    Mode -->|demo| A[Independent acceptance arithmetic]
    A --> V[Oracle prefix verification]
    V --> J[Clearly labeled analytical JSON]
    Mode -->|run on supported Mac| U[Uzu Engine and local model]
    U --> S[Reset session and stream reply]
    S --> F[Final cumulative native stats]
    F --> M[Metric records and summaries]
    M --> H[Hardware result JSON]
```

## CODE MAP

| File | Responsibility and connections |
| --- | --- |
| `benchmark.py` | Single CLI entry point; selects offline analysis or the async native runner, validates errors, prints/writes JSON. |
| `adapter.py` | Native platform/package guards, exact Uzu API sequence, warmup/reset loop, cumulative streaming collection, host timings, result metadata. Calls `metrics.py`. |
| `metrics.py` | Validates native numeric fields, preserves unavailable metrics, separates engine/client timing definitions, summarizes measured runs. |
| `analysis.py` | Dependency-free acceptance expectation and oracle path verification; creates the explicitly analytical demo result. |
| `tests/test_benchmark.py` | Deterministic offline contracts for streaming snapshots and terminal finish reasons, errors, native method sequence, warmup exclusion, guards, metric arithmetic, and analytical edge cases. No native engine import or model download. |
| `requirements.txt` | Documents the standard-library-only offline dependency set. |
| `requirements-macos.txt` | Pins the optional native binding release. |
| `.gitignore` | Excludes generated outputs, caches, models/data, and environment files. |

## Upstream references

API/source review is pinned to Uzu commit [`319787f6cdf902f12744cba7c7e6863265c21884`](https://github.com/trymirai/uzu/tree/319787f6cdf902f12744cba7c7e6863265c21884), inspected 2026-10-20. The published Python package is pinned separately; a current source SHA does not imply every new engine feature ships through that release's Python binding.

- [Uzu upstream repository](https://github.com/trymirai/uzu)
- [Python quick start and streaming example](https://github.com/trymirai/uzu/blob/319787f6cdf902f12744cba7c7e6863265c21884/crates/legacy/uzu/bindings/python/README.md)
- [Python signatures: engine/session/config/statistics](https://github.com/trymirai/uzu/blob/319787f6cdf902f12744cba7c7e6863265c21884/crates/legacy/uzu/bindings/python/uzu/__init__.pyi)
- [Native local timing/statistics implementation](https://github.com/trymirai/uzu/blob/319787f6cdf902f12744cba7c7e6863265c21884/crates/legacy/nagare/src/chat/token.rs)
- [Weaver configuration](https://github.com/trymirai/uzu/blob/319787f6cdf902f12744cba7c7e6863265c21884/crates/uzu-engine/src/config/weaver.rs) and [candidate-tree implementation](https://github.com/trymirai/uzu/blob/319787f6cdf902f12744cba7c7e6863265c21884/crates/uzu-engine/src/encodable_block/weaver.rs)
- [Published Uzu 0.6.11 files and platform tags](https://pypi.org/project/uzu/0.6.11/#files)
- [Upstream native benchmark instructions and 9B model repository reference](https://github.com/trymirai/uzu/blob/319787f6cdf902f12744cba7c7e6863265c21884/scripts/benchmarks/README.md)

This project is an independent client and small teaching example. It does not bundle upstream kernels or model weights.
