"""Adapter to the published Uzu 0.6.11 Python streaming API."""

import importlib
from importlib.metadata import version
import platform
import sys
import time
from typing import Any, Callable

from metrics import RunMetrics, final_metrics

UZU_VERSION = "0.6.11"
UPSTREAM_SHA = "319787f6cdf902f12744cba7c7e6863265c21884"
DEFAULT_MODEL = "alibaba:qwen3.5:0.8b:mirai:mirai-m:4"


def load_native() -> Any:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Native local inference requires an Apple Silicon Mac; run the demo on this system.")
    if int(platform.mac_ver()[0].split(".")[0] or "0") < 26:
        raise RuntimeError("The pinned Uzu 0.6.11 wheels require macOS 26.0 or newer.")
    if sys.version_info < (3, 12):
        raise RuntimeError("Uzu 0.6.11 requires Python 3.12 or newer.")
    try:
        installed = version("uzu")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError("Install the native dependency: python -m pip install -r requirements-macos.txt") from error
    if installed != UZU_VERSION:
        raise RuntimeError(f"Expected uzu=={UZU_VERSION}, found {installed}.")
    return importlib.import_module("uzu")


async def collect_reply(
    session: Any, api: Any, messages: list, config: Any, *, clock: Callable[[], float] = time.perf_counter,
) -> tuple[RunMetrics, str | None, str | None]:
    """Time request-to-stream completion and retain the final cumulative snapshot."""
    started = clock()
    stream = await session.reply_with_stream(messages, config)
    latest = None
    first_snapshot = None
    async for chunk in stream.iterator():
        if isinstance(chunk, api.ChatSessionStreamChunk.Error):
            raise RuntimeError(f"Uzu stream failed: {chunk.error}")
        if isinstance(chunk, api.ChatSessionStreamChunk.ToolResults):
            raise RuntimeError("Unexpected tool results in a text-only benchmark")
        if isinstance(chunk, api.ChatSessionStreamChunk.Replies):
            if len(chunk.replies) > 1:
                raise RuntimeError("Expected one reply in the text-only benchmark")
            if chunk.replies:
                latest = chunk.replies[0]
                count = latest.stats.tokens_count_output
                if first_snapshot is None and count is not None and count > 0:
                    first_snapshot = clock() - started
    elapsed = clock() - started
    if latest is None:
        raise RuntimeError("Uzu completed without a reply snapshot")
    if latest.finish_reason == api.ChatReplyFinishReason.Stop:
        finish_reason = "Stop"
    elif latest.finish_reason == api.ChatReplyFinishReason.Length:
        finish_reason = "Length"
    else:
        raise RuntimeError(f"Uzu reply did not complete normally: finish_reason={latest.finish_reason}")
    record = final_metrics(latest.stats, elapsed, first_snapshot, finish_reason)
    return record, latest.message.text, latest.message.reasoning


async def benchmark(
    model_identifier: str, prompt: str, *, runs: int, warmups: int, token_limit: int,
) -> dict:
    if runs < 1 or warmups < 0 or token_limit < 1 or not prompt.strip():
        raise ValueError("runs/token_limit must be positive, warmups nonnegative, and prompt nonempty")
    if not model_identifier.strip():
        raise ValueError("model identifier must be nonempty")
    api = load_native()
    engine_config = (api.EngineConfig.create().with_allow_ollama_usage(False).with_allow_lmstudio_usage(False))
    engine = await api.Engine.create(engine_config)
    model = await engine.model(model_identifier)
    if model is None:
        raise RuntimeError(f"Model is not available from the Uzu registry: {model_identifier}")
    if model.is_remote or not model.is_chat_capable:
        raise ValueError("Choose a local chat-capable Uzu model for this hardware benchmark.")
    async for _ in (await engine.download(model)).iterator():
        pass
    session = await engine.chat(model, api.ChatConfig.create())
    config = (api.ChatReplyConfig.create().with_token_limit(token_limit)
              .with_sampling_method(api.SamplingMethod.Greedy()).with_tool_turn_limit(0))
    messages = [api.ChatMessage.user().with_text(prompt)]
    records: list[RunMetrics] = []
    final_text = final_reasoning = None
    for index in range(warmups + runs):
        await session.reset()
        record, text, reasoning = await collect_reply(session, api, messages, config)
        if index >= warmups:
            records.append(record)
            final_text, final_reasoning = text, reasoning
    from metrics import summarize
    return {
        "mode": "native_local_inference", "hardware_measurements": True,
        "uzu_version": UZU_VERSION, "reference_upstream_sha": UPSTREAM_SHA,
        "system": platform.system(), "os_version": platform.mac_ver()[0],
        "machine": platform.machine(), "python": platform.python_version(),
        "model": model_identifier, "prompt": prompt, "token_limit": token_limit,
        "sampling": "greedy", "excluded_warmup_runs": warmups,
        "session_policy": "One loaded session; reset before every request. Inspect cached token counts.",
        "summary": summarize(records), "runs": [record.as_dict() for record in records],
        "last_output_text": final_text, "last_output_reasoning": final_reasoning,
    }
