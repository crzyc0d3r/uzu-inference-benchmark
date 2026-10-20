"""Convert final cumulative engine snapshots into explicit benchmark records."""

from dataclasses import asdict, dataclass
import math
from statistics import median
from typing import Any


def _number(value: Any, name: str, *, integral: bool = False) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric or None")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    if integral and int(value) != value:
        raise ValueError(f"{name} must be an integer")
    return int(value) if integral else float(value)


@dataclass(frozen=True)
class RunMetrics:
    finish_reason: str
    wall_seconds: float
    client_first_output_snapshot_seconds: float | None
    engine_duration_seconds: float
    engine_ttft_seconds: float | None
    input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    engine_prefill_tokens_per_second: float | None
    engine_generate_tokens_per_second: float | None
    wall_output_tokens_per_second: float | None
    tokens_per_forward_pass: float | None
    reported_decode_forward_passes: int | None
    memory_used_bytes: int | None

    def as_dict(self) -> dict:
        return asdict(self)


def final_metrics(stats: Any, wall_seconds: float, first_snapshot: float | None, finish_reason: str) -> RunMetrics:
    """Read native properties; never estimate token counts or sum stream snapshots."""
    wall = _number(wall_seconds, "wall_seconds")
    first = _number(first_snapshot, "first_snapshot")
    if wall is None or wall <= 0:
        raise ValueError("wall_seconds must be positive")
    if first is not None and first > wall:
        raise ValueError("first snapshot cannot occur after completion")
    if finish_reason not in ("Stop", "Length"):
        raise ValueError("finish_reason must indicate normal Stop or Length completion")
    output_tokens = _number(stats.tokens_count_output, "output_tokens", integral=True)
    speculator = stats.speculator_stats
    return RunMetrics(
        finish_reason=finish_reason,
        wall_seconds=wall,
        client_first_output_snapshot_seconds=first,
        engine_duration_seconds=_number(stats.duration, "engine_duration_seconds"),
        engine_ttft_seconds=_number(stats.time_to_first_token, "engine_ttft_seconds"),
        input_tokens=_number(stats.tokens_count_input, "input_tokens", integral=True),
        cached_input_tokens=_number(stats.tokens_count_input_cached, "cached_input_tokens", integral=True),
        output_tokens=output_tokens,
        engine_prefill_tokens_per_second=_number(stats.prefill_tokens_per_second, "prefill_tps"),
        engine_generate_tokens_per_second=_number(stats.generate_tokens_per_second, "generate_tps"),
        wall_output_tokens_per_second=None if output_tokens is None else output_tokens / wall,
        tokens_per_forward_pass=(None if speculator is None else _number(
            speculator.tokens_per_forward_pass, "tokens_per_forward_pass"
        )),
        reported_decode_forward_passes=(None if speculator is None else _number(
            speculator.num_decode_forward_passes, "reported_decode_forward_passes", integral=True
        )),
        memory_used_bytes=_number(stats.memory_used_bytes, "memory_used_bytes", integral=True),
    )


def summarize(records: list[RunMetrics]) -> dict:
    if not records:
        raise ValueError("at least one measured run is required")
    fields = (
        "wall_seconds", "engine_ttft_seconds", "client_first_output_snapshot_seconds",
        "engine_generate_tokens_per_second", "wall_output_tokens_per_second",
    )
    summary: dict = {"measured_runs": len(records)}
    for name in fields:
        available = [getattr(record, name) for record in records if getattr(record, name) is not None]
        summary[f"median_{name}"] = median(available) if available else None
        summary[f"available_{name}"] = len(available)
    tokens = [record.output_tokens for record in records]
    summary["aggregate_wall_output_tokens_per_second"] = (
        None if any(value is None for value in tokens)
        else sum(tokens) / sum(record.wall_seconds for record in records)
    )
    return summary
