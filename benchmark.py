"""Single command-line entry point for analysis and native measurements."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

from adapter import DEFAULT_MODEL, benchmark
from analysis import analytical_demo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="offline arithmetic; no inference or speed measurements")
    demo.add_argument("--output", type=Path, help="optional JSON result path")
    native = commands.add_parser("run", help="measure the published native binding on an Apple Silicon Mac")
    native.add_argument("--model", default=DEFAULT_MODEL, help="exact Uzu registry identifier for a local chat model")
    native.add_argument("--prompt", default="Explain speculative decoding in three concise sentences.")
    native.add_argument("--runs", type=int, default=3)
    native.add_argument("--warmups", type=int, default=1)
    native.add_argument("--token-limit", type=int, default=128)
    native.add_argument("--output", type=Path, help="optional JSON result path")
    args = parser.parse_args()
    try:
        result = analytical_demo() if args.command == "demo" else asyncio.run(benchmark(
            args.model, args.prompt, runs=args.runs, warmups=args.warmups, token_limit=args.token_limit,
        ))
        serialized = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized + "\n", encoding="utf-8")
        print(serialized)
        return 0
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
