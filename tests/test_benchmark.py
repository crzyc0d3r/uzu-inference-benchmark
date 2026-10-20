"""Offline contracts for cumulative streaming metrics and analytical examples."""

from pathlib import Path
from enum import Enum, auto
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import adapter
from analysis import analytical_demo, expected_accepted_prefix, verify_paths
from metrics import final_metrics, summarize


def stats(count=5, **changes):
    values = dict(
        duration=1.2, time_to_first_token=0.2, tokens_count_input=40,
        tokens_count_input_cached=0, tokens_count_output=count,
        prefill_tokens_per_second=200.0, generate_tokens_per_second=4.0,
        speculator_stats=None, memory_used_bytes=1024,
    )
    values.update(changes)
    return NS(**values)


class Replies:
    def __init__(self, replies):
        self.replies = replies


class Error:
    def __init__(self, error):
        self.error = error


class ToolResults:
    pass


CHUNKS = NS(Replies=Replies, Error=Error, ToolResults=ToolResults)


class FinishReason(Enum):
    Stop = auto()
    Length = auto()
    Cancelled = auto()
    ContextLimitReached = auto()
    ToolCalls = auto()
    Rejected = auto()


API = NS(ChatSessionStreamChunk=CHUNKS, ChatReplyFinishReason=FinishReason)


def reply(count=5, *, finish_reason=FinishReason.Stop, **changes):
    return NS(stats=stats(count, **changes), message=NS(text="answer", reasoning=None), finish_reason=finish_reason)


class Stream:
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    def iterator(self):
        return self


class Session:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []
        self.resets = 0

    async def reset(self):
        self.resets += 1

    async def reply_with_stream(self, messages, config):
        self.calls.append((messages, config))
        return Stream(self.chunks)


class MetricTests(unittest.TestCase):
    def test_native_rate_is_not_recalculated_with_wrong_denominator(self):
        result = final_metrics(stats(), 2.0, 0.4, "Stop")
        self.assertEqual(result.output_tokens, 5)
        self.assertEqual(result.engine_generate_tokens_per_second, 4.0)
        self.assertEqual(result.wall_output_tokens_per_second, 2.5)
        self.assertEqual(result.engine_ttft_seconds, 0.2)
        self.assertEqual(result.client_first_output_snapshot_seconds, 0.4)

    def test_unavailable_token_counts_and_rates_remain_unknown(self):
        result = final_metrics(stats(None, generate_tokens_per_second=None, time_to_first_token=None), 2.0, None, "Stop")
        self.assertIsNone(result.output_tokens)
        self.assertIsNone(result.wall_output_tokens_per_second)
        self.assertIsNone(result.engine_ttft_seconds)
        self.assertIsNone(result.engine_generate_tokens_per_second)

    def test_zero_and_single_token_counts_do_not_invent_generation_tps(self):
        for count in (0, 1):
            result = final_metrics(stats(count, generate_tokens_per_second=None), 2.0, None, "Stop")
            self.assertEqual(result.wall_output_tokens_per_second, count / 2)
            self.assertIsNone(result.engine_generate_tokens_per_second)

    def test_speculation_stats_are_preserved(self):
        speculator = NS(tokens_per_forward_pass=2.4, num_decode_forward_passes=12)
        result = final_metrics(stats(speculator_stats=speculator), 2.0, 0.4, "Stop")
        self.assertEqual(result.tokens_per_forward_pass, 2.4)
        self.assertEqual(result.reported_decode_forward_passes, 12)

    def test_invalid_times_and_counts_are_rejected(self):
        for wall in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                final_metrics(stats(), wall, None, "Stop")
        for count in (-1, 1.2, True):
            with self.assertRaises(ValueError):
                final_metrics(stats(count), 2, None, "Stop")
        with self.assertRaises(ValueError):
            final_metrics(stats(), 2, 3, "Stop")

    def test_aggregate_is_weighted_and_missing_samples_are_counted(self):
        records = [final_metrics(stats(5), 2, 0.4, "Stop"), final_metrics(stats(15, time_to_first_token=None), 3, None, "Length")]
        result = summarize(records)
        self.assertEqual(result["aggregate_wall_output_tokens_per_second"], 4.0)
        self.assertEqual(result["available_engine_ttft_seconds"], 1)
        self.assertEqual(result["measured_runs"], 2)
        with self.assertRaises(ValueError):
            summarize([])

    def test_metric_records_require_successful_finish_reasons(self):
        for finish_reason in ("Stop", "Length"):
            record = final_metrics(stats(), 2, 0.4, finish_reason)
            self.assertEqual(record.as_dict()["finish_reason"], finish_reason)
        for finish_reason in (None, "Cancelled", "Rejected", "ToolCalls", "ContextLimitReached"):
            with self.subTest(finish_reason=finish_reason), self.assertRaisesRegex(ValueError, "normal Stop or Length"):
                final_metrics(stats(), 2, 0.4, finish_reason)


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_snapshots_are_cumulative_not_additive(self):
        session = Session([Replies([reply(0)]), Replies([reply(2)]), Replies([reply(5)])])
        clock = iter([10.0, 10.4, 12.0]).__next__
        record, text, reasoning = await adapter.collect_reply(session, API, ["prompt"], object(), clock=clock)
        self.assertEqual(record.output_tokens, 5)
        self.assertAlmostEqual(record.wall_seconds, 2.0)
        self.assertAlmostEqual(record.client_first_output_snapshot_seconds, 0.4)
        self.assertEqual(text, "answer")
        self.assertIsNone(reasoning)

    async def test_success_requires_final_stop_or_length_after_intermediate_snapshots(self):
        for reason in (FinishReason.Stop, FinishReason.Length):
            session = Session([Replies([reply(2, finish_reason=None)]), Replies([reply(5, finish_reason=reason)])])
            clock = iter([0.0, 0.4, 2.0]).__next__
            record, _, _ = await adapter.collect_reply(session, API, [], None, clock=clock)
            self.assertEqual(record.finish_reason, reason.name)
            self.assertEqual(record.output_tokens, 5)

    async def test_interrupted_rejected_tool_context_limit_and_nonterminal_replies_fail(self):
        for reason in (None, FinishReason.Cancelled, FinishReason.Rejected,
                       FinishReason.ToolCalls, FinishReason.ContextLimitReached):
            with self.subTest(finish_reason=reason), self.assertRaisesRegex(RuntimeError, "did not complete normally"):
                session = Session([Replies([reply(5, finish_reason=reason)])])
                await adapter.collect_reply(session, API, [], None)

    async def test_earlier_stop_does_not_override_nonterminal_final_snapshot(self):
        session = Session([Replies([reply(2)]), Replies([reply(5, finish_reason=None)])])
        with self.assertRaisesRegex(RuntimeError, "did not complete normally"):
            await adapter.collect_reply(session, API, [], None)

    async def test_missing_counts_do_not_use_text_length(self):
        session = Session([Replies([reply(None)])])
        clock = iter([0.0, 1.0]).__next__
        record, _, _ = await adapter.collect_reply(session, API, [], None, clock=clock)
        self.assertIsNone(record.output_tokens)
        self.assertIsNone(record.client_first_output_snapshot_seconds)

    async def test_stream_errors_and_invalid_reply_shapes_fail(self):
        cases = [([], "without a reply"), ([Error("device lost")], "device lost"),
                 ([ToolResults()], "Unexpected tool"), ([Replies([reply(), reply()])], "Expected one reply")]
        for chunks, expected in cases:
            with self.subTest(expected=expected), self.assertRaisesRegex(RuntimeError, expected):
                await adapter.collect_reply(Session(chunks), API, [], None)


class AnalyticalTests(unittest.TestCase):
    def test_expectation_matches_explicit_prefix_probabilities(self):
        self.assertAlmostEqual(expected_accepted_prefix([0.5, 0.5, 0.5]), 0.5 + 0.25 + 0.125)
        self.assertEqual(expected_accepted_prefix([1] * 16), 16)
        self.assertEqual(expected_accepted_prefix([0] * 16), 0)
        self.assertEqual(expected_accepted_prefix([]), 0)
        for probability in (-1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                expected_accepted_prefix([probability])

    def test_verifier_keeps_longest_matching_path_and_target_fallback(self):
        result = verify_paths(["a", "b", "c"], [["a", "x"], ["a", "b", "x"]])
        self.assertEqual(result["committed_tokens"], ["a", "b", "c"])
        self.assertEqual(result["accepted_draft_tokens"], ["a", "b"])
        self.assertEqual(verify_paths(["a"], [["a"]])["target_fallback_token"], None)
        self.assertEqual(verify_paths(["a"], [])["committed_tokens"], ["a"])
        with self.assertRaises(ValueError):
            verify_paths([], [])

    def test_demo_is_explicitly_analytical(self):
        result = analytical_demo()
        self.assertFalse(result["hardware_measurements"])
        self.assertEqual(result["mode"], "offline_analytical_demo")
        self.assertEqual(result["proposal_positions"], 16)


class NativeGuardTests(unittest.TestCase):
    def test_non_mac_and_wrong_version_fail_before_importing_native_code(self):
        with patch("adapter.platform.system", return_value="Windows"), self.assertRaisesRegex(RuntimeError, "Apple Silicon"):
            adapter.load_native()
        with patch("adapter.platform.system", return_value="Darwin"), patch("adapter.platform.machine", return_value="arm64"), patch("adapter.platform.mac_ver", return_value=("15.0", (), "")), self.assertRaisesRegex(RuntimeError, "macOS 26"):
            adapter.load_native()

    def test_native_requirement_matches_adapter_version(self):
        requirements = (Path(__file__).resolve().parents[1] / "requirements-macos.txt").read_text()
        self.assertIn(f"uzu=={adapter.UZU_VERSION}", requirements)


class NativeFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_api_sequence_resets_and_excludes_warmups(self):
        calls = []
        session = Session([Replies([reply()])])
        model_object = NS(is_remote=False, is_chat_capable=True)

        class EngineConfig:
            @staticmethod
            def create():
                return EngineConfig()

            def with_allow_ollama_usage(self, value):
                calls.append(("ollama", value))
                return self

            def with_allow_lmstudio_usage(self, value):
                calls.append(("lmstudio", value))
                return self

        class Engine:
            @staticmethod
            async def create(config):
                calls.append(("create", type(config)))
                return Engine()

            async def model(self, identifier):
                calls.append(("model", identifier))
                return model_object

            async def download(self, model):
                calls.append(("download", model))
                return Stream([])

            async def chat(self, model, config):
                calls.append(("chat", model))
                return session

        class ChatReplyConfig:
            @staticmethod
            def create():
                return ChatReplyConfig()

            def with_token_limit(self, value):
                calls.append(("token_limit", value))
                return self

            def with_sampling_method(self, value):
                calls.append(("greedy", value))
                return self

            def with_tool_turn_limit(self, value):
                calls.append(("tool_limit", value))
                return self

        class Message:
            def with_text(self, text):
                return text

        fake = NS(
            EngineConfig=EngineConfig, Engine=Engine, ChatReplyConfig=ChatReplyConfig,
            ChatConfig=NS(create=lambda: "chat-config"), ChatMessage=NS(user=lambda: Message()),
            SamplingMethod=NS(Greedy=lambda: "greedy-object"), ChatSessionStreamChunk=CHUNKS,
            ChatReplyFinishReason=FinishReason,
        )
        with patch("adapter.load_native", return_value=fake):
            result = await adapter.benchmark("custom:local:chat-model", "explain", runs=2, warmups=1, token_limit=8)
        self.assertEqual(session.resets, 3)
        self.assertEqual(len(session.calls), 3)
        self.assertEqual(len(result["runs"]), 2)
        self.assertIn(("ollama", False), calls)
        self.assertIn(("lmstudio", False), calls)
        self.assertIn(("token_limit", 8), calls)
        self.assertIn(("tool_limit", 0), calls)
        self.assertIn(("model", "custom:local:chat-model"), calls)
        self.assertEqual(result["model"], "custom:local:chat-model")
        self.assertEqual(result["summary"]["measured_runs"], 2)
        for remote, chat in ((True, True), (False, False)):
            model_object.is_remote, model_object.is_chat_capable = remote, chat
            with patch("adapter.load_native", return_value=fake), self.assertRaisesRegex(ValueError, "local chat-capable"):
                await adapter.benchmark("custom:model", "prompt", runs=1, warmups=0, token_limit=1)

    async def test_invalid_run_parameters_and_empty_models_are_rejected(self):
        for options in (dict(runs=0, warmups=0, token_limit=8), dict(runs=1, warmups=-1, token_limit=8), dict(runs=1, warmups=0, token_limit=0)):
            with self.assertRaises(ValueError):
                await adapter.benchmark(adapter.DEFAULT_MODEL, "prompt", **options)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            await adapter.benchmark("", "prompt", runs=1, warmups=0, token_limit=1)


if __name__ == "__main__":
    unittest.main()
