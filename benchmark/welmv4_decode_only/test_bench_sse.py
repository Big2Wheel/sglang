"""Host-only checks for client timing across coalesced SSE events."""
from contextlib import nullcontext
import json
from pathlib import Path
from runpy import run_path
import unittest
from unittest.mock import patch


IMPLEMENTATION = run_path(str(Path(__file__).with_name("bench.py")))
run = IMPLEMENTATION["run"]


def event(tokens):
    return b"data: " + json.dumps({
        "meta_info": {"completion_tokens": len(tokens), "prompt_tokens": 8},
        "output_ids": tokens,
    }).encode()


class BenchSSETest(unittest.TestCase):
    def simulate(self, events, times):
        with patch("urllib.request.urlopen", return_value=nullcontext(events)), \
             patch("time.monotonic_ns", side_effect=times):
            return run("http://127.0.0.1:18000", 1, 8, 4)

    def test_coalesced_first_event_counts_only_timed_tokens(self):
        result = self.simulate([event([1, 2]), event([1, 2, 3, 4]), b"data: [DONE]"],
                               [0, 2_000_000, 5_000_000, 6_000_000])
        self.assertEqual(result["first_stream_tokens"], 2)
        self.assertEqual(result["timed_decode_tokens"], 2)
        self.assertEqual((result["first_token_ns"], result["last_token_ns"]), (2_000_000, 5_000_000))
        self.assertAlmostEqual(result["tpot_ms"], 1.5)
        self.assertAlmostEqual(result["decode_tokens_per_s"], 2 / 0.003)

    def test_first_event_with_all_tokens_cannot_measure_decode_interval(self):
        with self.assertRaisesRegex(ValueError, "No observable Decode interval"):
            self.simulate([event([1, 2, 3, 4]), b"data: [DONE]"], [0, 2_000_000, 5_000_000])
