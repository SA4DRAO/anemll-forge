"""Muse server helpers that need no model: tool-call parsing and the sampling distribution."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import muse_server as M  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "opts": {"type": "object"}}}}}]


class ParseCalls(unittest.TestCase):
    def test_typed_arguments(self):
        t = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n'
             '<atem:parameter name="days">3</atem:parameter>\n<atem:parameter name="opts">{"metric": true}</atem:parameter>\n'
             '</atem:invoke>\n</atem:function_calls>')
        self.assertEqual(M.parse_calls(t, "get_weather", TOOLS),
                         [("get_weather", {"city": "Paris", "days": 3, "opts": {"metric": True}})])

    def test_multiline_string_and_escaped_name(self):
        t = '<atem:invoke name="ns.f&amp;g">\n<atem:parameter name="body">line 1\n"two"\n</atem:parameter>\n</atem:invoke>'
        self.assertEqual(M.parse_calls(t, "x", []), [("ns.f&g", {"body": 'line 1\n"two"\n'})])

    def test_no_block(self):
        self.assertEqual(M.parse_calls("just text", "get_weather", TOOLS), [])


class Dist(unittest.TestCase):
    def test_greedy_is_none(self):
        self.assertIsNone(M.dist(np.zeros(10), 0, 1, 0, 0, np.zeros(10), 0, [], None, frozenset()))

    def test_top_k_top_p_presence(self):
        row = np.log(np.array([0.5, 0.3, 0.1, 0.05, 0.05]))
        ids, p = M.dist(row, 1.0, 0.75, 3, 0.0, np.zeros(5), 0.0, [], None, frozenset())
        self.assertEqual(sorted(ids.tolist()), [0, 1])          # top_p 0.75 keeps the two most likely
        self.assertAlmostEqual(p.sum(), 1.0)
        seen = np.zeros(5)
        seen[0] = 1
        ids, p = M.dist(row, 1.0, 1.0, 5, 0.0, seen, 10.0, [], None, frozenset())
        self.assertNotEqual(int(ids[np.argmax(p)]), 0)          # a large presence penalty pushes token 0 down

    def test_min_p(self):
        row = np.log(np.array([0.6, 0.3, 0.05, 0.05]))
        ids, _ = M.dist(row, 1.0, 1.0, 4, 0.2, np.zeros(4), 0.0, [], None, frozenset())
        self.assertEqual(sorted(ids.tolist()), [0, 1])          # below 0.2 * 0.6 dropped


if __name__ == "__main__":
    unittest.main()
