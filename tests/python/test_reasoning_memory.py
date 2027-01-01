#!/usr/bin/env python3
"""The server's reasoning memory (quartz_server.ReasoningMemory): reasoning a client drops
from the history is put back, found by tool-call id or by the answer's text and the message
it answered. No GPU, no library."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "quartz", "server"))
import quartz_server as q


class Memory(unittest.TestCase):
    def setUp(self):
        self.m = q.ReasoningMemory()
        self.m.on = True
        self.user = {"role": "user", "content": "What is 2 + 2?"}
        self.call = {"id": "call_abc", "type": "function", "function": {"name": "add", "arguments": "{}"}}

    def test_by_text(self):
        self.m.put([self.user], "Add them.", "4", [])
        sent = [self.user, {"role": "assistant", "content": " 4\n"}, {"role": "user", "content": "And 3 + 3?"}]
        out, n = self.m.restore(sent, {})
        self.assertEqual((n, out[1]["reasoning_content"]), (1, "Add them."))
        self.assertNotIn("reasoning_content", sent[1])           # the request is not changed

    def test_same_text_other_question(self):
        self.m.put([self.user], "Add them.", "4", [])
        out, n = self.m.restore([{"role": "user", "content": "2 * 2?"}, {"role": "assistant", "content": "4"}], {})
        self.assertEqual(n, 0)

    def test_by_call_id(self):
        self.m.put([self.user], "Use the tool.", None, [self.call])
        sent = [{"role": "user", "content": "rewritten by the client"},
                {"role": "assistant", "content": None, "tool_calls": [dict(self.call, function={"name": "add", "arguments": "{ }"})]},
                {"role": "tool", "tool_call_id": "call_abc", "content": "4"}]
        out, n = self.m.restore(sent, {})
        self.assertEqual((n, out[1]["reasoning_content"]), (1, "Use the tool."))

    def test_client_reasoning_wins(self):
        self.m.put([self.user], "Add them.", "4", [])
        for key in ("reasoning_content", "reasoning"):
            sent = [self.user, {"role": "assistant", "content": "4", key: "mine"}]
            out, n = self.m.restore(sent, {})
            self.assertEqual((n, out), (0, sent))

    def test_off(self):
        self.m.put([self.user], "Add them.", "4", [])
        sent = [self.user, {"role": "assistant", "content": "4"}]
        self.assertEqual(self.m.restore(sent, {"preserve_thinking": False})[1], 0)
        self.m.on = False
        self.assertEqual(self.m.restore(sent, {})[1], 0)

    def test_nothing_to_keep(self):
        self.m.put([self.user], "", "4", [])
        self.m.put([self.user], None, "4", [])
        self.assertEqual(self.m.restore([self.user, {"role": "assistant", "content": "4"}], {})[1], 0)

    def test_bounded(self):
        self.m.N = 4
        for i in range(10):
            self.m.put([self.user], "r%d" % i, "answer %d" % i, [])
        self.assertEqual(len(self.m.d), 4)
        self.assertEqual(self.m.restore([self.user, {"role": "assistant", "content": "answer 9"}], {})[1], 1)
        self.assertEqual(self.m.restore([self.user, {"role": "assistant", "content": "answer 0"}], {})[1], 0)


if __name__ == "__main__":
    unittest.main()
