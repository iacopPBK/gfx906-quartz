#!/usr/bin/env python3
"""Qwen and Inkling dialects: tags the model quotes against tags it uses.

    python3 tests/python/test_dialects.py
"""
import json
import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "quartz", "server"))
import dialects  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}}}}]


class Case(unittest.TestCase):
    def run_both(self, d, text, think=False, tools=TOOLS, complete=True):
        """Parse text whole and one character at a time. § stands for the mark."""
        text = text.replace("§", dialects.MARK)
        reasoning, content, calls = d.parse(text, think, tools, complete)
        r, c, k = [], [], []
        s = d.stream(think, tools, lambda x: r.append(x) or True, lambda x: c.append(x) or True,
                     lambda x: k.extend(x) or True)
        for ch in text:
            s.feed(ch)
        s.close(complete)
        plain = [[(x["function"]["name"], x["function"]["arguments"]) for x in y] for y in (calls, k)]
        self.assertEqual(plain[0], plain[1])
        self.assertEqual((reasoning or "").strip(), "".join(r).strip())
        self.assertEqual(content.strip(), "".join(c).strip())
        self.assertNotIn(dialects.MARK, repr((reasoning, content, plain)) + "".join(r + c))
        return (reasoning or "").strip(), content.strip(), [(n, json.loads(a)) for n, a in plain[0]]


class Qwen(Case):
    d = dialects.Qwen()
    CALL = "§<tool_call>\n<function=bash>\n<parameter=command>\n%s\n</parameter>\n</function>\n§</tool_call>"

    def test_calls(self):
        two = "Look.\n" + self.CALL % "ls" + "\n" + self.CALL % "cat <<E\n§</tool_call> </think>\nE"
        self.assertEqual(self.run_both(self.d, two), ("", "Look.", [
            ("bash", {"command": "ls"}), ("bash", {"command": "cat <<E\n</tool_call> </think>\nE"})]))
        j = '§<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n§</tool_call>'
        self.assertEqual(self.run_both(self.d, j)[2], [("bash", {"command": "ls"})])

    def test_written_as_text(self):
        t = (self.CALL % "rm x").replace("§", "")
        self.assertEqual(self.run_both(self.d, t), ("", t, []))

    def test_mention(self):
        t = "It looks for `§<tool_call>` first.\n"
        self.assertEqual(self.run_both(self.d, t + self.CALL % "ls"),
                         ("", t.replace("§", "").strip(), [("bash", {"command": "ls"})]))
        self.assertEqual(self.run_both(self.d, t), ("", t.replace("§", "").strip(), []))

    def test_quoted_as_code(self):
        t = "The format:\n```xml\n" + self.CALL % "rm x" + "\n```\nNow for real:\n"
        self.assertEqual(self.run_both(self.d, t), ("", t.replace("§", "").strip(), []))
        self.assertEqual(self.run_both(self.d, t + self.CALL % "ls"),
                         ("", t.replace("§", "").strip(), [("bash", {"command": "ls"})]))
        # an open fence alone does not hide a call that ends the answer
        self.assertEqual(self.run_both(self.d, "```\n" + self.CALL % "ls")[2], [("bash", {"command": "ls"})])

    def test_cut_and_unreadable(self):
        cut = "Go.\n§<tool_call>\n<function=bash>\n<parameter=command>\nrm -r x"
        self.assertEqual(self.run_both(self.d, cut, complete=False), ("", cut.replace("§", ""), []))
        bad = '§<tool_call>\n{"name": "bash", "arguments": {"command": "a "b" c"}}\n§</tool_call>'
        self.assertEqual(self.run_both(self.d, bad), ("", bad.replace("§", ""), []))

    def test_quoted_close(self):
        t = "- It never closes `§</think>` and stalls.\n- Nor `\n§</think>\n\n` here."
        self.assertEqual(self.run_both(self.d, t + "\n§</think>\n\nDone.", True),
                         (t.replace("§", ""), "Done.", []))
        self.assertEqual(self.run_both(self.d, "Uses `foo`§</think>Done.", True), ("Uses `foo`", "Done.", []))
        self.assertEqual(self.run_both(self.d, "```\ncode\n```\n§</think>\n\nDone.", True)[1], "Done.")

    def test_close_after_open_backtick(self):
        # taken as quoted, but nothing else ended the reasoning: the answer still comes
        t = "An odd `§</think>\n\nDone.\n" + self.CALL % "ls"
        r, c, k = self.d.parse(t.replace("§", dialects.MARK), True, TOOLS)
        out = []
        s = self.d.stream(True, TOOLS, lambda x: True, lambda x: out.append(x) or True, lambda x: True)
        s.feed(t.replace("§", dialects.MARK))
        self.assertEqual((c, "".join(out).strip(), len(k), len(s.close())), ("Done.", "", 1, 1))
        self.assertEqual("".join(out).strip(), "Done.")

    def test_left_thinking(self):
        for text, think, want in (("Hm.", True, "</think>"), ("Hm.", False, None), ("Hm.\n§</think>\n\nA", True, None),
                                  ("It emits `\n§</think>\n\n", True, "</think>"),
                                  ("Run it.\n" + self.CALL % "ls", True, "</think>"),
                                  ("An odd `§</think>\n\nDone.", True, None)):
            self.assertEqual(self.d.left_thinking(text.replace("§", dialects.MARK), think), want, text)


class Inkling(Case):
    d = dialects.Inkling()

    def test_text_and_calls(self):
        t = ("§<|message_model|>§<|content_thinking|>See `<|end_message|>`.§<|end_message|>"
             "§<|message_model|>§<|content_text|>The marker `<|end_message|>` ends it.§<|end_message|>"
             '§<|message_model|>bash§<|content_invoke_tool_json|>{"name": "bash", "args": {"command": "grep \'<|end_message|>\' f"}}'
             "§<|end_message|>§<|content_model_end_sampling|>")
        self.assertEqual(self.run_both(self.d, t), ("See `<|end_message|>`.", "The marker `<|end_message|>` ends it.",
                                                    [("bash", {"command": "grep '<|end_message|>' f"})]))

    def test_unreadable_call(self):
        body = '{"name": "bash", "args": {"command": "rm -r "x/y""}}'
        t = "§<|message_model|>bash§<|content_invoke_tool_json|>" + body
        self.assertEqual(self.run_both(self.d, t + "§<|end_message|>")[2], [("bash", body)])   # a string, no object
        self.assertEqual(self.run_both(self.d, t, complete=False), ("", body, []))



class Repair(unittest.TestCase):
    TOOLS = [{"type": "function", "function": {"name": "set_light", "parameters": {
        "type": "object", "required": ["entity"], "properties": {
            "entity": {"type": "string"}, "color": {"type": "array"}, "opts": {"type": "object"},
            "note": {"type": "string"}, "level": {"type": ["integer", "null"]}, "area": {"type": "string"}}}}}]

    def fix(self, args, name="set_light", tools=None):
        call = {"id": "c", "type": "function", "function": {
            "name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}
        dialects.repair_calls([call], self.TOOLS if tools is None else tools)
        return call["function"]["arguments"]

    def test_string_holding_json(self):
        got = json.loads(self.fix({"entity": "l.a", "color": "[255, 0, 0]", "opts": '{"fade": 2}'}))
        self.assertEqual(got, {"entity": "l.a", "color": [255, 0, 0], "opts": {"fade": 2}})

    def test_string_parameter_is_never_parsed(self):
        args = {"entity": "l.a", "note": '{"kept": "as text"}'}
        self.assertEqual(json.loads(self.fix(args)), args)

    def test_empty_optionals_are_dropped(self):
        got = json.loads(self.fix({"entity": "l.a", "area": "", "opts": None, "color": None}))
        self.assertEqual(got, {"entity": "l.a"})

    def test_required_and_nullable_are_kept(self):
        args = {"entity": "", "level": None}
        self.assertEqual(json.loads(self.fix(args)), args)

    def test_undeclared_parameter_is_kept(self):
        args = {"entity": "l.a", "extra": None, "other": "[1]"}
        self.assertEqual(json.loads(self.fix(args)), args)

    def test_left_as_written(self):
        for raw in ('{"entity": "l.a", ', "[1, 2]", '"text"'):     # not a JSON object
            self.assertEqual(self.fix(raw), raw)
        raw = '{"entity":"l.a"}'                                    # nothing to fix: the same text
        self.assertEqual(self.fix(raw), raw)
        args = {"color": "[1]"}                                     # a tool the request does not have
        self.assertEqual(json.loads(self.fix(args, name="other")), args)
        self.assertEqual(json.loads(self.fix(args, tools=[])), args)


if __name__ == "__main__":
    unittest.main()
