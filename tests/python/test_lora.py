#!/usr/bin/env python3
"""LoRA adapters, the server's side: which adapter a request runs, and where a load may read.

    python3 tests/python/test_lora.py
"""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "quartz", "server"))
import quartz_server as q  # noqa: E402


class Eng:
    loras = {"style": {"id": 0, "name": "style", "path": "/a/style.gguf", "scale": 1.0},
             "terse": {"id": 3, "name": "terse", "path": "/a/terse.gguf", "scale": 0.5}}

    def lora_list(self):
        return sorted(self.loras.values(), key=lambda a: a["id"])


def handler(**args):
    h = q.Handler.__new__(q.Handler)
    h.eng = Eng()
    h.args = SimpleNamespace(**dict({"lora_default": None, "lora_dir": None}, **args))
    return h


class Pick(unittest.TestCase):
    def test_forms(self):
        h = handler()
        self.assertEqual(h._lora_pick("style"), (("style", 1.0), None))
        self.assertEqual(h._lora_pick({"name": "terse", "scale": 0.25}), (("terse", 0.25), None))
        self.assertEqual(h._lora_pick({"id": 3}), (("terse", 1.0), None))
        self.assertEqual(h._lora_pick([{"id": 0, "scale": 0.0}, {"id": 3, "scale": 0.5}]), (("terse", 0.5), None))
        for none in (None, [], "", [{"id": 0, "scale": 0}]):
            self.assertEqual(h._lora_pick(none), (None, None))

    def test_refused(self):
        h = handler()
        self.assertIn("one adapter per request", h._lora_pick(["style", "terse"])[1])
        self.assertIn("no adapter named", h._lora_pick("other")[1])
        self.assertIn("no adapter named", h._lora_pick({"id": 9})[1])
        with self.assertRaises(ValueError):
            h._lora_pick([7])

    def test_request(self):
        h = handler()
        self.assertIsNone(h._req_lora({"model": "quartz-x"}))
        self.assertEqual(h._req_lora({"model": "style"}), ("style", 1.0))            # an adapter's name as the model
        self.assertEqual(h._req_lora({"model": "style", "lora": "terse"}), ("terse", 1.0))   # the field wins
        self.assertIsNone(h._req_lora({"model": "style", "lora": []}))               # and can ask for the base
        with self.assertRaises(q.BadRequest):
            h._req_lora({"lora": "other"})
        h = handler(lora_default=("terse", 0.5))
        self.assertEqual(h._req_lora({"model": "quartz-x"}), ("terse", 0.5))
        self.assertEqual(h._req_lora({"model": "style"}), ("style", 1.0))


class Path(unittest.TestCase):
    def test_inside_the_directory_only(self):
        with self.assertRaises(ValueError):
            handler()._lora_path("a.gguf")                   # no --lora-dir: loading over HTTP is off
        with tempfile.TemporaryDirectory() as d:
            h = handler(lora_dir=d)
            real = os.path.realpath(d)
            self.assertEqual(h._lora_path("a.gguf"), os.path.join(real, "a.gguf"))
            self.assertEqual(h._lora_path(os.path.join(real, "sub", "a.gguf")), os.path.join(real, "sub", "a.gguf"))
            for bad in ("../a.gguf", "/etc/passwd", "sub/../../a.gguf"):
                with self.assertRaises(ValueError):
                    h._lora_path(bad)


if __name__ == "__main__":
    unittest.main()
