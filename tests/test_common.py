import json
import tempfile
import unittest
from pathlib import Path

from common import DEFAULT_MAX_LEN, clean_text, label_for, load_data, load_meta, parse_line, save_meta

DATA = Path(__file__).resolve().parent.parent / "train.ft.txt"


class CommonTests(unittest.TestCase):
    def test_clean_text(self):
        self.assertEqual(clean_text("  GREAT CD!!  Loved it :) "), "great cd loved it")

    def test_parse_line(self):
        self.assertEqual(parse_line("__label__2 Nice: works\n"), (1, "Nice: works"))
        self.assertEqual(parse_line("__label__1 Bad"), (0, "Bad"))
        self.assertIsNone(parse_line("   \n"))
        with self.assertRaises(ValueError):
            parse_line("__label__3 ???")

    def test_label_for(self):
        self.assertEqual(label_for(0.5), "Positive")
        self.assertEqual(label_for(0.49), "Negative")
        self.assertEqual(label_for(0.7, threshold=0.8), "Negative")

    def test_meta_round_trip_and_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "meta.json"
            self.assertEqual(load_meta(path)["max_len"], DEFAULT_MAX_LEN)
            save_meta(path, max_len=120, vocab_size=5000)
            self.assertEqual(json.loads(path.read_text())["max_len"], 120)
            self.assertEqual(load_meta(path)["vocab_size"], 5000)

    def test_load_bundled_data(self):
        texts, labels = load_data(DATA)
        self.assertEqual(len(texts), len(labels))
        self.assertGreater(len(texts), 1000)
        self.assertEqual(set(labels), {0, 1})


if __name__ == "__main__":
    unittest.main()
