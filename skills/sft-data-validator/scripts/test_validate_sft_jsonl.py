#!/usr/bin/env python3
"""Unit tests for the minimal SFT JSONL validator."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_sft_jsonl as val  # noqa: E402


class ValidateSftJsonlTests(unittest.TestCase):
    def test_basic_structure_valid_and_invalid(self) -> None:
        good = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ]
        }
        self.assertIsNone(val.validate_record(good))
        self.assertEqual(val.validate_record(["not", "a", "dict"]), "record_not_json_object")
        self.assertEqual(val.validate_record({"text": "no messages"}), "missing_or_empty_messages")
        self.assertEqual(val.validate_record({"messages": []}), "missing_or_empty_messages")
        self.assertEqual(val.validate_record({"messages": ["bad"]}), "message_not_json_object")
        self.assertEqual(val.validate_record({"messages": [{"content": "x"}]}), "message_missing_role")
        self.assertEqual(val.validate_record({"messages": [{"role": "user"}]}), "message_missing_content")

    def test_json_only_mode_accepts_arbitrary_json_objects(self) -> None:
        self.assertIsNone(val.validate_record({"prompt": "hi", "response": "ok"}, json_only=True))
        self.assertEqual(val.validate_record("plain string", json_only=True), "record_not_json_object")

    def test_custom_validator_hook(self) -> None:
        example_rules = Path(__file__).resolve().parent / "custom_rules.example.py"
        custom_fn = val.load_custom_validator(example_rules)

        good = {
            "messages": [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": "A"},
            ]
        }
        self.assertIsNone(val.validate_record(good, custom_fn=custom_fn))

        no_assistant = {"messages": [{"role": "user", "content": "Q"}]}
        self.assertEqual(
            val.validate_record(no_assistant, custom_fn=custom_fn),
            "missing_nonempty_assistant_turn",
        )

    def test_cli_pass_blocked_and_custom_validator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_file = root / "good.jsonl"
            good_file.write_text(
                json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]})
                + "\n",
                encoding="utf-8",
            )
            out_pass = root / "out_pass"
            rc = val.main(["--input", str(good_file), "--output-dir", str(out_pass)])
            self.assertEqual(rc, 0)
            rec = json.loads((out_pass / "validation_record.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["verdict"], "pass")
            self.assertEqual(rec["summary"]["valid_rows"], 1)

            bad_file = root / "bad.jsonl"
            bad_file.write_text(
                "{not valid json\n" + json.dumps({"messages": []}) + "\n",
                encoding="utf-8",
            )
            out_fail = root / "out_fail"
            rc_bad = val.main(["--input", str(bad_file), "--output-dir", str(out_fail)])
            self.assertEqual(rc_bad, 1)
            rec_bad = json.loads((out_fail / "validation_record.json").read_text(encoding="utf-8"))
            self.assertEqual(rec_bad["verdict"], "blocked")
            self.assertEqual(rec_bad["summary"]["invalid_rows"], 2)
            self.assertEqual(rec_bad["summary"]["invalid_json_rows"], 1)
            self.assertTrue((out_fail / "rejected" / "bad.rejected.jsonl").is_file())

            # Custom validator can enforce extra rules on top of minimal check.
            user_only = root / "user_only.jsonl"
            user_only.write_text(
                json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n",
                encoding="utf-8",
            )
            example_rules = Path(__file__).resolve().parent / "custom_rules.example.py"
            out_custom = root / "out_custom"
            rc_custom = val.main(
                [
                    "--input",
                    str(user_only),
                    "--custom-validator",
                    str(example_rules),
                    "--output-dir",
                    str(out_custom),
                ]
            )
            self.assertEqual(rc_custom, 1)
            rec_custom = json.loads((out_custom / "validation_record.json").read_text(encoding="utf-8"))
            self.assertEqual(
                rec_custom["files"][0]["reason_counts"],
                {"missing_nonempty_assistant_turn": 1},
            )


if __name__ == "__main__":
    unittest.main()
