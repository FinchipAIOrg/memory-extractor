"""Regression tests for memory-extractor. Standard library only:

    python3 -m unittest discover -s tests
"""
import json
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNNER = ROOT / "memory_extractor.py"


def run(obj):
    proc = subprocess.run(
        [sys.executable, "-B", str(RUNNER)],
        input=json.dumps(obj, ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return proc.returncode, json.loads(proc.stdout), proc.stdout


def extract_one(text, role="user", **extra):
    obj = {"mode": "extract", "now": "2026-09-28", "messages": [{"role": role, "content": text}]}
    obj.update(extra)
    code, out, _ = run(obj)
    assert code == 0, out
    return out["data"]["candidates"][0]


class SensitiveDataTest(unittest.TestCase):
    SECRETS = [
        "My password for the prod database is Hunter2-Secret!",
        "My SSN is 123-45-6789.",
        "My card number is 4111 1111 1111 1111.",
        "Our API key is sk-live-9f8a7b6c5d4e3f2a1b0c.",
        "我的身份证号是110101199003071234。",
        "我的银行卡号是6222020200112233445。",
        "我的支付密码为886622",
    ]

    def test_secrets_are_never_stored_or_echoed(self):
        for text in self.SECRETS:
            with self.subTest(text=text):
                candidate = extract_one(text)
                self.assertEqual(candidate["operation"], "SKIP")
                self.assertTrue(candidate["reason"].startswith("sensitive:"))
                self.assertIn("[REDACTED]", candidate["text"])
                self.assertIn("[REDACTED]", candidate["evidence"]["quote"])

    def test_raw_secret_never_appears_in_stdout(self):
        _, _, stdout = run({"mode": "extract", "text": "My password for the prod database is Hunter2-Secret!"})
        self.assertNotIn("Hunter2", stdout)

    def test_ordinary_sentences_about_credentials_are_kept(self):
        for text in [
            "The password is stored in Vault.",
            "Rotate the API key every 90 days.",
            "The demo environment password rotates every sprint and is posted in the team channel.",
        ]:
            with self.subTest(text=text):
                self.assertNotEqual(extract_one(text)["reason"].split(":")[0], "sensitive")

    def test_forget_deletes_a_stored_secret(self):
        code, out, stdout = run({
            "mode": "forget",
            "now": "2026-09-28",
            "memories": [{"id": "m1", "type": "identity", "text": "My SSN is 123-45-6789.", "salience": 0.9}],
        })
        self.assertEqual(code, 0)
        self.assertEqual(out["data"]["memories"][0]["action"], "DELETE")
        self.assertNotIn("123-45-6789", stdout)

    def test_consolidate_redacts_a_stored_secret(self):
        code, out, stdout = run({
            "mode": "consolidate",
            "memories": [{"id": "m1", "text": "The prod database password is Hunter2-Secret!"}],
        })
        self.assertEqual(code, 0)
        self.assertNotIn("Hunter2", stdout)
        self.assertEqual(out["data"]["summary"]["sensitive_redacted"], 1)


class RoleTest(unittest.TestCase):
    def test_assistant_turns_are_not_user_memories(self):
        candidate = extract_one(
            "You told me earlier that your manager is Alice Chen and you hate Python.", role="assistant"
        )
        self.assertEqual(candidate["operation"], "SKIP")
        self.assertIn("not a memory source", candidate["reason"])

    def test_memory_roles_opt_in(self):
        candidate = extract_one(
            "The team decided to standardize on PostgreSQL 16.", role="assistant", memory_roles=["user", "assistant"]
        )
        self.assertEqual(candidate["operation"], "ADD")

    def test_bad_memory_roles(self):
        code, out, _ = run({"mode": "extract", "text": "x y z w", "memory_roles": "user"})
        self.assertEqual(code, 1)
        self.assertEqual(out["error"]["code"], "BAD_INPUT")


class LanguageParityTest(unittest.TestCase):
    PAIRS = [
        ("I am allergic to peanuts.", "我对花生过敏。"),
        ("I live in Hangzhou.", "我住在杭州。"),
        ("I'm a vegetarian.", "我是素食者。"),
        ("I prefer concise answers.", "我喜欢简洁的回答。"),
        ("Never upload customer data to the public cloud.", "不要把客户数据上传到公共云。"),
        ("We decided to use PostgreSQL 16 for new services.", "我们决定新服务统一用PostgreSQL 16。"),
        ("I need to renew the TLS certificate before Friday.", "我周五之前要续签TLS证书。"),
        ("The staging API rate limit is 100 req/s.", "预发环境的API限流是每秒100次。"),
        ("My timezone is UTC+8.", "我所在时区是UTC+8。"),
        ("I always write commit messages in English.", "我总是用英文写提交信息。"),
    ]

    def test_same_fact_same_type_and_operation(self):
        for english, chinese in self.PAIRS:
            with self.subTest(english=english):
                a, b = extract_one(english), extract_one(chinese)
                self.assertEqual((a["operation"], a["type"]), (b["operation"], b["type"]))
                self.assertEqual(a["operation"], "ADD")


class ExtractBehaviourTest(unittest.TestCase):
    def test_explicit_request_is_kept(self):
        candidate = extract_one("Remind me to call the bank tomorrow.")
        self.assertEqual(candidate["operation"], "ADD")
        self.assertEqual(candidate["type"], "todo")
        self.assertGreaterEqual(candidate["salience"], 0.5)

    def test_one_off_event_is_skipped(self):
        for text in ["Today I had noodles for lunch.", "昨天中午我吃了面条。"]:
            with self.subTest(text=text):
                candidate = extract_one(text)
                self.assertEqual(candidate["operation"], "SKIP")
                self.assertIn("one-off event", candidate["reason"])

    def test_changed_value_is_a_conflict_not_a_duplicate(self):
        code, out, _ = run({
            "mode": "extract",
            "now": "2026-09-28",
            "existing_memories": [{"id": "m_rate", "type": "fact", "text": "The staging API rate limit is 100 req/s."}],
            "messages": [{"role": "user", "content": "The staging API rate limit is 200 req/s."}],
        })
        self.assertEqual(code, 0)
        candidate = out["data"]["candidates"][0]
        self.assertEqual(candidate["operation"], "UPDATE")
        self.assertEqual(candidate["conflict"], {"with": "m_rate", "differing_values": ["100", "200"]})


class ConsolidateTest(unittest.TestCase):
    def test_contradicting_memories_are_flagged(self):
        code, out, _ = run({
            "mode": "consolidate",
            "memories": [
                {"id": "a", "type": "fact", "text": "The staging API rate limit is 100 req/s."},
                {"id": "b", "type": "fact", "text": "The staging API rate limit is 200 req/s."},
            ],
        })
        self.assertEqual(code, 0)
        self.assertEqual(out["data"]["summary"]["out"], 2)
        self.assertEqual(out["data"]["conflicts"][0]["memory_ids"], ["a", "b"])

    def test_member_counts_add_up(self):
        _, out, _ = run(json.loads((ROOT / "examples" / "consolidate.json").read_text(encoding="utf-8")))
        data = out["data"]
        self.assertEqual(sum(len(c["member_ids"]) for c in data["clusters"]), data["summary"]["in"])


class NowTest(unittest.TestCase):
    def test_now_defaults_to_latest_timestamp(self):
        code, out, _ = run({
            "mode": "forget",
            "memories": [
                {"id": "t", "type": "todo", "text": "Update the runbook.", "created_at": "2026-06-01"},
                {"id": "f", "type": "fact", "text": "The staging API rate limit is 100 req/s.", "created_at": "2026-09-20"},
            ],
        })
        self.assertEqual(code, 0)
        self.assertEqual(out["data"]["now"], "2026-09-20")
        self.assertEqual(out["data"]["now_source"], "latest_timestamp")
        self.assertEqual(out["data"]["memories"][0]["action"], "DELETE")  # 111-day-old todo

    def test_timestamp_after_now_is_reported(self):
        _, out, _ = run({
            "mode": "forget",
            "now": "2026-01-01",
            "memories": [{"id": "f", "text": "The staging API rate limit is 100 req/s.", "created_at": "2026-09-20"}],
        })
        self.assertTrue(any("after now" in r for r in out["data"]["memories"][0]["reasons"]))


class EnvelopeTest(unittest.TestCase):
    def test_examples_are_deterministic(self):
        for name in ("extract", "consolidate", "forget"):
            with self.subTest(example=name):
                obj = json.loads((ROOT / "examples" / f"{name}.json").read_text(encoding="utf-8"))
                code1, _, first = run(obj)
                code2, _, second = run(obj)
                self.assertEqual((code1, code2), (0, 0))
                self.assertEqual(first, second)

    def test_errors_are_envelopes(self):
        for obj, code_name in [
            ({}, "BAD_INPUT"),
            ({"mode": "nope"}, "UNKNOWN_MODE"),
            ({"mode": "forget", "memories": [{"text": "x", "salience": 2}]}, "BAD_INPUT"),
        ]:
            with self.subTest(obj=obj):
                code, out, stdout = run(obj)
                self.assertEqual(code, 1)
                self.assertFalse(out["ok"])
                self.assertEqual(out["error"]["code"], code_name)
                self.assertNotIn("Traceback", stdout)


if __name__ == "__main__":
    unittest.main()
