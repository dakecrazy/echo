import json
import os
import tempfile
import unittest

from echo.events import EventLog
from echo.redact import redact


class RedactTests(unittest.TestCase):
    def test_patterns(self):
        s = "key sk-abcdefghij12345 here, api_key=abcd1234efgh, hash 0123456789abcdef0123456789abcdef, Authorization: Bearer abcdefghijklmnop"
        out, counts = redact(s)
        self.assertNotIn("sk-abcdefghij12345", out)
        self.assertNotIn("abcd1234efgh", out)
        self.assertNotIn("0123456789abcdef0123456789abcdef", out)
        self.assertNotIn("abcdefghijklmnop", out)
        self.assertEqual(counts, {"kv_secret": 1, "openai_key": 1, "bearer": 1, "hex_key": 1})
        self.assertIn("api_key=[REDACTED:kv_secret]", out)

    def test_clean_text_untouched(self):
        out, counts = redact("什么是 contextual bandit")
        self.assertEqual(out, "什么是 contextual bandit")
        self.assertEqual(counts, {})


class EventLogTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "events.jsonl")

    def test_append_and_verify(self):
        log = EventLog(self.path)
        log.append("request_received", "t1", {"question": "q"})
        log.append("answer_emitted", "t1", {"route": "REASON"})
        ok, bad, n = EventLog(self.path).verify()
        self.assertTrue(ok)
        self.assertIsNone(bad)
        self.assertEqual(n, 2)
        evs = list(log.iter())
        self.assertEqual(evs[0]["seq"], 1)
        self.assertEqual(evs[0]["prev_hash"], "GENESIS")
        self.assertEqual(evs[1]["prev_hash"], evs[0]["hash"])

    def test_tamper_detected(self):
        log = EventLog(self.path)
        log.append("request_received", "t1", {"question": "q"})
        log.append("answer_emitted", "t1", {"route": "REASON"})
        with open(self.path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        ev = json.loads(lines[1])
        ev["payload"]["route"] = "HYBRID"
        lines[1] = json.dumps(ev, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        ok, bad, _ = EventLog(self.path).verify()
        self.assertFalse(ok)
        self.assertEqual(bad, 2)

    def test_unknown_type_rejected(self):
        log = EventLog(self.path)
        with self.assertRaises(ValueError):
            log.append("nope", "t1", {})


if __name__ == "__main__":
    unittest.main()
