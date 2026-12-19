# Echo Schema Guide

This directory holds JSON Schema (draft 2020-12) contracts for every data structure Echo writes
or reads. Implementations (proxy, encoder, storage) must validate against these schemas on the
write path.

## Files

| File | Contract |
|------|----------|
| `soul-profile.schema.json` | `Soul Profile` — per-user persistent state (`stable` / `flowing` / `memory`, versioned, confidence) |
| `style-signal.schema.json` | `Style Signal` — encoder output per request (`depth`, `formality`, `technical`, `tone`, `length`, `confidence`) |
| `turn-log.schema.json` | `Turn Log Entry` — one JSON object per line, JSONL, append-only |
| `feedback-event.schema.json` | `Feedback Event` — `(explicit | implicit | machine)` signals appended per turn |

## Conventions

- All documents are UTF-8 JSON.
- All timestamps are ISO 8601 UTC (`2026-12-19T07:00:00Z`).
- `user_id` is an opaque string. It must never contain a raw chat identity (Discord id, email).
- Raw question/answer text is never stored. Only summaries (<= 300 chars) or SHA-256 hashes.
- `style-signal.schema.json` is duplicated inline inside `soul-profile.schema.json` (`style_decision`)
  and `turn-log.schema.json` (`style_signal`) for self-containment — edit all three together.

## JSONL usage (turn log)

The turn log is stored as `~/.local/share/echo/logs/<user_id>.jsonl` — one JSON object per line.

```jsonl
{"user_id":"u_abc123","profile_version":3,"question_summary":"...","style_signal":{...},"timestamp":"2026-12-19T07:00:00Z"}
{"user_id":"u_abc123","profile_version":3,"question_summary":"...","style_signal":{...},"timestamp":"2026-12-19T07:05:00Z"}
```

- Append-only. Never rewrite existing lines.
- Each line validates against `turn-log.schema.json` independently.
- Read with a streaming JSONL reader (e.g., `jq -c . logs/u_abc123.jsonl`).

## Validation

Recommended write-time flow:

1. Build the document.
2. Validate against the corresponding schema (`ajv`, `jsonschema`, or `python-jsonschema`).
3. On validation failure, reject the write — do not silently repair.
4. On success, write atomically (temp file + rename) for profile files; append for JSONL.

Example with `jsonschema` (Python):

```python
import jsonschema
from jsonschema import validate

schema = json.load(open("schemas/turn-log.schema.json"))
validate(instance=turn_entry, schema=schema)
```
