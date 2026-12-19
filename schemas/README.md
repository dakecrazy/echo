# Echo Schema Guide

> **Status (2026-12-19)**：单用户定稿后，本目录是**原多用户设计的历史契约**，与实现的关系：
>
> | File | 状态 |
> |------|------|
> | `soul-profile.schema.json` | 部分实现——`~/.echo/profile.json` 已落地 declared/observed/κ/version，无 `user_id`（文件系统即身份），无 style_decision（M4） |
> | `style-signal.schema.json` | 未实现（M4，且净增益≈0 即挂账） |
> | `turn-log.schema.json` | **被取代**——实现为 `~/.echo/events.jsonl`（哈希链，唯一真源）+ `turns.jsonl`（投影） |
> | `feedback-event.schema.json` | **被取代**——实现为事件类型 `feedback` / `outcome`（见 MoM 数据契约） |
>
> 实现层的契约以 echo 包内代码与 README 为准；本目录仅存档。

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
