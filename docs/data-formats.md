# Echo Data Formats

This document defines the data structures Echo stores and passes between components. It is
the contract every implementation layer (proxy, encoder, storage, feedback loop) must honor.

All JSON documents are UTF-8. All timestamps are ISO 8601 UTC (`2026-12-19T07:00:00Z`).

---

## 1. Soul Profile (per user, persistent)

The persistent "soul profile" for one user. Stored in local SQLite/files. Versioned.

```json
{
  "user_id": "string (required, opaque, never the raw chat identity)",
  "version": 1,
  "created_at": "2026-12-19T07:00:00Z",
  "updated_at": "2026-12-19T07:00:00Z",
  "confidence": 0.82,
  "stable": {
    "personality": "string (short, human-readable summary)",
    "profession": "string (short, human-readable summary)",
    "depth": 0.7
  },
  "flowing": {
    "mood": "string (short, current session only)",
    "current_topic": "string (short, current session only)",
    "energy": 0.6
  },
  "memory": [
    {
      "timestamp": "2026-12-19T07:00:00Z",
      "question_summary": "string (<= 200 chars)",
      "style_decision": {
        "depth": 0.7,
        "formality": 0.4,
        "technical": 0.6,
        "tone": "warm",
        "length": "medium",
        "confidence": 0.85
      },
      "feedback": "good | neutral | bad | unknown",
      "machine_score": 0.9
    }
  ]
}
```

**Invariants**

- `user_id` is opaque. It must not contain raw chat identity (Discord user id, email).
  If a chat identity is needed for routing, keep it in the proxy layer, never in the profile.
- `version` increments on every persistent update. `stable`/`flowing`/`memory` are NOT
  independently versioned.
- `confidence` is the encoder's self-assessment of how well it knows this profile (0..1).
  Low confidence triggers fallback to the default style, not an amplified wrong style.

**Layer semantics**

| Layer | Lifetime | Updated by |
|-------|----------|-----------|
| `stable` | Weeks–months | Human confirmation or batch refresh |
| `flowing` | Current session | Live session context (in-memory only) |
| `memory` | Append-only log | Every turn |

**Pruning**

- Keep the full memory log for N days (configurable, default 30).
- After that: keep aggregate statistics only (count, average feedback, average machine_score),
  not the raw entries.

---

## 2. Style Signal (encoder output, per request)

Produced by the encoder. Injected into the upstream LLM's system prompt prefix.

```json
{
  "depth": 0.7,
  "formality": 0.4,
  "technical": 0.6,
  "tone": "warm",
  "length": "medium",
  "confidence": 0.85
}
```

**Fields**

| Field | Type | Range | Values / meaning |
|-------|------|-------|------------------|
| `depth` | number | 0..1 | How deep/rigorous the reply should be |
| `formality` | number | 0..1 | How formal/structured the reply should be |
| `technical` | number | 0..1 | How technically dense the reply should be |
| `tone` | string | enum | `warm`, `neutral`, `direct`, `playful`, `serious` |
| `length` | string | enum | `short`, `medium`, `long` |
| `confidence` | number | 0..1 | Encoder self-confidence |

**Rendering to prompt prefix**

```
Reply to this user using depth 0.7, formality 0.4, technical 0.6, tone warm,
medium length.
```

**Fallback**

If `confidence < 0.5`, inject the default style instead of the encoder output:

```
Reply to this user using depth 0.5, formality 0.5, technical 0.5, tone neutral,
medium length.
```

---

## 3. Turn Log (one entry per turn, append-only)

Every processed request writes one turn log entry. Stored with the soul profile or in a
separate per-user log file.

```json
{
  "user_id": "string",
  "profile_version": 3,
  "question_summary": "string (<= 300 chars, not the raw question)",
  "style_signal": {
    "depth": 0.7,
    "formality": 0.4,
    "technical": 0.6,
    "tone": "warm",
    "length": "medium",
    "confidence": 0.85
  },
  "injected_prompt_prefix": "string (the exact text sent upstream)",
  "feedback": "good | neutral | bad | unknown",
  "machine_score": 0.9,
  "latency_ms": 180,
  "timestamp": "2026-12-19T07:00:00Z"
}
```

**Invariants**

- Raw question text is **not** stored. Only a summary (or a hash) is stored.
- Raw reply text is **not** stored unless the user explicitly enables full capture.
- `feedback` and `machine_score` are nullable until the signal is available; they are never
  fabricated.

---

## 4. Feedback Events

A feedback signal is a lightweight appended event:

```json
{
  "user_id": "string",
  "timestamp": "2026-12-19T07:00:00Z",
  "type": "explicit | implicit | machine",
  "kind": "helpful | neutral | not_helpful | error_detected | task_verified",
  "source": "user | system | proxy",
  "turn_id": "string (reference to the turn log entry)",
  "value": 0.9
}
```

**Source semantics**

| Type | What it means |
|------|---------------|
| explicit | User-declared preference or rating (e.g., "this was bad") |
| implicit | Proxy-derived signal (e.g., user did not continue, user re-asked) |
| machine | System-verifiable signal (task passed, format compliant, reply matched expected schema) |

---

## 5. Storage layout (local)

```
~/.local/share/echo/
├── profiles/
│   └── <user_id>.json          # one soul profile per user
├── logs/
│   └── <user_id>.jsonl         # one turn log per user, append-only
└── snapshots/
    └── <user_id>.<version>.json # frozen profile snapshots
```

- Files are human-readable and git-friendly (no binary blobs).
- `logs/*.jsonl` is append-only; never rewrite existing lines.
- `profiles/*.json` is rewritten atomically on update (write to temp, rename).
- Snapshots are written on `version` bumps for auditability.

---

## 6. What is never stored

- Raw chat message text (question/answer), unless the user explicitly enables full-capture mode.
- API keys, tokens, or any secret.
- Any chat-platform user identifier (Discord id, email, etc.).
- Credentials used for proxy → LLM calls.
