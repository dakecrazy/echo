# Echo Architecture Design

This is the design document for the Echo encoder layer. It is deliberately kept at the "principles + contracts" level — not a full implementation spec — so it can be iterated before code is written.

---

## 1. Problem statement

A frontend chat app calls an LLM through a URL. Each user wants replies in a style that fits
them: their personality, profession, depth of thought, and preferences. Today this is usually
handled by either:

- a **static system prompt** that forces every user into one voice, or
- **per-user fine-tuned models** that are expensive, unstable, and overfit with small datasets, or
- **large repeated instructions** injected into the prompt, which inflates token cost and drifts
  out of sync with the user.

Echo introduces a small encoding layer that translates `(user profile, question) → style signal`,
which is injected narrowly into the upstream LLM's request — modulating tone, depth, and density
without rewriting the model.

## 2. Key decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Encoder type | Dedicated encoder (bge / E5 / MiniLM class), **not** a generative 1.xB model | The task is matching/classification, not generation. Generative models waste parameters on this. |
| Per-user mechanism | Shared base + per-user LoRA adapter | Per-user full fine-tuning is impractical with small per-user datasets. |
| Output type | Structured JSON (depth, formality, technical density, tone) | Interpretable and auditable. |
| Style injection | System prompt prefix injection (MVP) | Works with any LLM API; avoids requiring steering-vector support. |
| Storage | Local SQLite / file, per-user, versioned | Privacy is non-negotiable. No remote storage by default. |
| Feedback source | Mixed: explicit preference + implicit signals + machine-verifiable scoring | Not strictly "human judgment" — that does not scale. |

## 3. Data model

Each user has one **soul profile**, split into three layers:

```json
{
  "user_id": "...",
  "version": 3,
  "created_at": "...",
  "updated_at": "...",
  "layers": {
    "stable":  { "personality": "...", "profession": "...", "depth": 0.7 },
    "flowing": { "mood": "...", "current_topic": "...", "energy": 0.6 },
    "memory":  [ { "timestamp": "...", "question_summary": "...", "style_decision": {...}, "feedback": "good" } ]
  },
  "confidence": 0.82
}
```

- **stable** — slow-evolving, months-scale. Largely personality, profession, thinking depth.
- **flowing** — fast-evolving, turn-scale. Mood, current topic, energy. Does not persist beyond
  the current session window.
- **memory** — growing log of past turns, used for retraining and evaluation. Heaviest part of
  the storage; prune aggressively.

## 4. Style signal

The encoder output is a structured object:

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

It is then rendered as a short system-prompt prefix:

> "Reply to this user using depth 0.7, formality 0.4, technical 0.6, tone warm, medium length."

The upstream LLM receives this only in the prompt. The user profile itself is **never** sent.

## 5. Training and retraining

- **Base encoder**: bge-small / E5 / MiniLM class. Pretrained; not from scratch.
- **Per-user adapter**: LoRA. Trained on:
  - Explicit profile declarations from the user.
  - Implicit feedback (helpful / not helpful / did not continue).
  - Machine-verifiable signals (format compliance, task success).
- **Retraining cadence**:
  - Incremental: after every N turns (N configurable, default ~50).
  - Periodic full refresh: weekly/monthly, with time-decay on old data.
  - Human audit: quarterly, via a sample of past decisions.

## 6. What the encoder is not

- Not a chatbot.
- Not a full fine-tuning pipeline.
- Not a soul simulator. The profile is a style and interaction-preference model.
- Not a privacy boundary. Privacy is the proxy layer's job.

## 7. Failure modes to expect

- **Mis-classification**: encoder assigns wrong depth/formality. Mitigation: confidence score,
  fall back to a neutral/default style on low confidence.
- **Profile drift**: user's preferences change; stale profile causes persistent wrong style.
  Mitigation: time decay + periodic re-check.
- **Feedback bias**: implicit feedback (e.g., "user did not continue") does not mean "reply was
  wrong". Mitigation: use machine-verifiable signals as primary; human feedback as secondary.
- **Privacy leakage**: profile or raw chat data sent upstream. Mitigation: strict proxy-level
  separation; test for leakage.

## 8. Open questions

1. Is the style signal best injected as system prompt, or as a steering vector?
2. What does the full per-user feedback loop look like, if at all?
3. Do we want the encoder to be entirely local, or allowed to call an external endpoint?
4. How do we handle the "flowing" layer — in-memory only, or persisted per session?
