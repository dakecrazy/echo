# Echo

**A per-user persona/style encoder that sits between a frontend chat and an LLM.**

Echo is not another chatbot. It is a small, focused encoding layer that answers one question:

> *Given this user's profile (personality, profession, depth of thought, preferences) and the
> current question, how should the assistant reply?*

It encodes the user's "soul profile" — a slow-evolving snapshot of how that person thinks,
feels, and communicates — into a structured style signal that modulates how the upstream LLM
responds. The same LLM can then feel different for different people without per-user heavyweight
model swaps.

## Why

- **Static system prompts don't scale.** A single prompt template forces every user into one
  voice, or requires brittle per-user prompts that are hard to audit and drift easily.
- **Fine-tuning per user doesn't scale either.** Full fine-tuning per user means 3GB+ models
  per person and training that is unstable with hundreds of samples.
- **The style signal is the shared bottleneck.** What a user wants from a reply is largely
  independent of what the LLM knows. Encode it once, inject it narrowly.

Echo sits in the narrow gap: it is cheaper than retraining a full model and gives every user a
persistent, versioned, inspectable "soul profile" without rewriting the underlying model.

## Architecture (current draft)

```
Frontend chat
     │
     ▼
  ┌──────────────┐
  │   Proxy      │  ← thin HTTP proxy (FastAPI)
  │   Layer      │
  └──────┬───────┘
         │
         ▼
  ┌──────────────┐     ┌───────────────────┐
  │   Encoder    │────▶│  Style Signal     │
  │ (per-user    │     │ (structured JSON:  │
  │  LoRA,       │     │  depth, formality, │
  │  bge-small)  │     │  technical, tone)  │
  └──────────────┘     └─────────┬─────────┘
         │                       │
         │                       ▼
         │               ┌──────────────┐
         │               │  System      │
         │               │  Prompt      │
         │               │  Prefix      │
         │               │  Injection   │
         │               └──────┬───────┘
         │                      │
         └──────────────────────┘
                               │
                               ▼
                       Upstream LLM URL
                               │
                               ▼
                          Reply
```

### Components

| Component | Responsibility |
|-----------|----------------|
| **Proxy Layer** | HTTP request/response wrapper. Translates frontend requests into upstream LLM calls with style-modulating prompt injection. Local-first; no user profile data leaves the proxy. |
| **Encoder** | Encodes `(profile, question) → style signal`. Structured output (depth, formality, technical density, tone), not a black-box embedding. |
| **Storage** | Per-user soul profile with versioning, timestamps, and confidence. Kept local; exportable; erasable. |
| **Feedback Loop** | Logs `(profile, question, style, user_feedback, machine_score)` per turn. Drives periodic retraining / version bumps. |

## Design principles

1. **Per-user, not shared.** Each user has their own soul profile. The base encoder is shared;
   the per-user LoRA adapter is what carries the "this is me" signal.
2. **Structured output.** The style signal is interpretable — you can read it, diff it, and
   debug why a reply came out as it did.
3. **Local-first.** Profiles and logs never leave the machine. The upstream model receives only
   a short style directive, never the raw profile.
4. **Slow-evolving.** The soul profile is not updated every turn. Updates are incremental
   (per N turns), periodic (weekly/monthly), or human-confirmed.
5. **Low-stakes first.** MVP is a narrow, inspectable system. It does not try to be a chatbot or
   a persona simulator. It is a routing and modulation layer.

## What this is not

- Not a chatbot. Echo is a layer, not an assistant.
- Not a full fine-tuning pipeline. LoRA/adapter-scale, not full-model retraining.
- Not a "soul simulator". The soul profile is a style and interaction-preference model, not a
  person. Do not anthropomorphize it.
- Not a privacy layer. It is designed to be local-first, but it does not itself enforce
  privacy — that is the proxy's job.

## Status

Early. MVP is not shipped. The architecture is documented here; the encoder, storage, and proxy
are under design and to be implemented incrementally.

## License

MIT

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — problem statement, key decisions, data model, style signal contract, training cadence, failure modes, open questions.
- [`docs/data-formats.md`](docs/data-formats.md) — JSON contracts for the soul profile, style signal, turn log, feedback events, and storage layout.
