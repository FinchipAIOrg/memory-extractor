---
name: memory-extractor
description: Use when an agent needs to mine durable long-term memories out of a conversation or text, dedupe/consolidate near-duplicate memories without losing facts, or decide what to keep/compress/forget from a memory store -- fully offline. Modes extract, consolidate, forget. Never stores passwords, keys, or ID/card numbers. No network, no API keys.
---

# Memory Extractor

A self-contained, zero-dependency (Python standard library only) long-term-memory
utility for agent developers. It follows the open-source mem0 pipeline
(extract -> dedupe/update -> store) but adds the three things that pipeline
leaves implicit: an explicit value-scoring rubric, a mandatory evidence span
for every memory, and a documented decay/forget policy.

All input is passed INLINE, so the Skill runs completely offline: no network,
no API keys, no filesystem writes. It is also fully deterministic: the
reference instant `now` is read from the input, never from the wall clock, so
two runs on the same input are byte-identical.

It is a lexical, rule-based tool, not a language model: it is fast,
auditable, and reproducible, and every decision comes with a `reason`, but it
does not understand paraphrase the way an LLM does.

## Fixed Flow

When the user asks to mine memories from a conversation, merge/compress a
memory store, or decide what to forget, do not offer execution-mode choices.
Build one JSON input object and call `memory_extractor.py` from this Skill's
own directory (the example paths below are relative to it).

1. Pick the `mode`: `extract`, `consolidate`, or `forget`.
2. For `extract`: supply `messages` (array of `{role, content}`) OR `text`
   (a freeform string), never both. Optionally supply `existing_memories`
   (array of `{id?, text, type?}`) so the Skill can decide ADD / UPDATE /
   MERGE / SKIP against what is already stored.
3. For `consolidate` or `forget`: supply `memories` (array of `{id?, text,
   type?, salience?, created_at?, last_used_at?, use_count?, ttl_days?}`).
4. Set `now` (ISO-8601 date or datetime) to today's date whenever you know it.
   If omitted, `now` is the latest `created_at` / `last_used_at` in the input
   memories, and only when there is none the fixed `2026-01-01T00:00:00Z`.
   The output reports which one was used in `data.now_source`.
5. Call the runner and read the single JSON object it prints on stdout.
6. Surface every `conflict` / `conflicts` entry to the user: it means a stored
   value changed and someone should confirm which one is right.

## How to call memory_extractor.py

Pass a JSON file path, or pipe the JSON object on stdin:

```bash
python3 memory_extractor.py examples/extract.json
```

```bash
echo '{"mode":"forget","memories":[{"text":"Secrets must never be committed.","type":"constraint","salience":0.9}]}' | python3 memory_extractor.py
```

### Modes

- `extract` -- `{mode, messages|text, existing_memories?, memory_roles?, now?}`.
  Splits the input into sentence-level spans and SKIPs, in this order:
  turns whose `role` is not in `memory_roles` (default `["user"]`, so an
  assistant restating something never becomes a user memory); spans holding
  a secret or identity number (see Safety); ephemeral chatter (greetings,
  transient state, questions, too-short fragments); one-off events ("today I
  had noodles"). The rest is classified into
  `fact | preference | decision | constraint | identity | todo`, scored on a
  4-part salience rubric (specificity, durability, reuse likelihood, actor
  relevance) -- an explicit "remember that / remind me / 记住 / 提醒我" lifts the
  score to at least `0.50` -- and compared with `existing_memories`:
  - same statement with a different number (`100 req/s` vs `200 req/s`) ->
    `UPDATE` with a `conflict` object, never a silent duplicate SKIP;
  - similarity `>= 0.90` -> `SKIP` (already known);
  - salience below `0.35` -> `SKIP`;
  - same type, similarity in `[0.72, 0.90)` -> `UPDATE`;
  - same type, similarity in `[0.55, 0.72)` -> `MERGE`;
  - otherwise `ADD`.

  Returns `data.candidates` (each with `id`, `text`, `type`, `salience`,
  `salience_breakdown`, `evidence.quote`, `operation`, `reason`,
  `target_id?`, `conflict?`) and `data.summary` (including `conflicts` and
  `sensitive_blocked`).
- `consolidate` -- `{mode, memories}`. Greedily single-link clusters
  same-type memories whose filler-stripped text similarity is `>= 0.62`,
  but only if the merge does not drop a hard fact (a number, version,
  identifier, acronym, or proper noun) of any member -- otherwise the memory
  stays its own single-member cluster. Memories that state the same thing
  with different numbers are listed in `data.conflicts` for review. Returns
  `data.clusters` (`canonical`, `member_ids`, `compressed_from_chars`,
  `to_chars`), `data.memories_out`, `data.by_type`, `data.conflicts`, and
  `data.summary` (`in`, `out`, `chars_saved`, `compression_ratio`,
  `conflicts`, `sensitive_redacted`).
- `forget` -- `{mode, memories, now?}`. Scores every memory as
  `0.35*value + 0.35*recency + 0.30*frequency` (recency has a 45-day
  half-life, frequency saturates with `use_count`), raises the score to a
  sticky floor for `identity`/`constraint`/`decision`/`preference` types,
  and forces `DELETE` for a stored secret, a stale untouched `todo` (>30d),
  or an exceeded `ttl_days`. Returns `>= 0.55` as `KEEP`, `[0.30, 0.55)` as
  `COMPRESS` (with a `compressed_text`), and `< 0.30` as `DELETE`. Every
  memory gets an `action`, `score`, and a `reasons` list explaining the
  score. Returns `data.memories`, `data.summary` (`keep`, `compress`,
  `delete`, `bytes_reclaimed_estimate`), `data.now` and `data.now_source`.

## Safety

Passwords and passphrases, API keys and access tokens, private keys, SSNs,
national ID numbers, payment card numbers and bank account / IBAN numbers are
never stored. `extract` SKIPs the span with a `sensitive: ...` reason,
`consolidate` keeps such a memory out of every merge and redacts it,
`forget` forces `DELETE`. In all three modes the secret value is replaced by
`[REDACTED]` before anything is printed, so it never reaches the caller's
transcript either. Sentences that merely talk about a credential ("the
password is stored in Vault", "rotate the API key every 90 days") are kept.

## Success

On success the runner prints one JSON object and exits 0:

```text
result.ok == true
result.skill == "memory-extractor"
result.mode == <the requested mode>
result.data is present
```

Machine-checkable per mode:

```text
extract:      every candidate has evidence.quote and operation in {ADD,UPDATE,MERGE,SKIP}
consolidate:  sum(len(c.member_ids) for c in data.clusters) == summary.in
forget:       every input memory has exactly one action in {KEEP,COMPRESS,DELETE}
```

On any error the runner prints `{"ok": false, ..., "error": {"code",
"message"}}` and exits 1. It never prints a Python traceback. Error codes:
`BAD_INPUT`, `UNKNOWN_MODE`, `INTERNAL`.

## Languages

English and Chinese are both first-class. Sentence splitting honours the
full-width stops `。！？；`; the ephemeral screen, first-person / reuse cues,
time words, explicit-request cues and every one of the six type rules carry a
Chinese list alongside the English one; a Han character is weighed like an
English word, so a short Chinese statement (`我对花生过敏。`) is not dropped as a
fragment. Similarity on Chinese is computed over Han character bigrams rather
than whitespace tokens, so a Chinese store dedupes and clusters on the same
scale as an English one.

`tests/` checks ten English/Chinese sentence pairs and requires each pair to
get the same `type` and `operation`. Scores can still differ slightly between
languages, because some English signals (capitalised proper nouns) have no
Chinese equivalent.

## Determinism

There is no randomness anywhere, and wall-clock time is never read (see step 4
of the Fixed Flow for how `now` is chosen). Two runs on the same input produce
byte-identical output; `tests/` runs every file in `examples/` twice and
compares stdout.

## Tests

```bash
python3 -m unittest discover -s tests
```
