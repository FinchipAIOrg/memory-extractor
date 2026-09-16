---
name: memory-extractor
description: Use when an agent needs to mine durable long-term memories out of a conversation or text, dedupe/consolidate near-duplicate memories without losing facts, or decide what to keep/compress/forget from a memory store -- fully offline. Modes extract, consolidate, forget. No network, no API keys.
---

# Memory Extractor

A self-contained, zero-dependency (Python standard library only) long-term-memory
utility for agent developers. It follows the open-source mem0 pipeline
(extract -> dedupe/update -> store) but adds the three things that pipeline
leaves implicit: an explicit value-scoring rubric, a mandatory evidence span
for every memory, and a documented decay/forget policy.

All input is passed INLINE, so the Skill runs completely offline: no network,
no API keys, no filesystem writes. It is also fully deterministic: the
reference instant `now` is read from the input (a fixed constant otherwise),
never from the wall clock, so two runs on the same input are byte-identical.

## Fixed Flow

When the user asks to mine memories from a conversation, merge/compress a
memory store, or decide what to forget, do not offer execution-mode choices.
Build one JSON input object and call `memory_extractor.py`.

1. Pick the `mode`: `extract`, `consolidate`, or `forget`.
2. For `extract`: supply `messages` (array of `{role, content}`) OR `text`
   (a freeform string), never both. Optionally supply `existing_memories`
   (array of `{id?, text, type?}`) so the Skill can decide ADD / UPDATE /
   MERGE / SKIP against what is already stored.
3. For `consolidate` or `forget`: supply `memories` (array of `{id?, text,
   type?, salience?, created_at?, last_used_at?, use_count?, ttl_days?}`).
4. Optionally set `now` (ISO-8601 date or datetime) for a deterministic
   reference instant; omit it to use the fixed default.
5. Call the runner and read the single JSON object it prints on stdout.

## How to call memory_extractor.py

Pass a JSON file path, or pipe the JSON object on stdin:

```bash
python3 memory_extractor.py examples/extract.json
```

```bash
echo '{"mode":"forget","memories":[{"text":"Secrets must never be committed.","type":"constraint","salience":0.9}]}' | python3 memory_extractor.py
```

### Modes

- `extract` -- `{mode, messages|text, existing_memories?, now?}`. Splits the
  input into sentence-level spans, SKIPs ephemeral chatter (greetings,
  transient state, questions, too-short fragments), classifies the rest into
  `fact | preference | decision | constraint | identity | todo`, scores a
  4-part salience rubric (specificity, durability, reuse likelihood, actor
  relevance), and against `existing_memories` decides `ADD` (new), `UPDATE`
  (refines an existing memory of the same type, similarity in
  `[0.72, 0.90)`), `MERGE` (related, similarity in `[0.55, 0.72)`), or `SKIP`
  (near-duplicate at `>= 0.90`, or salience below the `0.35` floor). Returns
  `data.candidates` (each with `id`, `text`, `type`, `salience`,
  `salience_breakdown`, `evidence.quote`, `operation`, `reason`,
  `target_id?`) and `data.summary`.
- `consolidate` -- `{mode, memories}`. Greedily single-link clusters
  same-type memories whose filler-stripped text similarity is `>= 0.62`,
  but only if the merge does not drop a hard fact (a number, version,
  identifier, acronym, or proper noun) of any member -- otherwise the memory
  stays its own single-member cluster. Returns `data.clusters` (`canonical`,
  `member_ids`, `compressed_from_chars`, `to_chars`), `data.memories_out`,
  `data.by_type`, and `data.summary` (`in`, `out`, `chars_saved`,
  `compression_ratio`).
- `forget` -- `{mode, memories, now?}`. Scores every memory as
  `0.35*value + 0.35*recency + 0.30*frequency` (recency has a 45-day
  half-life, frequency saturates with `use_count`), raises the score to a
  sticky floor for `identity`/`constraint`/`decision`/`preference` types,
  and forces `DELETE` for a stale untouched `todo` (>30d) or an exceeded
  `ttl_days`. Returns `>= 0.55` as `KEEP`, `[0.30, 0.55)` as `COMPRESS` (with
  a `compressed_text`), and `< 0.30` as `DELETE`. Every memory gets an
  `action`, `score`, and a `reasons` list explaining the score. Returns
  `data.memories` and `data.summary` (`keep`, `compress`, `delete`,
  `bytes_reclaimed_estimate`).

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
full-width stops `。！？；`, the ephemeral screen knows Chinese greetings and
transient state, every one of the six type rules carries a Chinese cue list
alongside its English one, and the filler tables that feed both `compress_text`
and the similarity comparison have a Chinese half (`老实说`, `其实`,
`基本上`, sentence-final `吧` / `这样`, ...). Similarity on Chinese is computed
over Han character bigrams rather than whitespace tokens, so a Chinese store
dedupes and clusters on the same scale as an English one.

The practical consequence: the same fact written in either language is given
the same `type`, lands in the same threshold band, and drives the same
`operation`. Mixed-language stores therefore behave predictably.

## Determinism

There is no randomness anywhere, and wall-clock time is never read. The
reference instant comes from the input field `now`; when it is absent it
falls back to the fixed constant `2026-01-01T00:00:00Z`. Two runs on the same
input therefore produce byte-identical output -- this is verified in
`examples/` by running each mode twice and diffing stdout.
