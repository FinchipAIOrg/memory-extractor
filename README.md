# Memory Extractor Skill

A self-contained, offline, **zero-dependency** Skill for developers building
agents with long-term memory. It has three modes:

1. **extract** -- mine durable memory candidates out of a conversation or
   text, score their value, cite an evidence quote, and decide `ADD` /
   `UPDATE` / `MERGE` / `SKIP` against an existing memory store.
2. **consolidate** -- merge near-duplicate memories into one canonical
   statement and compress verbose ones, without ever dropping a hard fact.
3. **forget** -- apply a decay policy (recency, frequency, value, type
   floors, explicit TTL) and return `KEEP` / `COMPRESS` / `DELETE` per
   memory.

The design follows the open-source mem0 pipeline (extract -> dedupe/update ->
store) but adds the three things that pipeline leaves implicit: an explicit
value-scoring rubric, a mandatory evidence span for every memory, and a
documented decay/forget policy -- mem0's own well-known weak spot.

All conversation/memory input is supplied **inline** (`messages`/`text` for
extract, `memories` for consolidate/forget), so the Skill runs completely
offline: no network, no API keys, no filesystem writes.

It never stores a secret: passwords, API keys/tokens, private keys, SSNs,
national ID numbers, card and bank account numbers are SKIPped by extract,
redacted by consolidate and deleted by forget, and the value itself is
printed as `[REDACTED]`. Only the user's own turns become memories unless you
opt in to other roles with `memory_roles`.

## Install

No installation and no `pip` are needed -- the Skill uses only the Python
standard library (`argparse`, `datetime`, `difflib`, `hashlib`, `json`, `re`,
`sys`).

Just confirm you have Python 3.9 or newer:

```bash
python3 --version   # expect Python 3.9+
```

Then run `memory_extractor.py` from the Skill's directory; there is nothing
else to provision. To check the install:

```bash
python3 -m unittest discover -s tests
```

## Invocation

Pass a JSON file path, or pipe the JSON object on stdin:

```bash
python3 memory_extractor.py examples/extract.json
```

```bash
echo '{"mode":"forget","memories":[{"text":"Secrets must never be committed.","type":"constraint","salience":0.9}]}' | python3 memory_extractor.py
```

### Input shape

```jsonc
// extract  (provide messages OR text, never both; existing_memories/memory_roles/now optional)
{
  "mode": "extract",
  "now": "2026-03-14T09:00:00Z",
  "memory_roles": ["user"],
  "existing_memories": [{"id": "m_1", "text": "...", "type": "preference"}],
  "messages": [{"role": "user", "content": "..."}]
}

// consolidate
{"mode": "consolidate", "memories": [{"id": "m_1", "text": "...", "type": "fact", "salience": 0.7}]}

// forget  (now optional; salience/created_at/last_used_at/use_count/ttl_days all optional)
{
  "mode": "forget",
  "now": "2026-03-14T09:00:00Z",
  "memories": [
    {"id": "m_1", "text": "...", "type": "todo", "salience": 0.4, "created_at": "2025-12-01", "last_used_at": "2025-12-05", "use_count": 2}
  ]
}
```

## Success output example

Running `python3 memory_extractor.py examples/forget.json` prints a single
JSON object on stdout and exits `0`:

```json
{
  "ok": true,
  "skill": "memory-extractor",
  "version": "0.3.0",
  "mode": "forget",
  "data": {
    "memories": [
      {
        "id": "m_c1",
        "type": "constraint",
        "action": "KEEP",
        "score": 0.6,
        "reasons": [
          "value=0.900 (salience)",
          "recency=0.136 (285d since last_used_at, half-life 45d)",
          "frequency=0.000 (0 use(s))",
          "type floor: 'constraint' is sticky, score raised to 0.60",
          "score 0.600 >= 0.55 -> KEEP"
        ]
      }
    ],
    "summary": {"total": 8, "keep": 3, "compress": 2, "delete": 3, "bytes_reclaimed_estimate": 216},
    "now": "2026-03-14T09:00:00Z",
    "now_source": "input"
  }
}
```

The `extract` and `consolidate` modes follow the same envelope with a
mode-specific `data` object (`data.candidates`/`data.summary` for extract;
`data.clusters`/`data.memories_out`/`data.by_type`/`data.conflicts`/`data.summary`
for consolidate). When a new statement repeats a stored one with a different
number (`100 req/s` -> `200 req/s`), extract returns `UPDATE` with a
`conflict` object and consolidate lists the pair in `data.conflicts`.

## Determinism

There is no randomness anywhere, and wall-clock time is never read. The
reference instant comes from the input field `now`; when it is absent it is
the latest `created_at` / `last_used_at` in the input memories, and only when
there is none the fixed constant `2026-01-01T00:00:00Z`. `data.now_source`
says which was used. Pass `now` explicitly whenever you know today's date.
Two runs on the same input produce byte-identical output.

## Error handling

The whole program is wrapped so a Python traceback is never printed. On any
failure the Skill prints a structured envelope and exits `1`:

```json
{
  "ok": false,
  "skill": "memory-extractor",
  "version": "0.3.0",
  "error": {"code": "UNKNOWN_MODE", "message": "Unknown mode 'nope'. Expected one of: extract, consolidate, forget."}
}
```

Error codes:

- `BAD_INPUT` -- input is not valid JSON, is missing required fields, supplies
  both/neither of `messages`/`text`, or has an out-of-range field
  (`salience` outside `[0, 1]`, a negative `use_count`, etc.).
- `UNKNOWN_MODE` -- `mode` is not `extract`, `consolidate`, or `forget`.
- `INTERNAL` -- any unexpected failure (still returned as a clean envelope).

Success is `ok:true` + exit `0`; every error is `ok:false` + exit `1`.
