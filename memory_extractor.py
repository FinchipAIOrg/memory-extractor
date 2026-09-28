#!/usr/bin/env python3
"""
memory-extractor

A self-contained, offline, zero-dependency long-term-memory utility for agent
developers. Accepts a single JSON object on stdin (or as a file argument) and
dispatches on its `mode` field:

- extract:     mine durable memory candidates out of a conversation / text,
               score their value, cite an evidence quote, and decide
               ADD / UPDATE / MERGE / SKIP against the existing memory store
- consolidate: merge near-duplicate memories into one canonical statement and
               compress verbose ones without dropping any hard fact
- forget:      apply a decay policy (recency, frequency, value, type floors,
               explicit TTL) and return KEEP / COMPRESS / DELETE per memory

The design follows the open-source mem0 pipeline (extract -> dedupe/update ->
store) but adds the three things that pipeline leaves implicit: an explicit
value-scoring rubric, a mandatory evidence span for every memory, and a
documented decay/forget policy.

All input is supplied INLINE, so the Skill never touches the network and needs
no API keys. Python standard library only.

Safety
------
Credentials and identity numbers (passwords, API keys / tokens, private keys,
SSNs, national ID numbers, payment card and bank account numbers) are never
stored: extract SKIPs such spans, forget forces DELETE, consolidate redacts
them, and the secret value itself is replaced with [REDACTED] everywhere it
would otherwise be echoed back. In `messages` input only the user's own turns
become memories; assistant / system / tool turns are SKIPped unless the caller
opts in with `memory_roles`.

Determinism
-----------
There is no randomness anywhere, and wall-clock time is NEVER read. The
reference instant comes from the input field `now`; when it is absent it is
the latest timestamp found in the input memories, and only when there is none
does it fall back to the fixed constant DEFAULT_NOW. Two runs on the same input
therefore produce byte-identical output.

Output envelope (deterministic):
  success -> {"ok": true,  "skill": ..., "version": ..., "mode": ..., "data": {...}}
  error   -> {"ok": false, "skill": ..., "version": ..., "error": {"code": ..., "message": ...}}
"""
from __future__ import annotations

import argparse
import datetime
import difflib
import hashlib
import json
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SKILL_NAME = "memory-extractor"
SKILL_VERSION = "0.3.0"

VALID_MODES = ("extract", "consolidate", "forget")
VALID_TYPES = ("fact", "preference", "decision", "constraint", "identity", "todo")

# Fixed reference instant. Used whenever the caller does not supply `now`, so
# that runs are reproducible. Deliberately NOT datetime.now().
DEFAULT_NOW = "2026-01-01T00:00:00Z"

# --- Tunable, documented thresholds ---------------------------------------
DUPLICATE_THRESHOLD = 0.90   # >= this vs. an existing memory  -> SKIP (already known)
UPDATE_THRESHOLD = 0.72      # [UPDATE, DUPLICATE)             -> UPDATE the existing memory
MERGE_THRESHOLD = 0.55       # [MERGE, UPDATE)                 -> MERGE into the existing memory
SALIENCE_FLOOR = 0.35        # below this a candidate is not worth storing -> SKIP
CLUSTER_THRESHOLD = 0.62     # consolidate: single-link clustering similarity
RECENCY_HALF_LIFE_DAYS = 45  # forget: recency score is 0.5 at this age
FREQUENCY_K = 3.0            # forget: use_count saturation constant
KEEP_THRESHOLD = 0.55        # forget: score >= this -> KEEP
COMPRESS_THRESHOLD = 0.30    # forget: score in [this, KEEP) -> COMPRESS, below -> DELETE
TODO_STALE_DAYS = 30         # forget: an untouched todo older than this expires
EXPLICIT_SALIENCE = 0.50     # extract: "remember that / remind me" lifts salience to at least this
CONFLICT_THRESHOLD = 0.85    # same statement once numbers are masked, but different numbers -> conflict
DEFAULT_MEMORY_ROLES = ("user",)  # extract: message roles whose turns may become memories

# Salience rubric weights (must sum to 1.0).
W_SPECIFICITY = 0.25
W_DURABILITY = 0.35
W_REUSE = 0.25
W_ACTOR = 0.15


class MemoryError_(Exception):
    """Raised for user-facing errors. `code` becomes the error envelope code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Text normalization helpers
# ---------------------------------------------------------------------------

STOPWORDS = {
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "but", "by",
    "can", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "him", "his", "i", "if", "in", "into", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "she", "so", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "to",
    "us", "was", "we", "were", "what", "when", "which", "who", "will", "with",
    "would", "you", "your",
}

# Compression is strictly SUBTRACTIVE plus a small set of shorter synonyms for
# multi-word connectives. No pattern can introduce a claim that the source did
# not make, which is what keeps "never invent a fact" true by construction.

# Wordier connectives rewritten to a shorter equivalent.
REWRITE_PATTERNS: Sequence[Tuple[str, str]] = (
    (r"\bin order to\b", "to"),
    (r"\bdue to the fact that\b", "because"),
    (r"\bat this point in time\b", "now"),
    (r"\bthe vast majority of\b", "most"),
    (r"\ba large number of\b", "many"),
    (r"\b(?:is|are) able to\b", "can"),
    (r"\b(i|we) would like to\b", r"\1 want to"),
)

# Parenthetical hedges. Matched together with any flanking commas so that
# removing them does not strand punctuation ("we are, to be honest, going" ->
# "we are going").
PARENTHETICAL_FILLERS: Sequence[str] = (
    r"i think",
    r"i believe",
    r"in my opinion",
    r"to be honest",
    r"you know",
    r"pretty much",
    r"more or less",
    r"basically",
    r"actually",
    r"obviously",
    r"literally",
    r"honestly",
    r"of course",
)

# Intensifiers and vague qualifiers, removed in place.
INLINE_FILLERS: Sequence[str] = (
    r"kind of",
    r"sort of",
    r"just",
    r"really",
    r"very",
    r"quite",
    r"simply",
)

LEADING_FILLER_RE = re.compile(
    r"^(?:so|well|ok|okay|um|uh|btw|by the way|also|anyway|right|yeah|and|but)\b[,\s]*",
    re.IGNORECASE,
)

# Chinese has no inter-word spaces, so the \b-anchored tables above never fire
# on it. These mirror them: hedges that carry no fact, removed together with a
# touching full-width comma. Nothing that changes meaning (必须 / 不能 / 只能 /
# a number / a version) appears here -- removal stays subtractive, and
# compress_text still refuses any rewrite that drops a hard fact.
CJK_PARENTHETICAL_FILLERS: Sequence[str] = (
    "老实说", "说实话", "坦白说", "坦白讲", "说白了", "我觉得", "我个人觉得",
    "在我看来", "就我所知", "总的来说", "总体来说", "怎么说呢", "可以说",
)

CJK_INLINE_FILLERS: Sequence[str] = (
    "其实", "基本上", "大概", "差不多", "算是", "稍微", "真的", "确实",
    "绝对", "某种程度上", "反正",
)

# Sentence-final softeners: only stripped when they sit against a full stop.
CJK_TRAILING_FILLERS: Sequence[str] = ("这样", "吧", "啊", "呢", "嘛")

CJK_LEADING_FILLER_RE = re.compile(
    r"^(?:那么|嗯|呃|对了|反正|总之|老实说|说实话|坦白说|其实|基本上)[，、,\s]*"
)


def _cjk_filler_variants(phrase: str) -> List[Tuple[str, str]]:
    """Same comma-safe ordering as _filler_variants, for full-width commas."""
    return [
        (rf"[，,]\s*{phrase}\s*[，,]", "，"),
        (rf"[，,]\s*{phrase}", ""),
        (rf"{phrase}\s*[，,]", ""),
        (rf"{phrase}", ""),
    ]

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+/#-]*")


def _filler_variants(phrase: str) -> List[Tuple[str, str]]:
    """Ordered (pattern, replacement) pairs that remove one parenthetical
    filler phrase together with any comma touching it.

    Order matters. The two-sided case MUST be tried before either one-sided
    case: otherwise a one-sided rule fires first and strands the other
    comma, e.g. "we are, to be honest, going" would collapse to the
    one-sided rule's "we are, going" (orphan comma) instead of the correct
    "we are going".
    """
    return [
        (rf",\s*{phrase}\s*,\s*", " "),   # "X, PHRASE, Y" -> "X Y"
        (rf",\s*{phrase}\b", ""),          # "X, PHRASE"    -> "X"
        (rf"\b{phrase}\s*,\s*", ""),       # "PHRASE, Y"    -> "Y" (incl. sentence start)
        (rf"\b{phrase}\b", " "),           # bare "PHRASE"  -> " "
    ]


# Flat, ordered list of (pattern, replacement) pairs applied by strip_fillers
# / compress_text: first the connective rewrites, then every parenthetical
# filler's four comma-safe variants, then the bare inline fillers.
FILLER_PATTERNS: List[Tuple[str, str]] = list(REWRITE_PATTERNS)
for _phrase in PARENTHETICAL_FILLERS:
    FILLER_PATTERNS.extend(_filler_variants(_phrase))
for _phrase in INLINE_FILLERS:
    FILLER_PATTERNS.append((rf"\b{_phrase}\b", " "))
for _phrase in CJK_PARENTHETICAL_FILLERS:
    FILLER_PATTERNS.extend(_cjk_filler_variants(_phrase))
for _phrase in CJK_INLINE_FILLERS:
    FILLER_PATTERNS.append((rf"{_phrase}", ""))
for _phrase in CJK_TRAILING_FILLERS:
    FILLER_PATTERNS.append((rf"{_phrase}(?=[。！？]|$)", ""))


def collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_fillers(text: str) -> str:
    """Subtractive-only filler removal for INTERNAL comparisons.

    Runs the same phrase list as compress_text, but skips the hard-fact
    guard and the display-oriented capitalization / terminal-punctuation
    step, because callers only ever tokenize the result. This is what
    normalized_text() uses, so that similarity() -- and therefore both the
    extract-mode dedupe and the consolidate-mode clustering -- compares
    filler-stripped text: two spans that differ only by "I think",
    "honestly", "kind of", etc. must be seen as near-duplicates, not as
    unrelated statements.
    """
    working = LEADING_FILLER_RE.sub("", text)
    working = CJK_LEADING_FILLER_RE.sub("", working)
    for pattern, replacement in FILLER_PATTERNS:
        working = re.sub(pattern, replacement, working, flags=re.IGNORECASE)
    working = re.sub(r"\s+([,.;:!?])", r"\1", working)
    working = re.sub(r"([,;:])\s*([,.;:])", r"\2", working)
    working = re.sub(r"[，、]{2,}", "，", working)
    working = re.sub(r"[，、]\s*([。！？])", r"\1", working)
    working = re.sub(r"^[，、。；：\s]+", "", working)
    working = collapse_ws(working)
    working = re.sub(r"^[,;:\s]+", "", working)
    working = re.sub(r"[,;:\s]+$", "", working)
    return working


def content_tokens(text: str) -> List[str]:
    """Lowercased alphanumeric tokens with stopwords removed."""
    return [
        t
        for t in re.findall(
            r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", text.lower()
        )
        if t not in STOPWORDS
    ]


def normalized_text(text: str) -> str:
    """Filler-stripped, stopword-stripped, lowercased token string.

    This is the text every similarity() comparison actually runs on, which
    is what lets near-duplicate memories that only differ by conversational
    filler ("I think", "honestly", "kind of", ...) cluster together.
    """
    return " ".join(content_tokens(strip_fillers(text)))


def hard_facts(text: str) -> Set[str]:
    """Tokens that carry irreducible factual content.

    Numbers, versioned/identifier-shaped tokens, acronyms, CamelCase names and
    mid-sentence proper nouns. The compressor and the consolidator both refuse
    any rewrite that would drop one of these, which is how "never lose a fact"
    is enforced mechanically rather than by good intentions.
    """
    facts: Set[str] = set()
    tokens = WORD_RE.findall(text)
    for index, token in enumerate(tokens):
        # WORD_RE allows an internal '.' (so "3.9" / "app.py" stay one token),
        # which also means a sentence-ending period with no preceding space
        # sticks to the last word ("service." / "MySQL."). Strip exactly that
        # trailing '.' before classifying, otherwise ordinary final words of
        # two near-identical sentences ("...service." vs "...services.")
        # would be misclassified as two DIFFERENT hard facts purely because
        # of punctuation, which then blocks consolidate from ever merging
        # them.
        token = token.rstrip(".")
        if not token:
            continue
        if any(ch.isdigit() for ch in token):
            facts.add(token.lower())
        elif token.isupper() and len(token) >= 2:
            facts.add(token.lower())
        elif re.search(r"[_./#+-]", token):
            facts.add(token.lower())
        elif re.match(r"^[A-Z][a-z]+[A-Z]", token):
            facts.add(token.lower())
        elif index > 0 and token[0].isupper():
            facts.add(token.lower())
    return facts


def similarity(a: str, b: str) -> float:
    """Blend of a sequence ratio and a token-overlap (Jaccard) ratio.

    difflib alone over-rewards shared word order; Jaccard alone ignores it.
    The 0.6 / 0.4 blend is what every threshold in this Skill is calibrated on.
    """
    na, nb = normalized_text(a), normalized_text(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    seq = difflib.SequenceMatcher(None, na, nb).ratio()
    sa, sb = set(tokenize(na)), set(tokenize(nb))
    jaccard = len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0
    return round(0.6 * seq + 0.4 * jaccard, 4)


CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def tokenize(text: str) -> List[str]:
    """Whitespace words for alphabetic scripts, character bigrams for CJK.

    CJK writes without spaces, so `str.split()` collapses a whole Chinese
    sentence into one token and every Jaccard comparison returns 0 or 1.
    Bigrams restore graded overlap without needing a segmentation dictionary.
    """
    tokens = [t for t in text.split() if not CJK_RE.search(t)]
    han = CJK_RE.findall(text)
    tokens.extend(a + b for a, b in zip(han, han[1:]))
    if len(han) == 1:
        tokens.append(han[0])
    return tokens


def compress_text(text: str) -> str:
    """Strip conversational filler while provably preserving every hard fact.

    Delegates the actual phrase removal to strip_fillers() (single source of
    truth for the comma-safe filler patterns) and adds the two things a
    displayed memory needs that a pure comparison string does not: a guard
    that refuses any rewrite dropping a hard fact, and sentence-style
    capitalization / terminal punctuation.
    """
    original = collapse_ws(text)
    working = strip_fillers(original)

    if not working:
        return original
    if not hard_facts(original).issubset(hard_facts(working)):
        return original

    if not CJK_RE.match(working[0]):
        working = working[0].upper() + working[1:]
    if working[-1] not in ".!?\u3002\uff01\uff1f":
        working += "\u3002" if CJK_RE.search(working) else "."
    return working


def canonical_statement(text: str) -> str:
    """One-sentence, de-fillered restatement of the source span.

    Purely subtractive plus capitalization/punctuation: no word that is not in
    the source is ever introduced, so a memory can never assert more than its
    evidence quote does.
    """
    return compress_text(text)


def memory_id(text: str) -> str:
    digest = hashlib.sha1(normalized_text(text).encode("utf-8")).hexdigest()
    return "m_" + digest[:10]


# ---------------------------------------------------------------------------
# Sensitive data (never stored, never echoed back)
# ---------------------------------------------------------------------------

REDACTED = "[REDACTED]"

# Shapes that are a secret no matter what surrounds them.
SECRET_TOKEN_PATTERNS: Sequence[Tuple[str, str]] = (
    ("private_key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"),
    ("api_key", r"\b(?:sk|pk|rk)-(?:[A-Za-z]+-)?[A-Za-z0-9_-]{16,}"),
    ("api_key", r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    ("api_key", r"\bAKIA[0-9A-Z]{16}\b"),
    ("api_key", r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    ("api_key", r"\bAIza[0-9A-Za-z_-]{35}"),
    ("api_key", r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    ("ssn", r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    ("national_id", r"(?<![\dA-Za-z])\d{6}(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?![\dA-Za-z])"),
    ("iban", r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b"),
)

# "<credential word> is/:/= <value>" -- the value is what gets redacted.
CREDENTIAL_ASSIGN_RE = re.compile(
    r"(?P<label>\b(?:password|passwd|pwd|passcode|passphrase|pin|api[ _-]?key|"
    r"access[ _-]?key|secret(?:[ _-]?key)?|auth[ _-]?token|access[ _-]?token|token)\b"
    r"|密码|口令|密钥|支付密码|验证码|令牌)"
    r"(?P<gap>[^:=：\n。]{0,40}?)"
    r"(?P<sep>\s*(?:\bis\b|\bwas\b|[:=：]|是|为)\s*)"
    r"(?P<value>[^\s，。,;；、]+)",
    re.IGNORECASE,
)

# Words that follow "password is ..." in ordinary, non-secret sentences
# ("the password is stored in Vault", "the token is required").
_NON_SECRET_VALUE_RE = re.compile(r"^(?:[a-z]+(?:ed|ing)|[a-z]{1,3})$")

ACCOUNT_CONTEXT_RE = re.compile(
    r"card(?: number)?|credit card|debit card|account(?: number)?|routing number|"
    r"卡号|银行卡|信用卡|储蓄卡|账号|账户",
    re.IGNORECASE,
)
DIGIT_RUN_RE = re.compile(r"(?<![\d.])\d(?:[ -]?\d){11,18}(?!\d)(?!\.\d)")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for index, ch in enumerate(reversed(digits)):
        value = int(ch)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def redact_sensitive(text: str) -> Tuple[str, List[str]]:
    """Replace every secret / identity number in `text` with [REDACTED].

    Returns the redacted text and the sorted list of what was found (empty
    when the text is clean). Detection is deliberately shape-based and
    deterministic; it errs towards redacting.
    """
    kinds: Set[str] = set()
    working = text
    for kind, pattern in SECRET_TOKEN_PATTERNS:
        working, count = re.subn(pattern, REDACTED, working)
        if count:
            kinds.add(kind)

    def _assign(match: "re.Match[str]") -> str:
        value = match.group("value").rstrip(".!?")
        if value == REDACTED or not value:
            return match.group(0)
        if value.isalpha() and value.islower() and (
            value in STOPWORDS or _NON_SECRET_VALUE_RE.match(value)
        ):
            return match.group(0)
        if not re.search(r"[A-Za-z0-9]", value):
            # "密码是必须定期更换的" describes a policy; a real secret is ASCII.
            return match.group(0)
        if value.isdigit() and len(value) < 4:
            # "the PIN is 4 digits" states a length, not a PIN.
            return match.group(0)
        gap = match.group("gap")
        if gap.strip() and not re.match(r"\s+(?:for|of|to|on|at|in)\b", gap, re.IGNORECASE):
            # "password for the prod database is X" names a credential;
            # "secret sauce is good docs" does not.
            return match.group(0)
        kinds.add("credential")
        tail = match.group("value")[len(value):]
        return match.group("label") + match.group("gap") + match.group("sep") + REDACTED + tail

    working = CREDENTIAL_ASSIGN_RE.sub(_assign, working)

    has_account_context = bool(ACCOUNT_CONTEXT_RE.search(working))

    def _digits(match: "re.Match[str]") -> str:
        digits = re.sub(r"\D", "", match.group(0))
        separated = digits != match.group(0)
        looks_like_date = bool(re.match(r"(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])", digits))
        looks_like_card = (
            (len(digits) in (15, 16) or (separated and 13 <= len(digits) <= 19))
            and digits[0] in "23456"
            and not looks_like_date
            and _luhn_ok(digits)
        )
        if looks_like_card or has_account_context:
            kinds.add("card_or_account_number")
            return REDACTED
        return match.group(0)

    working = DIGIT_RUN_RE.sub(_digits, working)
    return working, sorted(kinds)


# ---------------------------------------------------------------------------
# Date handling (deterministic, `now` never comes from the wall clock)
# ---------------------------------------------------------------------------

def parse_iso(value: Any, field: str) -> datetime.datetime:
    """Parse 'YYYY-MM-DD' or an ISO-8601 datetime (optional 'Z') to naive UTC."""
    if not isinstance(value, str) or not value.strip():
        raise MemoryError_("BAD_INPUT", f"'{field}' must be an ISO-8601 date or datetime string.")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.datetime.strptime(text, "%Y-%m-%d")
        except ValueError:
            raise MemoryError_(
                "BAD_INPUT",
                f"'{field}' is not a valid ISO-8601 date/datetime: {value!r}.",
            )
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return parsed


def resolve_now(obj: Dict[str, Any]) -> Tuple[datetime.datetime, str, str]:
    """Reference instant and where it came from.

    1. `now` from the input                                  -> "input"
    2. else the latest created_at / last_used_at in `memories` -> "latest_timestamp"
    3. else the fixed DEFAULT_NOW                              -> "default"

    Step 2 keeps a store whose timestamps are all later than DEFAULT_NOW from
    being scored as brand new, without ever reading the wall clock.
    """
    raw = obj.get("now")
    if raw is not None:
        return parse_iso(raw, "now"), str(raw), "input"
    latest: Optional[datetime.datetime] = None
    latest_raw = ""
    memories = obj.get("memories")
    if isinstance(memories, list):
        for index, item in enumerate(memories):
            if not isinstance(item, dict):
                continue
            for field in ("created_at", "last_used_at"):
                value = item.get(field)
                if not value:
                    continue
                parsed = parse_iso(value, f"memories[{index}].{field}")
                if latest is None or parsed > latest:
                    latest, latest_raw = parsed, str(value)
    if latest is not None:
        return latest, latest_raw, "latest_timestamp"
    return parse_iso(DEFAULT_NOW, "now"), DEFAULT_NOW, "default"


def days_between(later: datetime.datetime, earlier: datetime.datetime) -> float:
    return (later - earlier).total_seconds() / 86400.0


# ---------------------------------------------------------------------------
# Mode: extract
# ---------------------------------------------------------------------------

# Ephemeral chatter never becomes a memory. Ordered, documented rules.
GREETING_RE = re.compile(
    r"^(?:hi|hey|hello|yo|hiya|good (?:morning|afternoon|evening|night)|thanks|"
    r"thank you|thx|ty|cheers|ok|okay|k|sure|cool|nice|great|awesome|perfect|"
    r"got it|sounds good|sgtm|makes sense|no problem|np|yep|yes|yeah|nope|no|"
    r"bye|goodbye|see ya|later|lol|haha|hmm|welcome)\b"
    r"|^(?:\u4f60\u597d|\u60a8\u597d|\u65e9\u4e0a\u597d|\u665a\u4e0a\u597d|\u8c22\u8c22|\u591a\u8c22|\u597d\u7684|\u597d\u5427|\u660e\u767d\u4e86|\u6536\u5230|\u4e86\u89e3|\u6ca1\u95ee\u9898|\u884c|\u55ef|\u554a|\u518d\u89c1|\u8f9b\u82e6\u4e86|\u4e0d\u5ba2\u6c14)",
    re.IGNORECASE,
)

TRANSIENT_RE = re.compile(
    r"\b(?:brb|be right back|one sec|one moment|hold on|hang on|give me a "
    r"(?:sec|minute)|on it|will do|standby|stand by|let me (?:check|look|see|try)|"
    r"looking into it|grabbing (?:coffee|lunch)|heading out|back in a bit|"
    r"i'?m on a call|at lunch|running (?:it|that|the tests) now|deploying now|"
    r"still (?:running|building|waiting))\b"
    r"|(?:\u7a0d\u7b49|\u7b49\u4e00\u4e0b|\u9a6c\u4e0a\u56de\u6765|\u6211\u770b\u4e00\u4e0b|\u6b63\u5728\u8dd1|\u6b63\u5728\u6784\u5efa|\u5728\u5f00\u4f1a|\u9a6c\u4e0a\u5c31\u597d|\u5148\u8fd9\u6837)",
    re.IGNORECASE,
)

TEMPORAL_HEDGE_RE = re.compile(
    r"\b(?:today|tonight|tomorrow|yesterday|right now|currently|for now|"
    r"temporarily|at the moment|this (?:week|sprint|morning|afternoon)|"
    r"for the time being)\b"
    r"|(?:今天|今晚|明天|昨天|现在|目前|暂时|这周|本周|这个月|本月|今早|昨晚|眼下)",
    re.IGNORECASE,
)

# A one-off event ("today I had noodles") is a diary line, not a memory.
EPISODIC_RE = re.compile(
    r"\b(?:today|tonight|yesterday|this morning|this afternoon|this evening|"
    r"last night|just now)\b"
    r"|(?:今天|今晚|昨天|今早|昨晚|刚才|刚刚|中午)",
    re.IGNORECASE,
)

# The user explicitly asks for something to be remembered. Honoured even when
# the rubric alone would score the span under the floor.
EXPLICIT_REQUEST_RE = re.compile(
    r"\b(?:remember (?:that|to)|please remember|remind me|don'?t forget|"
    r"do not forget|note that|keep in mind|make a note)\b"
    r"|(?:记住|记得|提醒我|别忘了|不要忘了|帮我记)",
    re.IGNORECASE,
)

FIRST_PERSON_RE = re.compile(
    r"\b(?:i|i'?m|i'?ve|i'?ll|i'?d|me|my|mine|we|we'?re|we'?ve|we'?ll|our|us|the team)\b"
    r"|(?:我|咱们|本人|团队)",
    re.IGNORECASE,
)
SECOND_PERSON_RE = re.compile(r"\b(?:you|you'?re|your|yours)\b|(?:你|您)", re.IGNORECASE)

REUSE_CUE_RE = re.compile(
    r"\b(?:use|uses|using|prefer|prefers|always|never|standard|convention|"
    r"config|configuration|deploy|deployment|test|tests|testing|branch|commit|"
    r"format|formatting|lint|linter|style|review|database|db|api|timezone|"
    r"naming|indent|framework|library|tool|tooling|workflow|policy|rule|must|"
    r"requirement|stack|endpoint|migration|schema|runbook|pipeline|ci|cd|"
    r"secret|secrets|auth|version)\b"
    r"|(?:使用|用|偏好|总是|从不|规范|约定|配置|部署|测试|分支|提交|格式|审查|"
    r"数据库|接口|时区|命名|缩进|框架|工具|流程|规则|必须|要求|技术栈|迁移|版本|权限)",
    re.IGNORECASE,
)

# Type classification. Evaluated top-to-bottom; the FIRST match wins, so the
# order encodes precedence: an explicit decision outranks the constraint
# wording it may contain, a constraint outranks a preference, and so on.
TYPE_RULES: Sequence[Tuple[str, str]] = (
    (
        # A sentence that opens on a deadline is a dated action item. Checked
        # first so that "next week we must move X" is a todo, not a constraint.
        "todo",
        r"^(?:next week|next month|next quarter|next sprint|tomorrow|this week|"
        r"by (?:mon|tues|wednes|thurs|fri|satur|sun)day|by the (?:release|demo|deadline)|"
        r"before (?:mon|tues|wednes|thurs|fri|satur|sun)day|end of (?:week|month|quarter))\b"
        r"|^(?:下周|下个月|下月|下季度|明天|后天|本周|这周|月底|季度末|周末)",
    ),
    (
        "decision",
        r"\b(?:we (?:decided|chose|picked|selected|settled on|agreed)|"
        r"i (?:decided|chose|picked)|decision:|we'?re going with|"
        r"we (?:will|'ll) (?:use|go with|adopt|move to)|"
        r"let'?s (?:use|go with|standardi[sz]e)|going with|"
        r"standardi[sz]e[sd]? on|switching to|migrat(?:ing|ed) to)\b"
        r"|(?:决定|选定|选择了|敲定|改用|改成|切换到|迁移到|统一用|最终采用|定下来|拍板)",
    ),
    (
        "constraint",
        r"\b(?:must not|must never|must|cannot|can'?t|may not|is not allowed|"
        r"not allowed|forbidden|prohibited|required to|is required|we require|"
        r"never (?:commit|push|merge|store|log|use|connect|expose|share|deploy|"
        r"hardcode|bypass|disable|delete)|only (?:allowed|permitted)|"
        r"(?:is|are) forbidden|(?:is|are) not permitted|"
        r"no more than|at most|at least|hard requirement|compliance|policy "
        r"(?:is|requires))\b"
        r"|^never\b"
        r"|(?:绝对不能|不得|不允许|禁止|必须|一定要|不可以|不能提交|只能|要求必须|"
        r"不要|切勿|严禁|千万别|千万不要|永远不要|绝不|别把|不准)",
    ),
    (
        "preference",
        r"\b(?:i prefer|we prefer|prefers?|preferred|i like|we like|i hate|"
        r"i don'?t like|i'?d rather|i would rather|favou?rite|"
        r"i always|we always|i never|we never|always (?:use|run)|by default)\b"
        r"|(?:偏好|更喜欢|习惯于|一向用|总是用|更倾向|喜欢|讨厌|偏爱|爱用)",
    ),
    (
        "identity",
        r"\b(?:my name is|i'?m an? |i am an? |i'?m the |i am the |i work (?:at|on|with)|"
        r"i own|i'?m responsible for|i am responsible for|i lead|i maintain|i handle|"
        r"(?:our|my) team (?:is|owns|handles|runs|maintains|works on)|"
        r"i'?m based in|i am based in|my role|my timezone|"
        r"timezone is|i'?m on the|i report to|i live in|i'?m from|i am from|"
        r"allergic to)\b"
        r"|(?:我是|我们团队是|我在.{0,6}工作|我负责|我的职位|所在时区|我住在|我来自|过敏)",
    ),
    (
        "todo",
        r"\b(?:todo|to-?do|i need to|we need to|i should|we should|next step|"
        r"action item|remind me|follow ?up|i'?ll |we'?ll |ticket|backlog|"
        r"before (?:friday|monday|the release|the demo))\b"
        r"|(?:待办|需要做|下步|接下来要|记得|提醒我|别忘了|待完成|TODO|得先|抽空|尽快)"
        r"|(?:[^，。]{0,10}(?:之前|以前|前)要)",
    ),
)

DURABILITY_BASE = {
    "identity": 0.95,
    "constraint": 0.90,
    "decision": 0.85,
    "preference": 0.80,
    "fact": 0.60,
    "todo": 0.40,
}

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?<=[\u3002\uff01\uff1f\uff1b])\s*")


def split_sentences(text: str) -> List[str]:
    """Split on newlines first, then on sentence-terminating punctuation."""
    parts: List[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        for piece in SENTENCE_SPLIT_RE.split(line):
            piece = piece.strip()
            if piece:
                parts.append(piece)
    return parts


def classify_type(text: str) -> str:
    for type_name, pattern in TYPE_RULES:
        if re.search(pattern, text, re.IGNORECASE):
            return type_name
    return "fact"


def ephemeral_reason(text: str) -> Optional[str]:
    """Return a SKIP reason if the span is chatter rather than memory."""
    stripped = text.strip()
    if GREETING_RE.match(stripped):
        return "ephemeral: greeting / acknowledgement"
    if TRANSIENT_RE.search(stripped):
        return "ephemeral: transient state, not durable"
    if stripped.endswith(("?", "\uff1f")):
        return "ephemeral: a question, not an assertion to remember"
    # A Han character carries roughly as much as an English word, so a short
    # Chinese statement ("我对花生过敏") is weighed like its English twin
    # ("I am allergic to peanuts") instead of being dropped as a fragment.
    weight = len(re.findall(r"[A-Za-z0-9']+", stripped)) + 0.8 * len(CJK_RE.findall(stripped))
    if weight < 3:
        return "ephemeral: too short to be a durable memory"
    return None


def score_salience(text: str, type_name: str) -> Dict[str, float]:
    """Documented 4-part value rubric. Every sub-score is in [0, 1].

    specificity  concrete detail (numbers, versions, identifiers, proper nouns)
    durability   how long the statement stays true (type base, minus a penalty
                 for temporal hedges such as "right now" / "this week")
    reuse        how likely a future turn needs it (tooling/process vocabulary)
    actor        whose memory it is (first-person/team > second-person > other)
    """
    signals = 0
    tokens = WORD_RE.findall(text)
    if any(any(ch.isdigit() for ch in t) for t in tokens):
        signals += 1
    if re.search(r"\b\d+(?:\.\d+)+\b|\b\d+\s*(?:ms|s|kb|mb|gb|px|%|req/s|days?|hours?)\b", text, re.IGNORECASE):
        signals += 1
    if any(re.search(r"[_./#]", t) or (t.isupper() and len(t) >= 2) or re.match(r"^[A-Z][a-z]+[A-Z]", t) for t in tokens):
        signals += 1
    if any(index > 0 and t[0].isupper() for index, t in enumerate(tokens)):
        signals += 1
    if len(content_tokens(text)) >= 8:
        signals += 1
    specificity = min(signals, 4) / 4.0

    durability = DURABILITY_BASE[type_name]
    if TEMPORAL_HEDGE_RE.search(text):
        durability = max(0.05, durability - 0.25)

    reuse = 0.5
    if REUSE_CUE_RE.search(text):
        reuse += 0.20
    if type_name in ("preference", "constraint", "decision", "identity"):
        reuse += 0.15
    if type_name == "todo":
        reuse -= 0.20
    reuse = max(0.0, min(1.0, reuse))

    if FIRST_PERSON_RE.search(text):
        actor = 1.0
    elif SECOND_PERSON_RE.search(text):
        actor = 0.55
    else:
        actor = 0.40

    total = (
        W_SPECIFICITY * specificity
        + W_DURABILITY * durability
        + W_REUSE * reuse
        + W_ACTOR * actor
    )
    return {
        "specificity": round(specificity, 3),
        "durability": round(durability, 3),
        "reuse_likelihood": round(reuse, 3),
        "actor_relevance": round(actor, 3),
        "salience": round(total, 3),
    }


def normalize_existing(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = obj.get("existing_memories") or []
    if not isinstance(raw, list):
        raise MemoryError_("BAD_INPUT", "'existing_memories' must be a JSON array of objects.")
    out: List[Dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise MemoryError_("BAD_INPUT", f"'existing_memories[{index}]' must be a JSON object.")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise MemoryError_("BAD_INPUT", f"'existing_memories[{index}].text' must be a non-empty string.")
        out.append({
            "id": str(item.get("id") or memory_id(text)),
            "text": text.strip(),
            "type": item.get("type") if item.get("type") in VALID_TYPES else "fact",
        })
    return out


def collect_spans(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten `messages` or `text` into evidence spans."""
    has_messages = obj.get("messages") is not None
    has_text = obj.get("text") is not None
    if has_messages and has_text:
        raise MemoryError_("BAD_INPUT", "Provide either 'messages' or 'text', not both.")
    if not has_messages and not has_text:
        raise MemoryError_("BAD_INPUT", "Missing conversation input: provide 'messages' or 'text'.")

    spans: List[Dict[str, Any]] = []
    if has_messages:
        messages = obj["messages"]
        if not isinstance(messages, list):
            raise MemoryError_("BAD_INPUT", "'messages' must be a JSON array of objects.")
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise MemoryError_("BAD_INPUT", f"'messages[{index}]' must be a JSON object.")
            content = message.get("content")
            if content is None:
                continue
            if not isinstance(content, str):
                raise MemoryError_("BAD_INPUT", f"'messages[{index}].content' must be a string.")
            role = message.get("role", "user")
            for sentence in split_sentences(content):
                spans.append({"message_index": index, "role": str(role), "quote": sentence})
        return spans

    text = obj["text"]
    if not isinstance(text, str):
        raise MemoryError_("BAD_INPUT", "'text' must be a string.")
    for sentence in split_sentences(text):
        spans.append({"message_index": None, "role": None, "quote": sentence})
    return spans


def best_match(text: str, pool: Sequence[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], float]:
    best: Optional[Dict[str, Any]] = None
    best_score = 0.0
    for item in pool:
        score = similarity(text, item["text"])
        if score > best_score:
            best = item
            best_score = score
    return best, best_score


NUMBER_RE = re.compile(r"\d+(?:[.,:]\d+)*")


def numeric_facts(text: str) -> Set[str]:
    return {m.group(0) for m in NUMBER_RE.finditer(text)}


def conflict_between(a: str, b: str) -> Optional[List[str]]:
    """Differing numbers if `a` and `b` state the same thing with other values.

    "The staging limit is 100 req/s" vs "... 200 req/s" are near-identical to
    the similarity metric, which would otherwise SKIP the newer value as a
    duplicate (extract) or leave two contradicting memories side by side
    without a word (consolidate). Masking the numbers and comparing again
    tells "same statement, different value" apart from "different statement".
    """
    na, nb = numeric_facts(a), numeric_facts(b)
    if not na or not nb or na == nb:
        return None
    if similarity(NUMBER_RE.sub("0", a), NUMBER_RE.sub("0", b)) < CONFLICT_THRESHOLD:
        return None
    return sorted(na ^ nb)


def find_conflict(text: str, type_name: str, pool: Sequence[Dict[str, Any]]) -> Optional[Tuple[Dict[str, Any], List[str]]]:
    for item in pool:
        if item["type"] != type_name:
            continue
        differing = conflict_between(text, item["text"])
        if differing:
            return item, differing
    return None


def resolve_memory_roles(obj: Dict[str, Any]) -> Tuple[str, ...]:
    raw = obj.get("memory_roles")
    if raw is None:
        return DEFAULT_MEMORY_ROLES
    if not isinstance(raw, list) or not raw or not all(isinstance(r, str) and r.strip() for r in raw):
        raise MemoryError_("BAD_INPUT", "'memory_roles' must be a non-empty array of role names.")
    return tuple(r.strip().lower() for r in raw)


def skip_record(quote: str, evidence: Dict[str, Any], reason: str) -> Dict[str, Any]:
    return {
        "id": memory_id(quote),
        "text": collapse_ws(quote),
        "type": "fact",
        "salience": 0.0,
        "salience_breakdown": {},
        "evidence": evidence,
        "operation": "SKIP",
        "reason": reason,
    }


def mode_extract(obj: Dict[str, Any]) -> Dict[str, Any]:
    now_dt, now_raw, now_source = resolve_now(obj)
    existing = normalize_existing(obj)
    spans = collect_spans(obj)
    memory_roles = resolve_memory_roles(obj)

    candidates: List[Dict[str, Any]] = []

    pool: List[Dict[str, Any]] = list(existing)

    for span in spans:
        # Redact first: nothing below -- not even a SKIP record -- may echo a
        # secret back to the caller.
        quote, sensitive = redact_sensitive(span["quote"])
        evidence: Dict[str, Any] = {}
        if span["message_index"] is not None:
            evidence["message_index"] = span["message_index"]
        if span["role"]:
            evidence["role"] = span["role"]
        evidence["quote"] = quote if len(quote) <= 240 else quote[:237] + "..."

        role = (span["role"] or "").lower()
        if span["role"] is not None and role not in memory_roles:
            candidates.append(skip_record(
                quote, evidence,
                f"not a memory source: '{role}' turn (memory_roles = {', '.join(memory_roles)})",
            ))
            continue

        if sensitive:
            candidates.append(skip_record(
                quote, evidence,
                f"sensitive: {', '.join(sensitive)} -- secrets and identity numbers are never stored",
            ))
            continue

        skip_reason = ephemeral_reason(quote)
        if skip_reason:
            candidates.append(skip_record(quote, evidence, skip_reason))
            continue

        type_name = classify_type(quote)
        explicit = bool(EXPLICIT_REQUEST_RE.search(quote))
        if (
            type_name == "fact"
            and not explicit
            and EPISODIC_RE.search(quote)
            and not REUSE_CUE_RE.search(quote)
        ):
            candidates.append(skip_record(
                quote, evidence, "ephemeral: a one-off event, not a durable fact",
            ))
            continue

        text = canonical_statement(quote)
        scores = score_salience(quote, type_name)
        salience = scores.pop("salience")
        if explicit and salience < EXPLICIT_SALIENCE:
            salience = EXPLICIT_SALIENCE
            scores["explicit_request"] = True
        candidate_id = memory_id(text)

        match, score = best_match(text, pool)
        conflict = find_conflict(text, type_name, pool)

        if conflict is not None:
            other, differing = conflict
            operation, target, reason = (
                "UPDATE",
                other["id"],
                f"conflicts with {other['id']}: same statement, different value(s) "
                f"{', '.join(differing)} -- newer statement supersedes, review the change",
            )
        elif score >= DUPLICATE_THRESHOLD and match is not None:
            operation, target, reason = (
                "SKIP",
                match["id"],
                f"duplicate of {match['id']} (similarity {score:.2f} >= {DUPLICATE_THRESHOLD})",
            )
        elif salience < SALIENCE_FLOOR:
            operation, target, reason = (
                "SKIP",
                None,
                f"salience {salience:.2f} below floor {SALIENCE_FLOOR}",
            )
        elif match is not None and score >= UPDATE_THRESHOLD and match["type"] == type_name:
            operation, target, reason = (
                "UPDATE",
                match["id"],
                f"refines {match['id']} (similarity {score:.2f} in [{UPDATE_THRESHOLD}, {DUPLICATE_THRESHOLD}), same type)",
            )
        elif match is not None and score >= MERGE_THRESHOLD and match["type"] == type_name:
            operation, target, reason = (
                "MERGE",
                match["id"],
                f"related to {match['id']} (similarity {score:.2f} in [{MERGE_THRESHOLD}, {UPDATE_THRESHOLD}), same type)",
            )
        elif match is not None and score >= MERGE_THRESHOLD:
            # Reached here only because the types differ; saying the score was
            # too low would be false, and this reason string is the audit trail.
            operation, target, reason = (
                "ADD",
                None,
                f"new durable {type_name} (closest {match['id']} similarity {score:.2f}"
                f" but type '{match['type']}' != '{type_name}')",
            )
        else:
            operation, target, reason = (
                "ADD",
                None,
                f"new durable {type_name} (best existing similarity {score:.2f} < {MERGE_THRESHOLD})",
            )
        if explicit and operation != "SKIP":
            reason += "; explicitly asked to remember"

        record: Dict[str, Any] = {
            "id": candidate_id,
            "text": text,
            "type": type_name,
            "salience": salience,
            "salience_breakdown": scores,
            "evidence": evidence,
            "operation": operation,
            "reason": reason,
            "created_at": now_raw,
        }
        if target is not None:
            record["target_id"] = target
        if conflict is not None:
            record["conflict"] = {"with": conflict[0]["id"], "differing_values": conflict[1]}
        candidates.append(record)

        if operation in ("ADD", "UPDATE", "MERGE"):
            pool.append({"id": candidate_id, "text": text, "type": type_name})

    summary = {
        "candidates": len(candidates),
        "added": sum(1 for c in candidates if c["operation"] == "ADD"),
        "updated": sum(1 for c in candidates if c["operation"] == "UPDATE"),
        "merged": sum(1 for c in candidates if c["operation"] == "MERGE"),
        "skipped": sum(1 for c in candidates if c["operation"] == "SKIP"),
        "conflicts": sum(1 for c in candidates if "conflict" in c),
        "sensitive_blocked": sum(1 for c in candidates if c["reason"].startswith("sensitive:")),
    }
    return {
        "candidates": candidates,
        "summary": summary,
        "now": now_raw,
        "now_source": now_source,
        "existing_count": len(existing),
    }


# ---------------------------------------------------------------------------
# Mode: consolidate
# ---------------------------------------------------------------------------

def normalize_memories(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = obj.get("memories")
    if raw is None:
        raise MemoryError_("BAD_INPUT", "Missing required field 'memories'.")
    if not isinstance(raw, list):
        raise MemoryError_("BAD_INPUT", "'memories' must be a JSON array of objects.")
    if not raw:
        raise MemoryError_("BAD_INPUT", "'memories' must contain at least one memory.")

    out: List[Dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise MemoryError_("BAD_INPUT", f"'memories[{index}]' must be a JSON object.")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise MemoryError_("BAD_INPUT", f"'memories[{index}].text' must be a non-empty string.")
        type_name = item.get("type", "fact")
        if type_name not in VALID_TYPES:
            raise MemoryError_(
                "BAD_INPUT",
                f"'memories[{index}].type' must be one of: {', '.join(VALID_TYPES)}.",
            )
        record = dict(item)
        record["id"] = str(item.get("id") or memory_id(text))
        record["text"] = collapse_ws(text)
        record["type"] = type_name
        out.append(record)
    return out


def richness(text: str) -> Tuple[int, int, int]:
    """Sort key for 'which member says the most'. Higher is richer."""
    return (len(hard_facts(text)), len(set(content_tokens(text))), len(text))


def mode_consolidate(obj: Dict[str, Any]) -> Dict[str, Any]:
    memories = normalize_memories(obj)
    for memory in memories:
        redacted, sensitive = redact_sensitive(memory["text"])
        if sensitive:
            memory["text"] = redacted
            memory["_sensitive"] = sensitive

    # Greedy single-link clustering within each type, in input order. A member
    # joins a cluster only if the resulting canonical text still carries every
    # hard fact of every member -- otherwise it starts its own cluster, which
    # is what guarantees consolidation never silently drops a distinct fact.
    clusters: List[Dict[str, Any]] = []
    for memory in memories:
        placed = False
        for cluster in clusters:
            if memory.get("_sensitive") or cluster["members"][0].get("_sensitive"):
                continue
            if cluster["type"] != memory["type"]:
                continue
            if similarity(memory["text"], cluster["source_text"]) < CLUSTER_THRESHOLD:
                continue
            candidate_source = (
                memory["text"]
                if richness(memory["text"]) > richness(cluster["source_text"])
                else cluster["source_text"]
            )
            required = set(cluster["facts"]) | hard_facts(memory["text"])
            if not required.issubset(hard_facts(candidate_source)):
                continue
            cluster["members"].append(memory)
            cluster["source_text"] = candidate_source
            cluster["facts"] = required
            placed = True
            break
        if not placed:
            clusters.append({
                "type": memory["type"],
                "members": [memory],
                "source_text": memory["text"],
                "facts": hard_facts(memory["text"]),
            })

    cluster_out: List[Dict[str, Any]] = []
    memories_out: List[Dict[str, Any]] = []
    total_in_chars = 0
    total_out_chars = 0

    for cluster in clusters:
        members = cluster["members"]
        from_chars = sum(len(m["text"]) for m in members)
        canonical = compress_text(cluster["source_text"])
        to_chars = len(canonical)
        total_in_chars += from_chars
        total_out_chars += to_chars

        member_ids = [m["id"] for m in members]
        cluster_out.append({
            "canonical": canonical,
            "type": cluster["type"],
            "member_ids": member_ids,
            "compressed_from_chars": from_chars,
            "to_chars": to_chars,
        })

        saliences = [m["salience"] for m in members if isinstance(m.get("salience"), (int, float))]
        record: Dict[str, Any] = {
            "id": members[0]["id"],
            "text": canonical,
            "type": cluster["type"],
            "source_ids": member_ids,
        }
        if saliences:
            record["salience"] = round(max(float(s) for s in saliences), 3)
        sensitive = sorted({k for m in members for k in m.get("_sensitive", [])})
        if sensitive:
            record["flags"] = [f"sensitive:{k}" for k in sensitive]
            cluster_out[-1]["flags"] = record["flags"]
        memories_out.append(record)

    # Two memories that say the same thing with different numbers are a
    # contradiction, not two facts; the hard-fact guard rightly keeps them
    # apart, and this makes sure the caller is told to resolve them.
    conflicts: List[Dict[str, Any]] = []
    for i, left in enumerate(memories_out):
        for right in memories_out[i + 1:]:
            if left["type"] != right["type"]:
                continue
            differing = conflict_between(left["text"], right["text"])
            if differing:
                conflicts.append({
                    "memory_ids": [left["id"], right["id"]],
                    "differing_values": differing,
                    "reason": "same statement, different value(s) -- keep one after review",
                })
                left.setdefault("conflicts_with", []).append(right["id"])
                right.setdefault("conflicts_with", []).append(left["id"])

    # Stable presentation grouping: type order is the canonical VALID_TYPES
    # order, and within a type the original input order is preserved.
    type_rank = {name: i for i, name in enumerate(VALID_TYPES)}
    grouped: Dict[str, List[str]] = {}
    for record in memories_out:
        grouped.setdefault(record["type"], []).append(record["id"])
    by_type = [
        {"type": name, "memory_ids": grouped[name]}
        for name in sorted(grouped, key=lambda n: type_rank[n])
    ]

    ratio = round(total_out_chars / total_in_chars, 3) if total_in_chars else 1.0
    return {
        "clusters": cluster_out,
        "memories_out": memories_out,
        "by_type": by_type,
        "conflicts": conflicts,
        "summary": {
            "in": len(memories),
            "out": len(memories_out),
            "chars_in": total_in_chars,
            "chars_out": total_out_chars,
            "chars_saved": total_in_chars - total_out_chars,
            "compression_ratio": ratio,
            "conflicts": len(conflicts),
            "sensitive_redacted": sum(1 for m in memories if m.get("_sensitive")),
        },
    }


# ---------------------------------------------------------------------------
# Mode: forget
# ---------------------------------------------------------------------------

# Types whose memories resist deletion: identity and constraints stay useful
# long after they were last touched, and losing them is far more expensive
# than the bytes they occupy. An explicit ttl_days still overrides the floor.
STICKY_FLOORS = {
    "identity": 0.60,
    "constraint": 0.60,
    "decision": 0.40,
    "preference": 0.30,
}


def mode_forget(obj: Dict[str, Any]) -> Dict[str, Any]:
    memories = normalize_memories(obj)
    now_dt, now_raw, now_source = resolve_now(obj)

    results: List[Dict[str, Any]] = []
    bytes_reclaimed = 0

    for index, memory in enumerate(memories):
        text = memory["text"]
        type_name = memory["type"]
        reasons: List[str] = []

        salience = memory.get("salience")
        if salience is None:
            value = 0.5
            reasons.append("value=0.500 (salience absent, default 0.5)")
        else:
            if not isinstance(salience, (int, float)) or not 0.0 <= float(salience) <= 1.0:
                raise MemoryError_(
                    "BAD_INPUT",
                    f"'memories[{index}].salience' must be a number in [0, 1].",
                )
            value = float(salience)
            reasons.append(f"value={value:.3f} (salience)")

        created_at = memory.get("created_at")
        last_used_at = memory.get("last_used_at")
        created_dt = parse_iso(created_at, f"memories[{index}].created_at") if created_at else None
        used_dt = parse_iso(last_used_at, f"memories[{index}].last_used_at") if last_used_at else None

        reference = used_dt or created_dt
        if reference is None:
            age_days = 0.0
            reasons.append("recency=1.000 (no created_at/last_used_at, treated as fresh)")
            recency = 1.0
        else:
            raw_age = days_between(now_dt, reference)
            age_days = max(0.0, raw_age)
            recency = RECENCY_HALF_LIFE_DAYS / (RECENCY_HALF_LIFE_DAYS + age_days)
            source = "last_used_at" if used_dt else "created_at"
            reasons.append(f"recency={recency:.3f} ({age_days:.0f}d since {source}, half-life {RECENCY_HALF_LIFE_DAYS}d)")
            if raw_age < 0:
                reasons.append(f"{source} is {-raw_age:.0f}d after now={now_raw}; age treated as 0 -- check `now`")

        use_count = memory.get("use_count", 0)
        if not isinstance(use_count, int) or isinstance(use_count, bool) or use_count < 0:
            raise MemoryError_(
                "BAD_INPUT",
                f"'memories[{index}].use_count' must be a non-negative integer.",
            )
        frequency = use_count / (use_count + FREQUENCY_K)
        reasons.append(f"frequency={frequency:.3f} ({use_count} use(s))")

        score = 0.35 * value + 0.35 * recency + 0.30 * frequency

        floor = STICKY_FLOORS.get(type_name)
        if floor is not None and score < floor:
            reasons.append(f"type floor: '{type_name}' is sticky, score raised to {floor:.2f}")
            score = floor

        forced: Optional[str] = None

        _, sensitive = redact_sensitive(text)
        if sensitive:
            forced = "DELETE"
            reasons.append(
                f"sensitive: {', '.join(sensitive)} -- a stored secret or identity number is always deleted"
            )

        if type_name == "todo" and age_days > TODO_STALE_DAYS:
            forced = "DELETE"
            reasons.append(f"stale todo: {age_days:.0f}d > {TODO_STALE_DAYS}d without use -> DELETE")

        ttl_days = memory.get("ttl_days")
        if ttl_days is not None:
            if not isinstance(ttl_days, (int, float)) or isinstance(ttl_days, bool) or ttl_days < 0:
                raise MemoryError_(
                    "BAD_INPUT",
                    f"'memories[{index}].ttl_days' must be a non-negative number.",
                )
            ttl_reference = created_dt or used_dt
            if ttl_reference is not None:
                ttl_age = max(0.0, days_between(now_dt, ttl_reference))
                if ttl_age > float(ttl_days):
                    forced = "DELETE"
                    reasons.append(
                        f"explicit ttl_days={ttl_days} exceeded (age {ttl_age:.0f}d) -> DELETE, overrides type floor"
                    )
                else:
                    reasons.append(f"explicit ttl_days={ttl_days} not yet reached (age {ttl_age:.0f}d)")
            else:
                reasons.append(f"ttl_days={ttl_days} ignored (no created_at/last_used_at to age from)")

        score = round(min(1.0, max(0.0, score)), 3)

        if forced:
            action = forced
        elif score >= KEEP_THRESHOLD:
            action = "KEEP"
            reasons.append(f"score {score:.3f} >= {KEEP_THRESHOLD} -> KEEP")
        elif score >= COMPRESS_THRESHOLD:
            action = "COMPRESS"
            reasons.append(f"score {score:.3f} in [{COMPRESS_THRESHOLD}, {KEEP_THRESHOLD}) -> COMPRESS")
        else:
            action = "DELETE"
            reasons.append(f"score {score:.3f} < {COMPRESS_THRESHOLD} -> DELETE")

        original_bytes = len(text.encode("utf-8"))
        entry: Dict[str, Any] = {
            "id": memory["id"],
            "type": type_name,
            "action": action,
            "score": score,
            "reasons": reasons,
        }
        if action == "DELETE":
            bytes_reclaimed += original_bytes
        elif action == "COMPRESS":
            compressed = compress_text(text)
            entry["compressed_text"] = compressed
            bytes_reclaimed += max(0, original_bytes - len(compressed.encode("utf-8")))
        results.append(entry)

    summary = {
        "total": len(results),
        "keep": sum(1 for r in results if r["action"] == "KEEP"),
        "compress": sum(1 for r in results if r["action"] == "COMPRESS"),
        "delete": sum(1 for r in results if r["action"] == "DELETE"),
        "bytes_reclaimed_estimate": bytes_reclaimed,
    }
    return {"memories": results, "summary": summary, "now": now_raw, "now_source": now_source}


# ---------------------------------------------------------------------------
# Dispatch / envelope
# ---------------------------------------------------------------------------

DISPATCH = {
    "extract": mode_extract,
    "consolidate": mode_consolidate,
    "forget": mode_forget,
}


def run(obj: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        raise MemoryError_("BAD_INPUT", "Input must be a single JSON object.")
    mode = obj.get("mode")
    if mode is None:
        raise MemoryError_("BAD_INPUT", "Missing required field 'mode'.")
    if mode not in VALID_MODES:
        raise MemoryError_(
            "UNKNOWN_MODE",
            f"Unknown mode '{mode}'. Expected one of: {', '.join(VALID_MODES)}.",
        )
    data = DISPATCH[mode](obj)
    return {
        "ok": True,
        "skill": SKILL_NAME,
        "version": SKILL_VERSION,
        "mode": mode,
        "data": data,
    }


def read_input(path: Optional[str]) -> Dict[str, Any]:
    if path:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                raw = fh.read()
        except OSError as exc:
            raise MemoryError_("BAD_INPUT", f"Could not read input file: {exc}")
    else:
        raw = sys.stdin.read()
    if raw.strip() == "":
        raise MemoryError_("BAD_INPUT", "No input provided (empty stdin/file).")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MemoryError_("BAD_INPUT", f"Input is not valid JSON: {exc}")


def emit_error(code: str, message: str) -> None:
    envelope = {
        "ok": False,
        "skill": SKILL_NAME,
        "version": SKILL_VERSION,
        "error": {"code": code, "message": message},
    }
    print(json.dumps(envelope, ensure_ascii=False))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="memory_extractor.py",
        description="memory-extractor: extract / consolidate / forget long-term agent memories.",
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=None,
        help="Path to a JSON input file. If omitted, the JSON object is read from stdin.",
    )
    try:
        args = parser.parse_args(argv)
        obj = read_input(args.input)
        result = run(obj)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except MemoryError_ as exc:
        emit_error(exc.code, exc.message)
        return 1
    except Exception as exc:  # noqa: BLE001 - never leak a traceback
        emit_error("INTERNAL", f"Unexpected error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
