"""E16: HOW numbers appear in the DataDecide training data (not how often).

Per window of token ids (the E03 windows, drop_partial_docs documents):
  * every integer 0..10000 (ASCII byte regex, see NUM_RE) with its exact token index;
  * every unordered pair of such integers in the same document whose token indices
    differ by <= MAX_TOKEN_GAP  -> symmetric 2-D histogram over fine log bins;
  * |log10 a - log10 b| histogram over pairs of non-zero numbers (for the median);
  * one context type per occurrence (CONTEXTS, first rule that fires wins);
all kept separately per scope: code (file under starcoder/) or text (everything else).

Pure functions only (no network); the runner is src/e16_sweep.py, metrics/tests are
src/e16_analysis.py. Definitions are frozen in experiments/E16_number_cooccurrence/PREREG.md.
"""

from __future__ import annotations

import re

import numpy as np

MAX_N = 10000
MAX_TOKEN_GAP = 20
FINE_PER_DECADE = 24                       # fine bin m = floor(24 * log10 v), v >= 1
N_FINE = FINE_PER_DECADE * 4 + 1           # m = 0..96 (v = 10000 -> 96)
ZERO_BIN = N_FINE                          # v = 0 gets its own bin
N_BINS = N_FINE + 1                        # 98
DELTA_STEP = 0.005                         # |dlog10| histogram resolution
N_DELTA = int(round(4.0 / DELTA_STEP)) + 1  # 0 .. 4.0 decades
SCOPES = ("code", "text")
CONTEXTS = ("date", "index", "comparison", "arithmetic", "range", "year", "money_unit", "plain")
CODE_PREFIX = "starcoder/"
PRE_BYTES = POST_BYTES = 24

# a run of ASCII digits not touching an ASCII letter/digit/underscore (same spirit as the
# alpha regex \b\d+\b; bytes-only, so non-ASCII digits are not numbers here)
NUM_RE = re.compile(rb"(?<![0-9A-Za-z_])[0-9]+(?![0-9A-Za-z_])")

# ---- context rules (applied to the 24 bytes before = pre, 24 after = post) ----------
_MONTHS = (rb"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
           rb"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
# a full date d/m/y, y-m-d, d.m.y: same separator twice, middle field 1-2 digits,
# at least one outer field of 2 or 4 digits (so version strings like 1.2.3 are not dates)
_DATE_FULL = re.compile(rb"(?<![0-9.])([0-9]{1,4})([-/.])([0-9]{1,2})\2([0-9]{1,4})(?![0-9])")
_MONTH_NEAR_PRE = re.compile(rb"(?i)\b(?:" + _MONTHS + rb")\.?,?\s{1,2}$")
_MONTH_NEAR_POST = re.compile(rb"(?i)^(?:st|nd|rd|th)?\s{1,2}(?:of\s)?(?:" + _MONTHS + rb")\b")
_INDEX_PRE = re.compile(rb"[A-Za-z0-9_\)\]\"']\[\s*(?:-\s*)?$")
_INDEX_POST = re.compile(rb"^\s*[\]:,]")
_SLICE_PRE = re.compile(rb"[A-Za-z0-9_\)\]]\[[^\[\]\n]{0,12}:\s*$")
_SLICE_POST = re.compile(rb"^\s*\]")
_HTML_TAG_END = re.compile(rb"<[A-Za-z/!][^<>]*>\s*$")
_CMP_PRE = re.compile(rb"(?:[A-Za-z0-9_\)\]]\s*|\s)(?:<=|>=|==|!=|<|>)\s*$"
                      rb"|(?i:\b(?:more|less|greater|fewer|larger|smaller)\s+than\s+$"
                      rb"|\bat\s+(?:least|most)\s+$)")
_CMP_POST = re.compile(rb"^\s*(?:<=|>=|==|!=|<(?![A-Za-z/!])|>)\s*[A-Za-z0-9_\(\-]")
# + and * after an operand at any spacing; - / % only as 'operand <ws> op <ws> number'
# (avoids negative numbers, dates, URLs, hyphenated ranges, "50%")
_ARITH_PRE = re.compile(rb"(?:[A-Za-z0-9_\)\]]\s*[+*]\s*|[A-Za-z0-9_\)\]]\s+[-/%]\s+)$")
_ARITH_POST = re.compile(rb"^(?:\s*[+*]\s*[A-Za-z0-9_\(]|\s[-/%]\s+[A-Za-z0-9_\(])")
_RANGE_PRE = re.compile(rb"(?:\brange\(\s*(?:[^()\n]{0,12},\s*)?"
                        rb"|\.\.\.?\s*"
                        rb"|[0-9]-"                       # 10-20 (no spaces)
                        rb"|[0-9]\s*\xe2\x80[\x93\x94]\s*"  # 10–20 (en/em dash)
                        rb"|(?i:\bfrom\s+[0-9]+\s+to\s+|\bbetween\s+[0-9]+\s+and\s+|[0-9]\s+to\s+"
                        rb"|\bfor\s*\(?[^\n]{0,14}(?:=|\bin\b)\s*))$")
_RANGE_POST = re.compile(rb"^(?:\s*\.\.\.?\s*[0-9A-Za-z_]|-[0-9]|\s*\xe2\x80[\x93\x94]\s*[0-9]"
                         rb"|(?i:\s+to\s+[0-9]))")
_MONEY_PRE = re.compile(rb"(?:(?<![A-Za-z0-9_])[$\xa3\xa5]|\xe2\x82\xac|\b(?:USD|EUR|GBP|Rs\.?|INR)\s?)\s*$")
_UNIT_POST = re.compile(
    rb"^(?:\s?(?:%|\xc2\xb0)|\s?(?i:percent|per\s?cent"
    rb"|(?:k|m|c|mm|km|kg|g|mg|lbs?|oz|ft|in|mi|mph|ml|l|px|em|pt|ms|s|sec|min|mins|h|hrs?"
    rb"|hours?|days?|weeks?|months?|years?|yrs?|gb|mb|kb|tb|ghz|mhz|hz|w|kw|v|mah|usd|eur"
    rb"|dollars?|euros?|pounds?|million|billion|thousand|cents?|degrees?|meters?|metres?"
    rb"|miles?|feet|inches?|grams?|kilograms?|liters?|litres?|seconds?|minutes?|bytes?"
    rb"|k|m|bn)\b))")


def classify(buf: bytes, start: int, end: int, value: int) -> int:
    """Index into CONTEXTS of the occurrence buf[start:end] (= value)."""
    pre = buf[max(0, start - PRE_BYTES):start]
    post = buf[end:end + POST_BYTES]
    if _in_date(buf, start, end) or _MONTH_NEAR_PRE.search(pre) or _MONTH_NEAR_POST.match(post):
        return 0
    if (_INDEX_PRE.search(pre) and _INDEX_POST.match(post)) or (
            _SLICE_PRE.search(pre) and _SLICE_POST.match(post)):
        return 1
    if (_CMP_PRE.search(pre) and not _HTML_TAG_END.search(pre)) or _CMP_POST.match(post):
        return 2
    if _ARITH_PRE.search(pre) or _ARITH_POST.match(post):
        return 3
    if _RANGE_PRE.search(pre) or _RANGE_POST.match(post):
        return 4
    if 1800 <= value <= 2099 and end - start == 4:
        return 5
    if _MONEY_PRE.search(pre) or _UNIT_POST.match(post):
        return 6
    return 7


def _in_date(buf: bytes, start: int, end: int) -> bool:
    lo = max(0, start - 11)
    seg = buf[lo:end + 11]
    for m in _DATE_FULL.finditer(seg):
        if m.start() <= start - lo and m.end() >= end - lo:
            f1, f3 = len(m.group(1)), len(m.group(4))
            return 1 <= int(m.group(3)) <= 31 and (f1 in (2, 4) or f3 in (2, 4))
    return False


# ---- binning -------------------------------------------------------------------------

def fine_bin(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, float)
    out = np.full(v.shape, ZERO_BIN, dtype=np.int64)
    pos = v >= 1
    out[pos] = np.floor(FINE_PER_DECADE * np.log10(v[pos]) + 1e-9).astype(np.int64)
    return out


def coarse_from_fine(m: int) -> int | None:
    """1/3-decade bin k (centre 10^(k/3), edges +-1/6 decade) of fine bin m; None for 0."""
    if m == ZERO_BIN:
        return None
    return (m + 4) // 8  # 8 fine bins per 1/3 decade, edges at (8k-4)/24


# ---- byte decoding with token positions -------------------------------------------------

def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class ByteVocab:
    """token id -> exact bytes the byte-level decoder emits (special tokens -> b"")."""

    def __init__(self, tokenizer):
        inv = {c: b for b, c in _bytes_to_unicode().items()}
        vocab = tokenizer.get_vocab(with_added_tokens=True)
        added = tokenizer.get_added_tokens_decoder()
        size = max(vocab.values()) + 1
        pieces = [b""] * size
        for tok, i in vocab.items():
            if i in added:
                a = added[i]
                pieces[i] = b"" if a.special else a.content.encode("utf-8")
            else:
                pieces[i] = bytes(inv[c] for c in tok)
        self.lengths = np.array([len(p) for p in pieces], dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)[:-1]]).astype(np.int64)
        self.flat = np.frombuffer(b"".join(pieces), dtype=np.uint8)

    def decode(self, ids: np.ndarray) -> tuple[bytes, np.ndarray]:
        """(document bytes, cumulative byte end of each token)."""
        ids = np.asarray(ids, dtype=np.int64)
        lens = self.lengths[ids]
        ends = np.cumsum(lens)
        total = int(ends[-1]) if len(ends) else 0
        if total == 0:
            return b"", ends
        starts = self.offsets[ids]
        gather = np.repeat(starts - (ends - lens), lens) + np.arange(total)
        return self.flat[gather].tobytes(), ends


# ---- per-document / per-window accumulation ---------------------------------------------

def new_acc() -> dict:
    return {s: {"pairs": np.zeros((N_BINS, N_BINS), np.int64),
                "pairs_noyear": np.zeros((N_BINS, N_BINS), np.int64),
                "delta": np.zeros(N_DELTA, np.int64),
                "numbers": np.zeros(N_BINS, np.int64),
                "context": np.zeros((len(CONTEXTS), N_BINS), np.int64),
                "docs": 0, "tokens": 0}
            for s in SCOPES}


def add_document(acc_scope: dict, vocab: ByteVocab, ids) -> None:
    buf, ends = vocab.decode(ids)
    acc_scope["docs"] += 1
    acc_scope["tokens"] += len(ids)
    if not buf:
        return
    vals, pos, kinds = [], [], []
    ctx = acc_scope["context"]
    for m in NUM_RE.finditer(buf):
        s, e = m.span()
        digits = m.group().lstrip(b"0") or b"0"
        if len(digits) > 5:
            continue
        v = int(digits)
        if v > MAX_N:
            continue
        vals.append(v)
        pos.append(s)
        c = classify(buf, s, e, v)
        kinds.append(c)
        ctx[c, ZERO_BIN if v == 0 else int(FINE_PER_DECADE * np.log10(v) + 1e-9)] += 1
    if not vals:
        return
    v = np.asarray(vals, np.int64)
    tok = np.searchsorted(ends, np.asarray(pos), side="right")
    bins = fine_bin(v)
    np.add.at(acc_scope["numbers"], bins, 1)
    add_pairs(acc_scope, v, tok, bins, np.isin(kinds, DATE_YEAR))


DATE_YEAR = (CONTEXTS.index("date"), CONTEXTS.index("year"))


def add_pairs(acc_scope: dict, v: np.ndarray, tok: np.ndarray, bins: np.ndarray,
              dated: np.ndarray | None = None) -> None:
    """All unordered pairs i<j with tok[j] - tok[i] <= MAX_TOKEN_GAP (tok is sorted).
    pairs_noyear keeps only pairs where neither number is a date/year occurrence."""
    n = len(v)
    dated = np.zeros(n, bool) if dated is None else np.asarray(dated, bool)
    logv = np.where(v >= 1, np.log10(np.maximum(v, 1)), np.nan)
    pairs = acc_scope["pairs"]
    for k in range(1, n):
        close = (tok[k:] - tok[:-k]) <= MAX_TOKEN_GAP
        if not close.any():
            break  # positions are sorted, so a larger lag cannot be closer
        a, b = bins[:-k][close], bins[k:][close]
        np.add.at(pairs, (a, b), 1)
        np.add.at(pairs, (b, a), 1)  # symmetric: each unordered pair in both cells
        keep = ~(dated[:-k][close] | dated[k:][close])
        np.add.at(acc_scope["pairs_noyear"], (a[keep], b[keep]), 1)
        np.add.at(acc_scope["pairs_noyear"], (b[keep], a[keep]), 1)
        d = np.abs(logv[:-k][close] - logv[k:][close])
        d = d[np.isfinite(d)]
        if len(d):
            np.add.at(acc_scope["delta"], np.minimum(np.rint(d / DELTA_STEP).astype(np.int64),
                                                      N_DELTA - 1), 1)


def scope_of(path: str) -> str:
    return "code" if f"/{CODE_PREFIX}" in f"/{path}" else "text"


def count_window_e16(vocab: ByteVocab, tokens, window: dict, acc: dict) -> None:
    from src.datadecide_sampling import split_documents

    scope = acc[scope_of(window["path"])]
    for doc in split_documents(np.asarray(tokens), "drop_partial_docs",
                               window["at_file_start"], window["at_file_end"]):
        add_document(scope, vocab, doc)


def merge(acc: dict, other: dict) -> dict:
    for s in SCOPES:
        for k in acc[s]:
            acc[s][k] = acc[s][k] + other[s][k]
    return acc


def to_npz_dict(acc: dict) -> dict:
    out = {}
    for s in SCOPES:
        for k, x in acc[s].items():
            out[f"{s}_{k}"] = np.asarray(x)
    return out


def from_npz(data) -> dict:
    acc = new_acc()
    for s in SCOPES:
        for k in acc[s]:
            x = data[f"{s}_{k}"]
            acc[s][k] = int(x) if np.ndim(x) == 0 else np.asarray(x)
    return acc
