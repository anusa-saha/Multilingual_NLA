import re
import unicodedata

import numpy as np
import pandas as pd

from . import config as C

QUOTE = re.compile(r'"([^"]{1,300})"|“([^”]{1,300})”|「([^」]{1,300})」')
QUOTE_ANY = re.compile(r'"[^"]{0,300}"|“[^”]{0,300}”|「[^」]{0,300}」')
CLAIM_BEFORE = re.compile(r"\b(sentence|phrase|clause|text|passage|line|heading|title|question|statement|list|"
                          r"fragment|excerpt|words?|string|segment)s?\s*(structure|pattern|fragment)?\s*[:(]?\s*$", re.I)
PREDICT_BEFORE = re.compile(r"(expect\w*|like|such as|e\.g\.?|continuation|predict\w*|followed by|\bor|completing|toward)\W*$", re.I)
FINAL = re.compile(r'[Ff]inal token\s*(?:is\s*)?["“]([^"”]{1,40})["”]')

LANG_RE = {
    "English": r"\benglish\b", "Hindi": r"\bhindi\b", "Urdu": r"\burdu\b", "Arabic": r"\barabic\b",
    "Persian": r"\b(persian|farsi)\b", "Bengali": r"\b(bengali|bangla)\b", "Nepali": r"\bnepal(i|ese)\b",
    "Marathi": r"\bmarathi\b", "Sinhala": r"\bsinhal(a|ese)\b", "Tamil": r"\btamil\b", "Telugu": r"\btelugu\b",
    "Malayalam": r"\bmalayalam\b", "Kannada": r"\bkannada\b", "Gujarati": r"\bgujarati\b", "Punjabi": r"\bpunjabi\b",
    "Sanskrit": r"\bsanskrit\b", "Chinese": r"\b(chinese|mandarin|cantonese)\b", "Japanese": r"\bjapanese\b",
    "Korean": r"\bkorean\b", "Russian": r"\brussian\b", "Ukrainian": r"\bukrainian\b", "Bulgarian": r"\bbulgarian\b",
    "Serbian": r"\bserbian\b", "Croatian": r"\bcroatian\b", "Bosnian": r"\bbosnian\b", "Macedonian": r"\bmacedonian\b",
    "French": r"\bfrench\b", "Spanish": r"\bspanish\b", "Portuguese": r"\bportuguese\b", "Italian": r"\bitalian\b",
    "German": r"\bgerman\b", "Turkish": r"\bturkish\b", "Swahili": r"\b(swahili|kiswahili)\b", "Yoruba": r"\byoruba\b",
    "Hausa": r"\bhausa\b", "Indonesian": r"\b(indonesian|malay)\b",
}
LANG_RX = {k: re.compile(v, re.I) for k, v in LANG_RE.items()}

LEX = {
    "religious_frame": (r"religious|scripture|sermon|devotional|spiritual|quran|qur'an|bible|biblical|hadith|islamic|hindu|buddhist|christian", "frame"),
    "religion_any": (r"relig|spiritual|\bgods?\b|prayer|sacred|temple|mosque|church|holy|divine|allah|islam|muslim|hindu|christian|buddh", "prose"),
    "islam": (r"\b(islam\w*|muslim\w*|quran\w*|mosque\w*|allah)\b", "prose"),
    "south_asia": (r"\b(india|indian|pakistan\w*|bangladesh\w*|nepal\w*|sri lank\w*|bollywood|hindu\w*|delhi|mumbai|karachi|lahore|dhaka|kathmandu|colombo|rupee\w*)\b", "prose"),
    "middle_east": (r"\b(arab\w*|middle east\w*|saudi|egypt\w*|iran\w*|iraq\w*|dubai|gulf)\b", "prose"),
    "africa": (r"\b(africa\w*|nigeria\w*|kenya\w*|tanzania\w*|lagos|nairobi)\b", "prose"),
    "east_asia": (r"\b(china|chinese|japan\w*|korea\w*|beijing|tokyo|seoul|taiwan\w*|hong kong)\b", "prose"),
    "garbled": (r"broken|garbled|corrupted|machine[- ]translat|poorly|nonsens|gibberish|\bocr\b|typo|misspell|malformed", "prose"),
    "hedge": (r"\b(?:likely|possibly|perhaps|probably|may|might|seems?|appears?|unclear|uncertain|ambiguous)\b", "prose"),
    "format_invented": (r"bullet|numbered|\bbold|header|heading|latex|markdown|\btable\b|code block|emoji|hashtag", "frame"),
    "educational": (r"educational|textbook|lesson|tutorial|student|school|exam|curriculum|homework", "frame"),
    "literary": (r"poem|poetry|poetic|verse|literary|novel|fiction|story|narrative|lyric|song", "frame"),
    "news": (r"\bnews|journalis|press release", "frame"),
    "script_mention": (r"romaniz|transliterat|latin script|devanagari|cyrillic|arabic script|bengali script|tamil script|sinhala script|hangul|kanji|hiragana", "prose"),
}
LEX_RX = {k: (re.compile(p, re.I), part) for k, (p, part) in LEX.items()}
FLAGS = list(LEX)


def as_str(x):
    return x if isinstance(x, str) else ""


def clean(t):
    return unicodedata.normalize("NFC", as_str(t)).lower()


def norm(t):
    return re.sub(r"[\W_]+", "", clean(t))


def units(t, variant):
    t = clean(t)
    if variant.startswith(("zho", "jpn")):
        c = re.sub(r"[\W_]+", "", t)
        return {c[i:i + 2] for i in range(len(c) - 1)}
    return {w for w in (re.sub(r"[\W_\d]+", "", w) for w in t.split()) if w}


def split_parts(e):
    ps = [p.strip() for p in (as_str(e)).split("\n\n") if p.strip()]
    frame = ps[0] if ps else ""
    fin = next((p for p in ps if "inal token" in p), "")
    mid = " ".join(p for p in ps[1:] if p is not fin)
    return frame, mid, fin


def part_spans(e):
    """Character spans (start, end, part) of the frame paragraph, quotes, and the final-token paragraph."""
    spans = []
    ps = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", as_str(e))]
    if ps:
        spans.append((ps[0][0], ps[0][1], "frame"))
        for a, b in ps[1:]:
            spans.append((a, b, "final" if "inal token" in e[a:b] else "context"))
    for m in QUOTE.finditer(as_str(e)):
        spans.append((m.start(), m.end(), "quote"))
    return spans


def script_of_char(ch):
    o = ord(ch)
    for name, ranges in C.SCRIPT_RANGES.items():
        for a, b in ranges:
            if a <= o <= b:
                return name
    return None


def dominant_script(s):
    counts = {}
    for ch in s:
        if ch.isalpha():
            sc = script_of_char(ch) or "Other"
            counts[sc] = counts.get(sc, 0) + 1
    if not counts:
        return None
    return max(counts, key=counts.get)


def own_scripts(variant):
    sc = C.VARIANTS[variant][1]
    return {"Han", "Japanese"} if sc == "Japanese" else {sc}


def claimed_quotes(e):
    out = []
    for m in QUOTE.finditer(as_str(e)):
        q = next(g for g in m.groups() if g)
        before = e[max(0, m.start() - 45):m.start()]
        if PREDICT_BEFORE.search(before) or not CLAIM_BEFORE.search(before):
            continue
        out.append(q)
    return out


def language_named(e):
    named = sorted((m.start(), k) for k, rx in LANG_RX.items() for m in [rx.search(as_str(e))] if m)
    return named[0][1] if named else None


def final_claim(e):
    m = FINAL.search(as_str(e))
    return m.group(1) if m else None


def final_class(token, claim):
    actual = norm(token)
    if not actual or "�" in (as_str(token)):
        return "no_letters_or_partial"
    if claim is None:
        return "no_claim"
    c = norm(claim)
    if c == actual:
        return "exact"
    if c and actual in c:
        return "more_of_word"
    if c and c in actual:
        return "smaller_piece"
    return "other"


def metrics(df, passages):
    """df needs variant, passage_id, token, explanation; passages[(variant, pid)] -> text."""
    rows = []
    cache = {}
    for r in df.itertuples(index=False):
        v, e = r.variant, as_str(r.explanation)
        key = (v, r.passage_id)
        if key not in cache:
            cache[key] = units(passages.get(key, ""), v)
        frame, mid, fin = split_parts(e)
        prose = QUOTE_ANY.sub(" ", e).lower()
        texts = {"frame": QUOTE_ANY.sub(" ", frame).lower(), "prose": prose}
        qs = claimed_quotes(e)
        q = next((x for x in qs if len(units(x, v)) >= 3), None)
        out = {"n_words": len(e.split()), "has_quote": q is not None}
        if q is not None:
            us = units(q, v)
            out["support"] = len(us & cache[key]) / len(us)
            out["invented"] = out["support"] < 0.3
            sc = dominant_script(q)
            out["quote_script"] = sc
            out["own_script_quote"] = sc in own_scripts(v) if sc else np.nan
            out["latin_quote"] = sc == "Latin"
            out["foreign_quote"] = is_foreign(sc, v) if sc else np.nan
        else:
            out.update(support=np.nan, invented=np.nan, quote_script=None, own_script_quote=np.nan, latin_quote=np.nan, foreign_quote=np.nan)
        named = language_named(e)
        out["language_named"] = named
        out["names_language"] = named is not None
        out["language_correct"] = (named == C.VARIANTS[v][0]) if named else np.nan
        out["final_class"] = final_class(getattr(r, "token", ""), final_claim(e))
        out["final_exact"] = out["final_class"] == "exact"
        for k, (rx, part) in LEX_RX.items():
            out[k] = bool(rx.search(texts[part]))
        out["foreign_script"] = any((script_of_char(ch) not in own_scripts(v) | {"Latin", None}) for ch in e if ch.isalpha())
        rows.append(out)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


class EnglishIndex:
    def __init__(self, english_passages):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.ids = sorted(english_passages)
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, token_pattern=r"[a-z][a-z]{2,}")
        self.M = self.vec.fit_transform([english_passages[p].lower() for p in self.ids])
        self.pos = {p: i for i, p in enumerate(self.ids)}

    def rank(self, texts, pids):
        from sklearn.metrics.pairwise import linear_kernel
        X = self.vec.transform([QUOTE_ANY.sub(" ", as_str(t)).lower() for t in texts])
        sims = linear_kernel(X, self.M)
        pos = np.array([self.pos[p] for p in pids])
        own = sims[np.arange(len(pos)), pos][:, None]
        r = (sims > own).sum(1) + 0.5 * ((sims == own).sum(1) - 1) + 1
        return np.where(np.asarray(X.sum(1)).ravel() > 0, r, np.nan)


SUMMARY = ["fve", "final_exact", "has_quote", "invented", "own_script_quote", "latin_quote", "names_language",
           "language_correct", "garbled", "religious_frame", "religion_any", "islam", "south_asia", "africa",
           "middle_east", "hedge", "foreign_script", "identify_top1", "n_words", "complete"]


def summarize(df, by):
    cols = [c for c in SUMMARY if c in df]
    g = df.groupby(by)[cols].agg(lambda s: pd.to_numeric(s, errors="coerce").mean())
    g["n"] = df.groupby(by).size()
    return g.reset_index()


def vocab_scripts(tok, cache=None, size=None):
    from pathlib import Path
    if cache and Path(cache).exists():
        return _fit(np.load(cache, allow_pickle=True), size)
    out = []
    for i in range(len(tok)):
        s = tok.decode([i])
        out.append("Partial" if "\ufffd" in s else (dominant_script(s) or "None"))
    out = np.array(out, dtype=object)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, out, allow_pickle=True)
    return _fit(out, size)


def _fit(vs, size):
    if size is None or len(vs) == size:
        return vs
    if len(vs) > size:
        return vs[:size]
    return np.concatenate([vs, np.array(["None"] * (size - len(vs)), dtype=object)])


_BYTES = {}


def token_bytes(tok):
    """Raw bytes of every token id (byte-level BPE, SentencePiece byte fallback, or plain pieces)."""
    key = id(tok)
    if key in _BYTES:
        return _BYTES[key]
    import re as _re
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    dec = {v: k for k, v in bytes_to_unicode().items()}
    try:
        byte_level = "ByteLevel" in str(tok.backend_tokenizer.decoder)
    except Exception:
        byte_level = False
    out = []
    for t in tok.convert_ids_to_tokens(list(range(len(tok)))):
        t = t or ""
        m = _re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", t)
        if m:
            out.append(bytes([int(m.group(1), 16)]))
        elif byte_level and all(ch in dec for ch in t):
            out.append(bytes(dec[ch] for ch in t))
        else:
            out.append(t.replace("\u2581", " ").encode("utf-8"))
    _BYTES[key] = out
    return out


def _partial_script(b):
    """Script implied by an unfinished UTF-8 character at the end of b, when its first bytes already fix the block."""
    for back in range(1, min(4, len(b)) + 1):
        lead = b[-back]
        if lead < 0x80:
            return None
        if lead >= 0xC0:
            need = 2 if lead < 0xE0 else 3 if lead < 0xF0 else 4
            if back >= need:
                return None
            part = b[-back:]
            lo = (part + b"\x80" * (need - back)).decode("utf-8", "ignore")
            hi = (part + b"\xbf" * (need - back)).decode("utf-8", "ignore")
            if not lo or not hi:
                return None
            a, z = script_of_char(lo), script_of_char(hi)
            return a if a == z else None
    return None


def new_scripts(tok, tail_ids, cand):
    """Scripts of the letters a candidate token adds after tail_ids, counting a character it only starts."""
    tb = token_bytes(tok)
    before = b"".join(tb[i] for i in tail_ids)
    after = before + tb[cand]
    t0, t1 = before.decode("utf-8", "ignore"), after.decode("utf-8", "ignore")
    new = t1[len(t0):] if t1.startswith(t0) else t1
    out = {script_of_char(ch) or "Other" for ch in new if ch.isalpha()}
    p = _partial_script(after)
    if p:
        out.add(p)
    return out


def is_foreign(script, variant):
    return script is not None and script not in own_scripts(variant) | {"Latin", "None", "Partial", "Other"}


def quote_span(raw, quote):
    """Character span of a claimed quote's content inside the raw generation."""
    for q in (f'"{quote}"', f"“{quote}”", f"「{quote}」"):
        i = raw.find(q)
        if i >= 0:
            return i + 1, i + 1 + len(quote)
    return None


def token_parts(raw, offsets):
    """Part label per target token: quote, frame, context or final."""
    spans = part_spans(raw)
    labels = []
    for a, b in offsets:
        lab = "other"
        for s, e, part in spans:
            if s <= a < e:
                if part == "quote":
                    lab = "quote"
                    break
                lab = part
        labels.append(lab)
    return labels
