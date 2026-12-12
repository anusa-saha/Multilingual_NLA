import json
import re

import numpy as np


_CACHE = {}


def get_fragmenter(tok):
    if id(tok) not in _CACHE:
        _CACHE[id(tok)] = Fragmenter(tok)
    return _CACHE[id(tok)]


class Fragmenter:
    def __init__(self, tok):
        self.tok = tok
        self.vocab = tok.get_vocab()
        self.inv = {i: s for s, i in self.vocab.items()}
        spec = json.loads(tok.backend_tokenizer.to_str())
        self.spec = spec
        merges = spec["model"].get("merges", []) if spec["model"].get("type") == "BPE" else []
        self.parent = {}
        for m in merges:
            a, b = m.split(" ", 1) if isinstance(m, str) else m
            self.parent.setdefault(a + b, (a, b))
        self.special = set(tok.all_special_ids) | set(getattr(tok, "added_tokens_encoder", {}).values())
        self.match = {k: v for k, v in self.vocab.items() if v not in self.special}
        self.bytefb = {i: self.vocab[f"<0x{i:02X}>"] for i in range(256) if f"<0x{i:02X}>" in self.vocab}
        self._dropout = {}

    def _encode_segment(self, s):
        out, i = [], 0
        while i < len(s):
            for j in range(min(len(s), i + 32), i, -1):
                if s[i:j] in self.match:
                    out.append(self.match[s[i:j]])
                    i = j
                    break
            else:
                b = s[i].replace("▁", " ").encode("utf-8")
                if not all(x in self.bytefb for x in b):
                    raise ValueError(f"cannot encode {s[i]!r}")
                out.extend(self.bytefb[x] for x in b)
                i += 1
        return out

    def undo_merge(self, tid):
        s = self.inv.get(tid)
        if tid in self.special or s is None or s not in self.parent:
            return None
        a, b = self.parent[s]
        if a in self.match and b in self.match:
            return [self.match[a], self.match[b]]
        return None

    def random_cut(self, tid, rng):
        s = self.inv.get(tid)
        if tid in self.special or s is None or len(s) < 2 or re.fullmatch(r"<0x[0-9A-F]{2}>", s):
            return None
        k = int(rng.integers(1, len(s)))
        try:
            return self._encode_segment(s[:k]) + self._encode_segment(s[k:])
        except ValueError:
            return None

    def chars(self, ids):
        out = []
        for t in ids:
            stack = [t]
            while stack:
                x = stack.pop(0)
                u = self.undo_merge(x)
                if u is None:
                    s = self.inv.get(x, "")
                    if len(s) > 1 and x not in self.special and not re.fullmatch(r"<0x[0-9A-F]{2}>", s):
                        try:
                            out.extend(self._encode_segment_chars(s))
                            continue
                        except ValueError:
                            pass
                    out.append(x)
                else:
                    stack = u + stack
        return out

    def _encode_segment_chars(self, s):
        out = []
        for ch in s:
            if ch in self.match:
                out.append(self.match[ch])
            else:
                out.extend(self._encode_segment(ch))
        return out

    def fragment(self, ids, ratio, mode, rng):
        ids = list(ids)
        if mode == "char":
            return self.chars(ids)
        target = int(round(len(ids) * ratio))
        stuck = 0
        while len(ids) < target and stuck < 50 * len(ids):
            k = int(rng.integers(len(ids)))
            new = self.undo_merge(ids[k]) if mode == "subword" else None
            if not new:
                new = self.random_cut(ids[k], rng)
            if not new or len(new) < 2:
                stuck += 1
                continue
            ids[k:k + 1] = new
        return ids

    def dropout(self, text, p):
        if self.spec["model"].get("type") != "BPE":
            return None
        if p not in self._dropout:
            from tokenizers import Tokenizer
            spec = json.loads(json.dumps(self.spec))
            spec["model"]["dropout"] = p
            spec["model"]["ignore_merges"] = False
            self._dropout[p] = Tokenizer.from_str(json.dumps(spec))
        return self._dropout[p].encode(text, add_special_tokens=False).ids

    def same_text(self, a, b):
        return self.tok.decode(a, skip_special_tokens=True) == self.tok.decode(b, skip_special_tokens=True)


def word_index(tok, ids, cjk=False):
    text = tok.decode(ids, skip_special_tokens=True)
    ends = [len(tok.decode(ids[:k + 1], skip_special_tokens=True).rstrip("\ufffd")) for k in range(len(ids))]
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S" if cjk else r"\S+", text)]
    idx, w = [], 0
    for e in ends:
        while w < len(spans) - 1 and spans[w][1] < e:
            w += 1
        idx.append(w)
    final = [k == len(idx) - 1 or idx[k + 1] != idx[k] for k in range(len(idx))]
    counts = np.bincount(idx) if idx else np.array([])
    pieces = [int(counts[i]) for i in idx]
    piece_index, prev, c = [], None, 0
    for i in idx:
        c = c + 1 if i == prev else 0
        piece_index.append(c)
        prev = i
    return idx, final, pieces, piece_index
