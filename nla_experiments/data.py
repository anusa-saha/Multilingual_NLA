import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

COLUMNS = ["passage_id", "token_index", "position", "token", "token_id", "word_index", "pieces", "piece_index",
           "word_final", "sentence_index", "sentence_aligned", "explanation", "explanation_complete"]


class Corpus:
    def __init__(self, model):
        self.model = model
        self.src = C.DATA / "greedy" / model
        self.cache = C.OUT / model / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        missing = [v for v in C.VARIANTS if not (self.src / f"explanations_{v}.jsonl").exists()]
        if missing:
            raise FileNotFoundError(f"{self.src}: missing explanations for {missing}")

    @lru_cache(maxsize=40)
    def tokens(self, variant):
        path = self.cache / f"tokens_{variant}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        rows = []
        with open(self.src / f"explanations_{variant}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rows.append({k: r.get(k) for k in COLUMNS} | {"char_start": r["char_span"][0], "char_end": r["char_span"][1]})
        df = pd.DataFrame(rows).sort_values(["passage_id", "token_index"]).reset_index(drop=True)
        rec = self.src / f"reconstructions_{variant}.jsonl"
        if rec.exists():
            m = pd.read_json(rec, lines=True)[["passage_id", "token_index", "mse", "cosine"]]
            df = df.merge(m, on=["passage_id", "token_index"], how="left")
        df["variant"] = variant
        df.to_parquet(path)
        return df

    @lru_cache(maxsize=40)
    def texts(self, variant):
        sents = pd.read_json(self.src / f"sentences_{variant}.jsonl", lines=True)
        sep = "" if variant.startswith(("zho", "jpn")) else " "
        return {int(pid): sep.join(g.sort_values("sentence_index").text) for pid, g in sents.groupby("passage_id")}

    @lru_cache(maxsize=40)
    def sentences(self, variant):
        return pd.read_json(self.src / f"sentences_{variant}.jsonl", lines=True)[["passage_id", "sentence_index", "text"]]

    def passage_ids(self, variant):
        df = self.tokens(variant)
        return {int(pid): g.token_id.astype(int).tolist() for pid, g in df.groupby("passage_id")}

    def first_position(self, variant):
        df = self.tokens(variant)
        return int((df.position - df.token_index).iloc[0])

    def subset(self, variant, passages=None, stride=None, min_pos=C.MIN_POS):
        passages = C.SUBSET_PASSAGES if passages is None else passages
        stride = C.TOKEN_STRIDE if stride is None else stride
        df = self.tokens(variant)
        df = df[(df.passage_id < passages) & (df.position >= min_pos)]
        return df[df.token_index % stride == 0].reset_index(drop=True)

    def all_subsets(self, variants=None, **kw):
        return pd.concat([self.subset(v, **kw) for v in (variants or C.VARIANTS)], ignore_index=True)

    def token_ratio(self):
        n = {v: len(self.tokens(v)) for v in C.VARIANTS}
        return {v: n[v] / n["eng_Latn"] for v in n}

    def greedy_fve(self, denom):
        out = {}
        for v in C.VARIANTS:
            df = self.tokens(v)
            d = df[(df.position >= C.TRAINED_POS) & df.explanation_complete.astype(bool)]
            out[v] = 1 - d.mse.mean() / denom if "mse" in d else np.nan
        return out


def language(variant):
    return C.VARIANTS[variant][0]


def script(variant):
    return C.VARIANTS[variant][1]


def group(variant):
    return C.VARIANTS[variant][2]


def label(variant):
    name, scr, grp = C.VARIANTS[variant]
    if variant == "srp_Cyrl":
        return "Serbian (Cyrillic)"
    if variant == "srp_Latn":
        return "Serbian (Latin)"
    if variant == "zho_Hans":
        return "Chinese (Simplified)"
    if variant == "zho_Hant":
        return "Chinese (Traditional)"
    return f"{name} (romanized)" if grp == "Romanized" else name
