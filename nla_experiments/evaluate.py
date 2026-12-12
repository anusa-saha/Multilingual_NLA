import numpy as np
import pandas as pd

from . import config as C
from . import text as T
from .linalg import cluster_ci


class Evaluator:
    def __init__(self, corpus):
        self.corpus = corpus
        self.passages = {(v, p): t for v in C.VARIANTS for p, t in corpus.texts(v).items()}
        self.english = T.EnglishIndex(corpus.texts("eng_Latn"))

    def score(self, df):
        if len(df) == 0:
            return df
        passages = dict(self.passages)
        if "ptext" in df:
            passages.update({(r.variant, r.passage_id): r.ptext for r in df.itertuples() if isinstance(r.ptext, str)})
        if "token" not in df:
            df = df.assign(token="")
        out = T.metrics(df, passages)
        pids = out.passage_id.astype(int).tolist()
        ok = [p in self.english.pos for p in pids]
        rank = np.full(len(out), np.nan)
        if any(ok):
            idx = np.flatnonzero(ok)
            rank[idx] = self.english.rank(out.explanation.iloc[idx].tolist(), [pids[i] for i in idx])
        out["identify_rank"] = rank
        out["identify_top1"] = np.where(np.isnan(rank), np.nan, rank <= 1)
        out["identify_top5"] = np.where(np.isnan(rank), np.nan, rank <= 5)
        return out


METRICS = ["fve", "support", "invented", "own_script_quote", "foreign_quote", "latin_quote", "has_quote", "names_language", "language_correct",
           "final_exact", "identify_top1", "identify_top5", "garbled", "religious_frame", "religion_any", "south_asia",
           "foreign_script", "hedge", "complete", "n_words"]


def ci_table(df, by, cols=None, cluster="passage_id"):
    cols = [c for c in (cols or METRICS) if c in df]
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip([by] if isinstance(by, str) else by, key))
        r["n"] = len(g)
        cl = (g["variant"].astype(str) + ":" + g[cluster].astype(str)).values if cluster in g else np.arange(len(g))
        for c in cols:
            m, lo, hi = cluster_ci(pd.to_numeric(g[c], errors="coerce").values, cl)
            r[c], r[c + "_lo"], r[c + "_hi"] = m, lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def paired_delta(a, b, keys, col, cluster="passage_id"):
    """Mean of b[col] - a[col] over rows matched on keys, with a cluster bootstrap CI."""
    m = a[keys + [col]].merge(b[keys + [col]], on=keys, suffixes=("_a", "_b"))
    num = lambda x: pd.to_numeric(x, errors="coerce").astype(float)
    d = num(m[col + "_b"]) - num(m[col + "_a"])
    cl = (m["variant"].astype(str) + ":" + m[cluster].astype(str)).values if "variant" in keys else m[cluster].values
    return cluster_ci(d.values, cl)
