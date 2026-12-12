import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/qwen7b")
d = root / "S00" / "data"
gen = pd.read_parquet(d / "gen_rows.parquet")
res = pd.read_parquet(d / "baseline_scored.parquet")
assert len(gen) == len(res)
a = gen.explanation.fillna("").str.strip().str.split().tolist()
b = res.explanation.fillna("").str.strip().str.split().tolist()


def prefix(x, y):
    n = 0
    for u, v in zip(x, y):
        if u != v:
            break
        n += 1
    return n


df = pd.DataFrame({"variant": gen.variant.values,
                   "same": [x == y for x, y in zip(a, b)],
                   "prefix_words": [prefix(x, y) for x, y in zip(a, b)],
                   "len_words": [len(x) for x in a],
                   "fve_new": res.fve.values if "fve" in res else np.nan,
                   "fve_orig": res.fve_original.values})
df["prefix_share"] = df.prefix_words / df.len_words.clip(lower=1)
df["fve_diff"] = df.fve_new - df.fve_orig
diff = df[~df.same]
print(f"rows {len(df)}  identical {df.same.mean():.3f}")
print(f"differing rows: first word differs {np.mean(diff.prefix_words == 0):.3f}  "
      f"median shared prefix {diff.prefix_words.median():.0f} words ({diff.prefix_share.median():.2f} of the original)")
print(f"paired FVE difference: mean {df.fve_diff.mean():+.4f}  sd {df.fve_diff.std():.4f}")
tab = df.groupby("variant").agg(identical=("same", "mean"), median_prefix=("prefix_words", "median"),
                                first_word_differs=("prefix_words", lambda s: float(np.mean(s == 0))),
                                fve_diff=("fve_diff", "mean")).round(3)
print(tab.to_string())
out = root / "S00" / "tables" / "replication_divergence.csv"
tab.to_csv(out)
print("saved", out)
