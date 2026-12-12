import numpy as np
import pandas as pd
import torch

from .. import config as C
from ..evaluate import ci_table
from ..pipeline import Experiment

S = Experiment("S00", "Shared activations, regenerated greedy baseline and replication check")

KEEP = ["variant", "passage_id", "token_index", "position", "token", "token_id", "word_index", "pieces", "piece_index",
        "word_final", "sentence_index", "sentence_aligned", "mse", "cosine", "explanation", "explanation_complete"]


def _pick(df, n, rng):
    return df.iloc[rng.choice(len(df), size=min(n, len(df)), replace=False)]


def _word_text(tok, g):
    """Full word and word-so-far strings for each token row of one passage (decoded from token ids)."""
    words, sofar = {}, []
    ids = g.token_id.astype(int).tolist()
    widx = g.word_index.tolist()
    groups = {}
    for i, w in enumerate(widx):
        groups.setdefault(w, []).append(i)
    for w, idx in groups.items():
        words[w] = tok.decode([ids[i] for i in idx]).strip()
    for i, w in enumerate(widx):
        start = groups[w][0]
        sofar.append(tok.decode(ids[start:i + 1]).strip())
    return [words[w] for w in widx], sofar


@S.step("base")
def acts(ctx, base):
    rng = np.random.default_rng(C.SEED)
    corpus, L, nl, d = ctx.corpus, ctx.L, base.n_layers, base.d
    assert d == ctx.d, (d, ctx.d)
    variants = list(C.VARIANTS)
    fit_rows, gen_rows, lay_rows = [], [], []
    for v in variants:
        df = corpus.tokens(v)
        off = (df.position - df.token_index).unique()
        assert len(off) == 1 and off[0] == base.offset, f"{v}: position offset {off} != tokenizer prefix {base.offset}"
        ok = df.position >= C.MIN_POS
        fit_rows.append(_pick(df[ok & (df.passage_id >= C.GEN_PASSAGES)], C.SAMPLE_PER_VARIANT, rng).assign(variant=v))
        gen_rows.append(_pick(df[ok & (df.passage_id < C.GEN_PASSAGES)], C.GEN_PER_VARIANT, rng).assign(variant=v))
        lay_rows.append(_pick(df[ok & (df.passage_id >= C.GEN_PASSAGES)], C.LAYER_PER_VARIANT, rng).assign(variant=v))
    fit, gen, lay = (pd.concat(x, ignore_index=True)[[c for c in KEEP if c in x[0]]] for x in (fit_rows, gen_rows, lay_rows))
    for name, tab in (("gen", gen), ("lay", lay)):
        w = []
        for (v, p), g in tab.groupby(["variant", "passage_id"], sort=False):
            full = corpus.tokens(v)
            full = full[full.passage_id == p]
            ww, ss = _word_text(base.tok, full)
            m = dict(zip(full.token_index, zip(ww, ss)))
            w.extend((g.index[i], m[t][0], m[t][1]) for i, t in enumerate(g.token_index))
        idx = [x[0] for x in w]
        tab.loc[idx, "word"] = [x[1] for x in w]
        tab.loc[idx, "word_so_far"] = [x[2] for x in w]

    seqs, keys = [], []
    for vi, v in enumerate(variants):
        for p, ids in corpus.passage_ids(v).items():
            seqs.append(base.wrap(ids))
            keys.append((vi, p))
    want = {}
    for kind, tab in (("fit", fit), ("gen", gen), ("lay", lay)):
        for i, r in enumerate(tab.itertuples()):
            want.setdefault((variants.index(r.variant), r.passage_id), []).append((kind, i, int(r.position)))

    ctx.path("data").mkdir(exist_ok=True)
    fitv = torch.zeros(len(fit), d, dtype=torch.bfloat16)
    genv = torch.zeros(len(gen), d, dtype=torch.bfloat16)
    layv = np.lib.format.open_memmap(ctx.path("data/lay_vecs.npy"), mode="w+", dtype=np.float32, shape=(nl, len(lay), d))
    pmeans = np.lib.format.open_memmap(ctx.path("data/pmeans.npy"), mode="w+", dtype=np.float32, shape=(nl, len(variants), 100, d))
    msum = torch.zeros(len(variants), d, dtype=torch.float64)
    mcnt = torch.zeros(len(variants))
    layers = tuple(range(nl))

    def fn(items, store, ids, mask):
        for j, (i, s, _) in enumerate(items):
            vi, p = keys[i]
            n = len(s)
            a = C.MIN_POS if n > C.MIN_POS + 1 else 0
            stack = torch.stack([store[l][j, a:n] for l in layers], 0).float()
            pmeans[:, vi, p] = stack.mean(1).cpu().numpy()
            if p >= C.GEN_PASSAGES:
                msum[vi] += stack[L].sum(0).double().cpu()
                mcnt[vi] += stack.shape[1]
            for kind, row, pos in want.get((vi, p), []):
                if kind == "fit":
                    fitv[row] = store[L][j, pos].bfloat16().cpu()
                elif kind == "gen":
                    genv[row] = store[L][j, pos].bfloat16().cpu()
                else:
                    layv[:, row] = torch.stack([store[l][j, pos] for l in layers]).float().cpu().numpy()
        return [None] * len(items)

    base.map(seqs, layers, fn)
    layv.flush()
    pmeans.flush()
    means = {v: (msum[i] / mcnt[i]).float() for i, v in enumerate(variants)}
    means["_global"] = torch.stack([means[v] for v in variants]).mean(0)
    lay = lay.copy()
    nxt = []
    for r in lay.itertuples():
        ids = corpus.passage_ids(r.variant)[r.passage_id]
        nxt.append(int(ids[r.token_index + 1]) if r.token_index + 1 < len(ids) else -1)
    lay["next_id"] = nxt
    ctx.save("fit_rows", fit)
    ctx.save("fit_vecs", fitv)
    ctx.save("gen_rows", gen)
    ctx.save("gen_vecs", genv)
    ctx.save("lay_rows", lay)
    ctx.save("means", means)
    ctx.save("info.json", {"n_layers": nl, "d": d, "L": L, "offset": base.offset, "n_heads": base.n_heads, "head_dim": base.head_dim})
    ctx.add_job("baseline", gen.drop(columns=["explanation", "explanation_complete"]), genv.float())


@S.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results("baseline")
    gen = ctx.load("gen_rows")
    assert len(res) == len(gen)
    orig_expl = gen.explanation.fillna("").str.strip().values
    res["same_as_original"] = res.explanation.fillna("").str.strip().values == orig_expl
    res["fve_original"] = 1 - gen.mse.values / ctx.spec["denom"]
    ctx.save("baseline_scored", res)
    tab = ci_table(res, "variant")
    tab["fve_original"] = res.groupby("variant").fve_original.mean().reindex(tab.variant).values
    tab["same_as_original"] = res.groupby("variant").same_as_original.mean().reindex(tab.variant).values
    tab["token_ratio"] = tab.variant.map(ctx.corpus.token_ratio())
    tab["group"] = tab.variant.map(lambda v: C.VARIANTS[v][2])
    ctx.table(tab, "baseline_by_variant")
    p = ctx.plots
    p.bar(tab, "variant", "same_as_original", ctx.fig("replication_exact_match"), title="Regenerated explanation identical to the original greedy run",
          ylabel="share of explanations")
    p.scatter(tab, "fve_original", "fve", ctx.fig("replication_fve"), diagonal=True, fit=True,
              title="FVE: original files vs this pipeline", xlabel="FVE (original run)", ylabel="FVE (this pipeline)")
    for m, lab in [("fve", "FVE"), ("identify_top1", "English passage retrieved at rank 1"), ("final_exact", "Final-token claim exact"),
                   ("own_script_quote", "Quote in the passage's own script"), ("language_correct", "Language named correctly"),
                   ("names_language", "Names a language"), ("invented", "Quote invented (<30% word support)"),
                   ("foreign_script", "Any foreign-script letters"), ("religious_frame", "Religious framing"), ("support", "Quote word support")]:
        p.bar(tab, "variant", m, ctx.fig(f"baseline_{m}"), lo=f"{m}_lo", hi=f"{m}_hi", title=f"{lab} (n = {int(tab.n.median())} tokens per language)", ylabel=lab)
    p.scatter(tab, "token_ratio", "fve", ctx.fig("baseline_fve_vs_token_ratio"), fit=True, title="FVE against tokens per English token",
              xlabel="token ratio to English", ylabel="FVE")


def gen_sample(ctx, variants=None, n=None):
    rows = ctx.shared("gen_rows")
    vecs = ctx.shared("gen_vecs").float()
    keep = np.ones(len(rows), bool) if variants is None else rows.variant.isin(variants).to_numpy(copy=True)
    if n is not None:
        keep = keep & (rows.groupby("variant").cumcount() < n).to_numpy()
    idx = np.flatnonzero(keep)
    return rows.iloc[idx].drop(columns=["explanation", "explanation_complete"], errors="ignore").reset_index(drop=True), vecs[idx]


def baseline(ctx, variants=None, n=None):
    res = ctx.shared("baseline_scored")
    keep = np.ones(len(res), bool) if variants is None else res.variant.isin(variants).to_numpy(copy=True)
    if n is not None:
        keep = keep & (res.groupby("variant").cumcount() < n).to_numpy()
    return res[keep].reset_index(drop=True)


def fit_sample(ctx):
    return ctx.shared("fit_rows"), ctx.shared("fit_vecs").float()


def means(ctx):
    return ctx.shared("means")


def info(ctx):
    return ctx.shared("info.json")


def layer_sample(ctx):
    return ctx.shared("lay_rows"), np.load(ctx.run.out / "S00" / "data" / "lay_vecs.npy", mmap_mode="r")


def passage_means(ctx):
    return np.load(ctx.run.out / "S00" / "data" / "pmeans.npy", mmap_mode="r")


def lda_basis(ctx, k=None, labels="variant"):
    from ..linalg import lda
    rows, X = fit_sample(ctx)
    y = pd.factorize(rows.variant.map(lambda v: C.VARIANTS[v][1]) if labels == "script" else rows.variant)[0]
    name = f"lda_{labels}_{k or 'all'}"
    if ctx.has(name, exp="S00"):
        return ctx.shared(name)
    Q = lda(X, y, k)
    torch.save(Q, ctx.run.out / "S00" / "data" / f"{name}.pt")
    return Q
