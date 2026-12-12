import zlib

import numpy as np
import pandas as pd
import torch

from .. import config as C
from ..evaluate import ci_table, paired_delta
from ..fragment import get_fragmenter, word_index
from ..models import DEVICE
from ..pipeline import Experiment
from .shared import baseline

RATIOS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0]
DROPOUT = [0.1, 0.25, 0.5]
CURVE_METRICS = [("fve", "FVE"), ("identify_top1", "English passage retrieved at rank 1"), ("final_exact", "Final-token claim exact"),
                 ("support", "Quote word support"), ("invented", "Quote invented"), ("names_language", "Names a language"),
                 ("language_correct", "Names English"), ("garbled", "Calls the text garbled"), ("foreign_script", "Foreign-script letters"),
                 ("hedge", "Hedging words")]


def _seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) + C.SEED


def fragment_passages(base, variant, passages, mode, value, tag):
    frag = get_fragmenter(base.tok)
    cjk = variant.startswith(("zho", "jpn"))
    out = []
    for pid, ids in passages.items():
        ids = [int(x) for x in ids]
        rng = np.random.default_rng(_seed(variant, pid, tag))
        if mode == "char":
            new = frag.fragment(ids, 0, "char", rng)
        elif mode == "dropout":
            new = frag.dropout(base.tok.decode(ids), value)
        else:
            new = frag.fragment(ids, value, mode, rng)
        if not new:
            continue
        ok = frag.same_text(ids, new)
        w, final, pieces, pidx = word_index(base.tok, new, cjk)
        out.append({"pid": pid, "ids": new, "orig_len": len(ids), "verified": ok, "word_index": w, "word_final": final,
                    "pieces": pieces, "piece_index": pidx})
    return out


def condition_rows(base, variant, frags, cond, n, rng):
    cand = [(k, t) for k, f in enumerate(frags) if f["verified"] for t in range(len(f["ids"])) if base.offset + t >= C.MIN_POS]
    pick = sorted(rng.choice(len(cand), size=min(n, len(cand)), replace=False)) if cand else []
    rows = []
    for c in pick:
        k, t = cand[c]
        f = frags[k]
        rows.append({"variant": variant, "passage_id": f["pid"], "token_index": t, "position": base.offset + t,
                     "token": base.tok.decode([f["ids"][t]]), "token_id": f["ids"][t], "word_index": f["word_index"][t],
                     "pieces": f["pieces"][t], "piece_index": f["piece_index"][t], "word_final": f["word_final"][t],
                     "ratio_actual": len(f["ids"]) / f["orig_len"], "cond": cond, "kidx": k})
    return pd.DataFrame(rows)


def extract(base, frags, rows, extra_wordfinal=False):
    """L-activations at the sampled rows (and optionally at every word-final token, for representation drift)."""
    positions = []
    for k, f in enumerate(frags):
        pos = sorted(set(rows.position[rows.kidx == k].tolist()))
        if extra_wordfinal:
            pos = sorted(set(pos) | {base.offset + t for t, fin in enumerate(f["word_final"]) if fin})
        positions.append(pos)
    hid = base.hidden([base.wrap(f["ids"]) for f in frags], [base.L], positions=positions)
    lookup = {(k, p): hid[k][base.L][i] for k, pos in enumerate(positions) for i, p in enumerate(pos)}
    vec = torch.stack([lookup[(r.kidx, r.position)] for r in rows.itertuples()]) if len(rows) else torch.zeros(0, base.d)
    wf = None
    if extra_wordfinal:
        recs, vs = [], []
        for k, f in enumerate(frags):
            for t, fin in enumerate(f["word_final"]):
                if fin:
                    recs.append({"passage_id": f["pid"], "word_index": f["word_index"][t]})
                    vs.append(lookup[(k, base.offset + t)])
        wf = (pd.DataFrame(recs), torch.stack(vs).bfloat16())
    return vec, wf


def english_passages(ctx):
    return {p: ids for p, ids in ctx.corpus.passage_ids("eng_Latn").items() if p < C.GEN_PASSAGES}


def natural_points(ctx):
    tab = pd.read_csv(ctx.run.out / "S00" / "tables" / "baseline_by_variant.csv")
    return tab


# ---------------------------------------------------------------- E01
E01 = Experiment("E01", "English forced into more, smaller tokens (subword undo and BPE-dropout)", after=["S00"])


def _conds_e01():
    return [(f"subword_{r:g}", "subword", r) for r in RATIOS] + [("char", "char", 0)] + [(f"dropout_{p:g}", "dropout", p) for p in DROPOUT]


@E01.step("base")
def acts(ctx, base):
    passages = english_passages(ctx)
    checks = []
    for cond, mode, value in _conds_e01():
        frags = fragment_passages(base, "eng_Latn", passages, mode, value, cond)
        if not frags:
            ctx.log(f"{cond}: not available for this tokenizer")
            continue
        rows = condition_rows(base, "eng_Latn", frags, cond, C.N_ENG, np.random.default_rng(_seed(cond)))
        vec, wf = extract(base, frags, rows, extra_wordfinal=True)
        rows["mode"], rows["value"] = mode, value
        ctx.add_job(cond, rows.drop(columns="kidx"), vec)
        ctx.save(f"seqs_{cond}", {"pids": [f["pid"] for f in frags], "ids": [f["ids"] for f in frags],
                                  "verified": [f["verified"] for f in frags]})
        ctx.save(f"wordfinal_{cond}", wf)
        checks.append({"cond": cond, "mode": mode, "value": value, "passages": len(frags), "verified": np.mean([f["verified"] for f in frags]),
                       "ratio_actual": np.mean([len(f["ids"]) / f["orig_len"] for f in frags])})
    ctx.table(pd.DataFrame(checks), "fragmentation_checks")


def frag_table(res):
    tab = ci_table(res, "cond")
    meta = res.groupby("cond").agg(mode=("mode", "first"), value=("value", "first"), ratio_actual=("ratio_actual", "mean")).reset_index()
    return tab.merge(meta, on="cond")


@E01.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    tab = ctx.table(frag_table(res), "english_fragmentation")
    pts = natural_points(ctx)
    curve = tab[tab["mode"] == "subword"]
    drop = tab[tab["mode"] == "dropout"]
    for m, lab in CURVE_METRICS:
        if m not in tab:
            continue
        ctx.plots.curve_points(curve, pts, "ratio_actual", m, ctx.fig(f"curve_{m}"), lo=f"{m}_lo", hi=f"{m}_hi", px="token_ratio",
                               title=f"{lab}: English split into more tokens vs real languages", xlabel="tokens per original English token", ylabel=lab)
    both = pd.concat([curve.assign(kind="undo merges"), drop.assign(kind="BPE-dropout")])
    for m, lab in CURVE_METRICS[:4]:
        ctx.plots.line(both, "ratio_actual", m, ctx.fig(f"dropout_vs_subword_{m}"), hue="kind", lo=f"{m}_lo", hi=f"{m}_hi",
                       title=f"{lab}: two ways of fragmenting English", xlabel="tokens per original English token", ylabel=lab)
    sl = []
    for m, _ in CURVE_METRICS:
        if m in curve and curve[m].notna().sum() > 2:
            c = curve[["ratio_actual", m]].dropna()
            b = np.polyfit(np.log2(c.ratio_actual), c[m], 1)[0] if c.ratio_actual.nunique() > 1 else np.nan
            ok = pts[[m, "token_ratio"]].dropna()
            ok = ok[ok.token_ratio > 0]
            b2 = np.polyfit(np.log2(ok.token_ratio), ok[m], 1)[0] if len(ok) > 2 and ok.token_ratio.nunique() > 1 else np.nan
            sl.append({"metric": m, "slope_per_doubling_english_fragmented": b, "slope_per_doubling_across_languages": b2})
    ctx.table(pd.DataFrame(sl), "slopes")
    s = pd.DataFrame(sl).melt(id_vars="metric", var_name="kind", value_name="slope")
    ctx.plots.grouped_bar(s, "metric", "kind", "slope", ctx.fig("slopes"), title="Change per doubling of tokens: fragmented English vs languages",
                          ylabel="change per doubling")


# ---------------------------------------------------------------- E02
E02 = Experiment("E02", "Kinds of splitting at matched token counts (merge undo, random cuts, characters)", after=["E01"])


@E02.step("base")
def acts(ctx, base):
    passages = english_passages(ctx)
    for r in (1.5, 2.0, 3.0):
        cond = f"random_{r:g}"
        frags = fragment_passages(base, "eng_Latn", passages, "random", r, cond)
        rows = condition_rows(base, "eng_Latn", frags, cond, C.N_ENG, np.random.default_rng(_seed(cond)))
        vec, _ = extract(base, frags, rows)
        rows["mode"], rows["value"] = "random", r
        ctx.add_job(cond, rows.drop(columns="kidx"), vec)


@E02.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    e1 = ctx.results(exp="E01")
    res = pd.concat([ctx.results(), e1[(e1["mode"] == "subword") & e1.value.isin([1.0, 1.5, 2.0, 3.0])], e1[e1["mode"] == "char"]])
    tab = frag_table(res)
    tab["ratio_label"] = tab.apply(lambda r: "char" if r["mode"] == "char" else f"x{r.value:g}", axis=1)
    ctx.table(tab, "split_kinds")
    for m, lab in CURVE_METRICS[:6]:
        ctx.plots.grouped_bar(tab, "ratio_label", "mode", m, ctx.fig(f"split_kinds_{m}"), lo=f"{m}_lo", hi=f"{m}_hi",
                              title=f"{lab} by kind of split", ylabel=lab, order=["x1", "x1.5", "x2", "x3", "char"])


# ---------------------------------------------------------------- E03
E03 = Experiment("E03", "English fragmented to each language's own token count", after=["E01"])


@E03.step("base")
def acts(ctx, base):
    ratio = ctx.corpus.token_ratio()
    targets = sorted({round(r * 20) / 20 for v, r in ratio.items() if v != "eng_Latn" and r > 1.05})
    passages = english_passages(ctx)
    for r in targets:
        cond = f"matched_{r:g}"
        frags = fragment_passages(base, "eng_Latn", passages, "subword", r, cond)
        rows = condition_rows(base, "eng_Latn", frags, cond, 150, np.random.default_rng(_seed(cond)))
        vec, _ = extract(base, frags, rows)
        rows["mode"], rows["value"] = "subword", r
        ctx.add_job(cond, rows.drop(columns="kidx"), vec)


@E03.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    tab = frag_table(res)
    pts = natural_points(ctx)
    pts["target"] = (pts.token_ratio * 20).round() / 20
    eng = pts[pts.variant == "eng_Latn"].iloc[0]
    rows = []
    for _, p in pts[pts.variant != "eng_Latn"].iterrows():
        m = tab[np.isclose(tab.value, p.target)]
        achieved = m.ratio_actual.iloc[0] if len(m) else 1.0
        r = {"variant": p.variant, "token_ratio": p.token_ratio, "english_ratio_achieved": achieved,
             "reachable": abs(achieved - p.token_ratio) / p.token_ratio <= 0.05}
        for k, _ in CURVE_METRICS[:4]:
            pred = m[k].iloc[0] if len(m) else eng[k]
            r[f"{k}_actual"], r[f"{k}_english_matched"] = p[k], pred
            gap_total = eng[k] - p[k]
            r[f"{k}_share_explained_by_tokens"] = (eng[k] - pred) / gap_total if abs(gap_total) > 1e-9 else np.nan
        rows.append(r)
    out = ctx.table(pd.DataFrame(rows), "matched_ratio")
    if (~out.reachable).any():
        ctx.log(f"English could not be split far enough to match: {out.variant[~out.reachable].tolist()} (excluded from the share summary)")
    for k, lab in CURVE_METRICS[:4]:
        ctx.plots.scatter(out, f"{k}_english_matched", f"{k}_actual", ctx.fig(f"matched_{k}"), diagonal=True,
                          title=f"{lab}: language vs English cut to the same token count", xlabel="English at the same token ratio", ylabel="the language itself")
        o = out.assign(gap=out[f"{k}_actual"] - out[f"{k}_english_matched"])
        ctx.plots.bar(o, "variant", "gap", ctx.fig(f"gap_beyond_tokens_{k}"), title=f"{lab}: gap left after matching token count (negative = worse than English)",
                      ylabel="language minus matched English", ref=0)
    ok = out[out.reachable]
    summ = pd.DataFrame([{"metric": k, "median_share_explained": ok[f"{k}_share_explained_by_tokens"].clip(-1, 2).median(),
                          "languages_used": len(ok), "languages_unreachable": int((~out.reachable).sum())} for k, _ in CURVE_METRICS[:4]])
    ctx.table(summ, "share_explained_summary")


# ---------------------------------------------------------------- E04
E04 = Experiment("E04", "What fragmentation does to the base model: bits, logit and tuned lens at the NLA layer, representation drift", after=["E01", "E21"])


def _bits(base, seqs, translator):
    """Per passage: total bits, and next-token accuracy from the final layer, the logit lens at L and the tuned lens at L."""
    last, L = base.n_layers - 1, base.L
    W, b = (x.to(DEVICE) for x in translator)

    def fn(items, store, ids, mask):
        res = []
        for j, (_, s, _) in enumerate(items):
            n = len(s) - 1
            tgt = ids[j, 1:n + 1]
            hL = store[L][j, :n].float()
            heads = {"final": store[last][j, :n], "lens": hL, "tuned": hL + hL @ W + b}
            out = {}
            for name, h in heads.items():
                lp, top = [], []
                for a in range(0, n, 256):
                    z = base.logits_from_resid(h[a:a + 256]).log_softmax(-1)
                    lp.append(z.gather(-1, tgt[a:a + 256, None]).squeeze(-1))
                    top.append(z.argmax(-1))
                out[name] = (torch.cat(lp).cpu(), torch.cat(top).cpu())
            res.append(out)
        return res
    rows = []
    for s, r in zip(seqs, base.map(seqs, (L, last), fn)):
        tgt = torch.tensor(s[1:])
        keep = torch.arange(len(tgt)) >= max(base.offset, C.MIN_POS - 1)
        rec = {"bits": float(-r["final"][0][base.offset:].sum() / np.log(2))}
        for name in ("final", "lens", "tuned"):
            rec[f"{name}_acc"] = float((r[name][1] == tgt)[keep].float().mean())
        rec["lens_logp"] = float(r["lens"][0][keep].mean())
        rec["tuned_logp"] = float(r["tuned"][0][keep].mean())
        rows.append(rec)
    return rows


@E04.step("base")
def bits(ctx, base):
    tr = ctx.load("translator_L", exp="E21")
    recs = []
    for cond, mode, value in _conds_e01():
        if not ctx.has(f"seqs_{cond}", exp="E01"):
            continue
        s = ctx.load(f"seqs_{cond}", exp="E01")
        for pid, ok, r in zip(s["pids"], s["verified"], _bits(base, [base.wrap(x) for x in s["ids"]], tr)):
            recs.append({"cond": cond, "mode": mode, "value": value, "passage_id": pid, "verified": ok, **r})
    nat = []
    for v in C.VARIANTS:
        ps = {p: ids for p, ids in ctx.corpus.passage_ids(v).items() if p < C.GEN_PASSAGES}
        for pid, r in zip(ps, _bits(base, [base.wrap(x) for x in ps.values()], tr)):
            nat.append({"variant": v, "passage_id": pid, **r})
    ctx.save("bits_fragmented", pd.DataFrame(recs))
    ctx.save("bits_natural", pd.DataFrame(nat))
    ref = ctx.load("wordfinal_subword_1", exp="E01")
    rdf = ref[0].assign(i=np.arange(len(ref[0])))
    drift = []
    for cond, mode, value in _conds_e01():
        if not ctx.has(f"wordfinal_{cond}", exp="E01"):
            continue
        df, vec = ctx.load(f"wordfinal_{cond}", exp="E01")
        m = df.assign(j=np.arange(len(df))).merge(rdf, on=["passage_id", "word_index"])
        cos = torch.nn.functional.cosine_similarity(vec[m.j.values].float(), ref[1][m.i.values].float(), dim=-1)
        drift.append({"cond": cond, "mode": mode, "value": value, "cos_to_unsplit": float(cos.mean()), "cos_sd": float(cos.std()), "n_words": len(m)})
    ctx.save("drift", pd.DataFrame(drift))


@E04.step("cpu")
def analyze(ctx, _):
    fr, nat, drift = ctx.load("bits_fragmented"), ctx.load("bits_natural"), ctx.load("drift")
    checks = pd.read_csv(ctx.run.out / "E01" / "tables" / "fragmentation_checks.csv")
    cols = ["bits", "final_acc", "lens_acc", "tuned_acc", "lens_logp", "tuned_logp"]
    g = fr[fr.verified].groupby(["cond", "mode", "value"])[cols].mean().reset_index()
    g = g.merge(checks[["cond", "ratio_actual"]], on="cond").merge(drift[["cond", "cos_to_unsplit"]], on="cond", how="left")
    ctx.table(g, "fragmented")
    n = nat.groupby("variant")[cols].mean().reset_index()
    n["token_ratio"] = n.variant.map(ctx.corpus.token_ratio())
    ctx.table(n, "natural")
    curve = g[g["mode"] == "subword"]
    for m, lab in [("bits", "Bits per passage (same content)"), ("final_acc", "Next-token accuracy (final layer)"),
                   ("lens_acc", f"Next-token accuracy read from layer {ctx.L} (logit lens)"),
                   ("tuned_acc", f"Next-token accuracy read from layer {ctx.L} (tuned lens)")]:
        ctx.plots.curve_points(curve, n, "ratio_actual", m, ctx.fig(m), px="token_ratio", title=lab, xlabel="tokens per English token", ylabel=lab)
    ctx.plots.line(g[g["mode"] != "char"], "ratio_actual", "cos_to_unsplit", ctx.fig("drift"), hue="mode",
                   title=f"Layer-{ctx.L} state at word ends vs the unsplit word", xlabel="tokens per English token", ylabel="cosine to unsplit")


# ---------------------------------------------------------------- E05
E05 = Experiment("E05", "How explanations change when English is fragmented", after=["E01"])

CLASSES = ["exact", "more_of_word", "smaller_piece", "other", "no_claim", "no_letters_or_partial"]


@E05.step("cpu")
def analyze(ctx, _):
    res = ctx.results(exp="E01")
    base = baseline(ctx)
    share = lambda df, by: pd.crosstab(df[by], df.final_class, normalize="index").reindex(columns=CLASSES, fill_value=0).reset_index()
    fc = share(res, "cond")
    ctx.table(fc, "final_class_fragmented")
    order = [c for c in [f"subword_{r:g}" for r in RATIOS] + ["char"] + [f"dropout_{p:g}" for p in DROPOUT] if c in set(fc.cond)]
    ctx.plots.stacked(fc, "cond", CLASSES, ctx.fig("final_class_fragmented"), title="What the final-token sentence names (fragmented English)", order=order)
    fn = share(base, "variant")
    ctx.table(fn, "final_class_languages")
    ctx.plots.stacked(fn, "variant", CLASSES, ctx.fig("final_class_languages"), title="What the final-token sentence names (each language)",
                      order=list(C.VARIANTS))
    ln = pd.crosstab(res.cond, res.language_named.fillna("none"), normalize="index")
    top = ln.mean().sort_values(ascending=False).index[:7].tolist()
    ln = ln[top].reset_index()
    ctx.table(ln, "language_named_fragmented")
    ctx.plots.stacked(ln, "cond", top, ctx.fig("language_named_fragmented"), title="Language the explanation names (fragmented English)", order=order)
    multi = pd.concat([res[res["mode"] == "subword"].assign(source="English, fragmented"), base[base.variant != "eng_Latn"].assign(source="other languages")])
    multi = multi[multi.pieces > 1].copy()
    multi["piece_pos"] = np.where(multi.piece_index == 0, "first", np.where(multi.piece_index == multi.pieces - 1, "last", "middle"))
    t = ci_table(multi, ["source", "piece_pos"], ["final_exact", "fve", "identify_top1"])
    ctx.table(t, "by_piece_position")
    for m in ["final_exact", "fve", "identify_top1"]:
        ctx.plots.grouped_bar(t, "piece_pos", "source", m, ctx.fig(f"piece_position_{m}"), lo=f"{m}_lo", hi=f"{m}_hi",
                              title=f"{m} by position of the token inside its word (words of 2+ tokens)", order=["first", "middle", "last"])


# ---------------------------------------------------------------- E06
E06 = Experiment("E06", "Real languages split further, and word-pooled activations", after=["S00"])
V6 = ["hin_Deva", "rus_Cyrl", "ben_Beng", "tam_Taml", "arb_Arab", "zho_Hans"]


@E06.step("base")
def acts(ctx, base):
    for v in V6:
        passages = {p: ids for p, ids in ctx.corpus.passage_ids(v).items() if p < C.GEN_PASSAGES}
        for r in (1.0, 1.5, 2.0):
            cond = f"{v}_x{r:g}"
            frags = fragment_passages(base, v, passages, "subword", r, cond)
            rows = condition_rows(base, v, frags, cond, 120, np.random.default_rng(_seed(cond)))
            if r == 1.0:
                positions = [list(range(base.offset, base.offset + len(f["ids"]))) for f in frags]
                hid = base.hidden([base.wrap(f["ids"]) for f in frags], [base.L], positions=positions)
                vec = torch.stack([hid[x.kidx][base.L][x.token_index] for x in rows.itertuples()])
                cand = [(k, t) for k, f in enumerate(frags) for t in range(len(f["ids"]))
                        if f["word_final"][t] and f["pieces"][t] > 1 and base.offset + t >= C.MIN_POS]
                rng = np.random.default_rng(_seed(v, "pool"))
                pick = [cand[i] for i in sorted(rng.choice(len(cand), size=min(120, len(cand)), replace=False))]
                prow, plain, pooled = [], [], []
                for k, t in pick:
                    f = frags[k]
                    w = f["word_index"][t]
                    idx = [i for i in range(len(f["ids"])) if f["word_index"][i] == w]
                    plain.append(hid[k][base.L][t])
                    pooled.append(hid[k][base.L][idx].mean(0))
                    prow.append({"variant": v, "passage_id": f["pid"], "token_index": t, "position": base.offset + t, "token": base.tok.decode([f["ids"][t]]),
                                 "token_id": f["ids"][t], "word_index": w, "pieces": f["pieces"][t], "piece_index": f["piece_index"][t], "word_final": True})
                if prow:
                    prow = pd.DataFrame(prow)
                    ctx.add_job(f"{v}_wordfinal_plain", prow.assign(cond_kind="plain"), torch.stack(plain))
                    ctx.add_job(f"{v}_wordfinal_pooled", prow.assign(cond_kind="pooled"), torch.stack(pooled), gold=torch.stack(plain))
            else:
                vec, _ = extract(base, frags, rows)
            rows["factor"] = r
            ctx.add_job(cond, rows.drop(columns="kidx"), vec)


@E06.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    fr = res[res.cond.str.contains("_x")].copy()
    fr["factor"] = fr.cond.str.extract(r"_x([\d.]+)$")[0].astype(float)
    tab = ci_table(fr, ["variant", "factor"])
    tab = tab.merge(fr.groupby(["variant", "factor"]).ratio_actual.mean().reset_index(), on=["variant", "factor"])
    ctx.table(tab, "fragmented_languages")
    for m, lab in CURVE_METRICS[:4]:
        ctx.plots.line(tab, "ratio_actual", m, ctx.fig(f"split_further_{m}"), hue="variant", lo=f"{m}_lo", hi=f"{m}_hi",
                       title=f"{lab} when each language is split further", xlabel="tokens per original token (achieved)", ylabel=lab)
    d = []
    for v in V6:
        a, b = res[res.cond == f"{v}_wordfinal_plain"], res[res.cond == f"{v}_wordfinal_pooled"]
        if not len(a) or not len(b):
            continue
        for m, _ in CURVE_METRICS[:4]:
            mean, lo, hi = paired_delta(a, b, ["variant", "passage_id", "token_index"], m)
            d.append({"variant": v, "metric": m, "delta": mean, "lo": lo, "hi": hi})
    d = ctx.table(pd.DataFrame(d), "word_pooling_delta")
    for m, lab in CURVE_METRICS[:4]:
        ctx.plots.bar(d[d.metric == m], "variant", "delta", ctx.fig(f"word_pooling_{m}"), lo="lo", hi="hi",
                      title=f"{lab}: pooled word vector minus last-piece vector", ylabel="change", ref=0)
