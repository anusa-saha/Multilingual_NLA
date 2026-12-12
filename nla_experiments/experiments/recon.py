import numpy as np
import pandas as pd
import torch

from .. import config as C
from .. import text as T
from ..evaluate import ci_table
from ..models import DEVICE, mse, normalize
from ..pipeline import Experiment
from .language import VARIANTS
from .shared import baseline, gen_sample, lda_basis, means

OTHER = {"Devanagari": ("Russian", "Cyrillic"), "Cyrillic": ("Hindi", "Devanagari"), "Arabic": ("Hindi", "Devanagari"), "Bengali": ("Russian", "Cyrillic"),
         "Tamil": ("Russian", "Cyrillic"), "Sinhala": ("Russian", "Cyrillic"), "Han": ("Hindi", "Devanagari"), "Japanese": ("Hindi", "Devanagari"),
         "Hangul": ("Hindi", "Devanagari"), "Latin": ("Hindi", "Devanagari")}


def replace_language(e, named, new):
    return T.LANG_RX[named].sub(new, e) if named in T.LANG_RX else None


def replace_first_quote(e, new):
    qs = T.claimed_quotes(e)
    if not qs:
        return None
    for o, c in (('"', '"'), ("“", "”"), ("「", "」")):
        s = f"{o}{qs[0]}{c}"
        if s in e:
            return e.replace(s, f'"{new}"', 1)
    return None


def window_text(corpus, base_tok, v, pid, ti, words=8):
    tok = corpus.tokens(v)
    t = tok[tok.passage_id == pid].sort_values("token_index")
    w = int(t[t.token_index == ti].word_index.iloc[0])
    ids = t[(t.word_index > w - words) & (t.token_index <= ti)].token_id.astype(int).tolist()
    return base_tok.decode(ids).strip()


# ---------------------------------------------------------------- E42
E42 = Experiment("E42", "What the reconstructor relies on: editing explanations and re-reconstructing", after=["S00"])
EDITS = ["original", "no_quotes", "wrong_language", "swapped_quote", "true_window_quote", "english_sentence_quote", "no_final_sentence"]


@E42.step("ar")
def edits(ctx, ar):
    from transformers import AutoTokenizer
    btok = AutoTokenizer.from_pretrained(ctx.spec["base"])
    res = baseline(ctx).groupby("variant").head(60).reset_index(drop=True)
    grows, G = gen_sample(ctx)
    keymap = {(r.variant, r.passage_id, r.token_index): i for i, r in enumerate(grows.itertuples())}
    gold = G[[keymap[(r.variant, r.passage_id, r.token_index)] for r in res.itertuples()]]
    eng_sent = ctx.corpus.sentences("eng_Latn").set_index(["passage_id", "sentence_index"]).text
    langs = [l for l in T.LANG_RX if l != "English"]
    texts = {k: [] for k in EDITS}
    firstq = [(T.claimed_quotes(x) or [None])[0] for x in res.explanation]
    for i, r in enumerate(res.itertuples()):
        e = T.as_str(r.explanation)
        same = [q for q, v in zip(firstq, res.variant) if v == r.variant and q and q != firstq[i]]
        other_q = same[i % len(same)] if firstq[i] and same else None
        named = r.language_named
        texts["original"].append(e)
        texts["no_quotes"].append(T.QUOTE_ANY.sub('""', e))
        texts["wrong_language"].append(replace_language(e, named, langs[(langs.index(named) + 7) % len(langs)] if named in langs else "Hindi") if named else None)
        texts["swapped_quote"].append(replace_first_quote(e, other_q) if other_q else None)
        texts["true_window_quote"].append(replace_first_quote(e, window_text(ctx.corpus, btok, r.variant, r.passage_id, r.token_index)))
        s = eng_sent.get((r.passage_id, r.sentence_index))
        texts["english_sentence_quote"].append(replace_first_quote(e, " ".join(s.split()[:12])) if isinstance(s, str) else None)
        texts["no_final_sentence"].append("\n\n".join(p for p in e.split("\n\n") if "inal token" not in p) if "inal token" in e else None)
    out = []
    for k, lst in texts.items():
        idx = [i for i, t in enumerate(lst) if t is not None]
        if not idx:
            continue
        rec = ar.reconstruct([lst[i] for i in idx])
        m = mse(rec, gold[idx], ar.scale).numpy()
        for j, i in enumerate(idx):
            out.append({"variant": res.variant[i], "passage_id": res.passage_id[i], "token_index": res.token_index[i], "edit": k,
                        "fve": 1 - m[j] / ctx.spec["denom"]})
    ctx.save("fve", pd.DataFrame(out))


@E42.step("cpu")
def analyze(ctx, _):
    df = ctx.load("fve")
    orig = df[df.edit == "original"][["variant", "passage_id", "token_index", "fve"]].rename(columns={"fve": "fve_orig"})
    d = df[df.edit != "original"].merge(orig, on=["variant", "passage_id", "token_index"])
    d["delta_fve"] = d.fve - d.fve_orig
    d["group"] = d.variant.map(lambda v: C.VARIANTS[v][2])
    t = ci_table(d, ["edit", "group"], ["delta_fve"])
    ctx.table(t, "delta_by_edit_group")
    ctx.plots.grouped_bar(t, "edit", "group", "delta_fve", ctx.fig("delta_by_edit"), lo="delta_fve_lo", hi="delta_fve_hi",
                          title="Change in FVE when the explanation is edited before reconstruction", ylabel="ΔFVE")
    pv = d.groupby(["variant", "edit"]).delta_fve.mean().unstack().reindex(VARIANTS)
    ctx.plots.heatmap(pv.values, VARIANTS, list(pv.columns), ctx.fig("delta_heatmap"), center=0, fmt=".2f", title="ΔFVE by language and edit")


# ---------------------------------------------------------------- E43
E43 = Experiment("E43", "Integrated gradients through the reconstructor: which explanation parts carry language vs content", after=["S00"])


@E43.step("ar")
def integrated(ctx, ar):
    res = baseline(ctx).groupby("variant").head(C.GRAD_ROWS * 2).reset_index(drop=True)
    grows, G = gen_sample(ctx)
    keymap = {(r.variant, r.passage_id, r.token_index): i for i, r in enumerate(grows.itertuples())}
    gold = G[[keymap[(r.variant, r.passage_id, r.token_index)] for r in res.itertuples()]]
    Q = lda_basis(ctx, 30)
    mu = means(ctx)["_global"]
    s0 = ar.template.index("{explanation}")
    emb_layer = ar.backbone.get_input_embeddings()
    steps = 16
    al = ((torch.arange(steps) + 0.5) / steps).to(DEVICE)[:, None, None]
    out = []
    for r, g in zip(res.itertuples(), gold):
        e = T.as_str(r.explanation)
        if not e:
            continue
        gc = g - mu
        gl = (gc @ Q) @ Q.T
        dirs = {"language": gl / gl.norm().clamp_min(1e-8), "content": (gc - gl) / (gc - gl).norm().clamp_min(1e-8)}
        enc = ar.encode([e], offsets=True)
        off = enc.offset_mapping[0].tolist()
        inside = torch.tensor([s0 <= a < s0 + len(e) for a, b in off], device=DEVICE)
        parts = T.token_parts(e, [(a - s0, b - s0) for a, b in off])
        with torch.no_grad():
            emb = emb_layer(enc.input_ids).float()
        emb0 = emb * (~inside)[None, :, None]
        for name, u in dirs.items():
            u = u.to(DEVICE)
            gsum = torch.zeros_like(emb[0])
            for a0 in range(0, steps, max(1, ar.gbs)):
                x = (emb0 + al[a0:a0 + ar.gbs] * (emb - emb0)).to(emb_layer.weight.dtype).requires_grad_(True)
                with torch.enable_grad():
                    rec = ar.from_embeds(x, enc.attention_mask.expand(len(x), -1))
                    (rec @ u).sum().backward()
                gsum += x.grad.float().sum(0)
            attr = ((emb - emb0)[0] * gsum / steps).sum(-1)
            for part in ["frame", "quote", "context", "final"]:
                m = torch.tensor([p == part for p in parts], device=DEVICE) & inside
                out.append({"variant": r.variant, "passage_id": r.passage_id, "token_index": r.token_index, "target": name, "part": part,
                            "abs_attr": float(attr[m].abs().sum()), "attr": float(attr[m].sum()), "n_tokens": int(m.sum())})
    ctx.save("ig", pd.DataFrame(out))


@E43.step("cpu")
def analyze(ctx, _):
    df = ctx.load("ig")
    tot = df.groupby(["variant", "passage_id", "token_index", "target"]).abs_attr.transform("sum")
    df["share"] = df.abs_attr / tot.clip(lower=1e-12)
    df["group"] = df.variant.map(lambda v: C.VARIANTS[v][2])
    t = ci_table(df, ["target", "part"], ["share"])
    ctx.table(t, "share_by_part")
    ctx.plots.grouped_bar(t, "part", "target", "share", ctx.fig("share_by_part"), lo="share_lo", hi="share_hi", order=["frame", "context", "quote", "final"],
                          title="Share of reconstructor attribution by explanation part, for the language and the content directions", ylabel="share of |attribution|")
    g = ci_table(df[df.target == "language"], ["group", "part"], ["share"])
    ctx.plots.grouped_bar(g, "part", "group", "share", ctx.fig("language_share_by_group"), lo="share_lo", hi="share_hi", order=["frame", "context", "quote", "final"],
                          title="Where the language direction is read from, by language group", ylabel="share")


# ---------------------------------------------------------------- E44
E44 = Experiment("E44", "Round trip: patch the reconstruction back into the base model", after=["S00"])


def _dist_metrics(base, seqs, patches, nxt, chunk=256):
    out = []
    for a in range(0, len(seqs), chunk):
        s = seqs[a:a + chunk]
        lo = base.next_dist(s).to(DEVICE)
        res = {}
        for name, p in patches.items():
            lp = base.next_dist(s, p[a:a + chunk]).to(DEVICE)
            kl = (lo.exp() * (lo - lp)).sum(-1)
            t = torch.tensor(nxt[a:a + chunk], device=DEVICE)
            ok = t >= 0
            dl = torch.where(ok, lp.gather(-1, t.clamp_min(0)[:, None]).squeeze(-1) - lo.gather(-1, t.clamp_min(0)[:, None]).squeeze(-1), torch.nan)
            res[name] = (kl.cpu(), (lp.argmax(-1) == lo.argmax(-1)).cpu(), dl.cpu())
        for i in range(len(s)):
            out.append({name: (float(v[0][i]), bool(v[1][i]), float(v[2][i])) for name, v in res.items()})
    return out


@E44.step("base")
def roundtrip(ctx, base):
    res = baseline(ctx)
    grows, G = gen_sample(ctx)
    R = ctx.recon("baseline", exp="S00")
    mu = means(ctx)
    keep = (res.groupby("variant").cumcount() < C.FOCUS_N).values
    idx = np.flatnonzero(keep)
    seqs, nxt, pats = [], [], {"reconstruction": [], "language_mean": [], "other_reconstruction": [], "global_mean": []}
    for k, i in enumerate(idx):
        r = res.iloc[i]
        ids = ctx.corpus.passage_ids(r.variant)[r.passage_id]
        seqs.append(base.wrap(ids[:r.token_index + 1]))
        nxt.append(int(ids[r.token_index + 1]) if r.token_index + 1 < len(ids) else -1)
        n = G[i].norm()
        same = idx[(res.variant.values[idx] == r.variant)]
        j = same[(np.flatnonzero(same == i)[0] + 1) % len(same)]
        pos = len(seqs[-1]) - 1
        pats["reconstruction"].append({ctx.L: (pos, normalize(R[i], 1.0) * n)})
        pats["language_mean"].append({ctx.L: (pos, normalize(mu[r.variant], 1.0) * n)})
        pats["other_reconstruction"].append({ctx.L: (pos, normalize(R[j], 1.0) * n)})
        pats["global_mean"].append({ctx.L: (pos, normalize(mu["_global"], 1.0) * n)})
    m = _dist_metrics(base, seqs, pats, nxt)
    rows = []
    for k, i in enumerate(idx):
        r = res.iloc[i]
        for name, (kl, agree, dl) in m[k].items():
            rows.append({"variant": r.variant, "passage_id": r.passage_id, "token_index": r.token_index, "patch": name, "kl": kl, "top1_agree": agree,
                         "delta_logp_next": dl, "fve": r.fve})
    ctx.save("roundtrip", pd.DataFrame(rows))


@E44.step("cpu")
def analyze(ctx, _):
    df = ctx.load("roundtrip")
    t = ci_table(df, ["variant", "patch"], ["kl", "top1_agree", "delta_logp_next"])
    ctx.table(t, "by_variant")
    for m, lab in [("kl", "KL from the original next-token distribution"), ("top1_agree", "Top next token unchanged"), ("delta_logp_next", "Change in log-prob of the true next token")]:
        ctx.plots.grouped_bar(t, "variant", "patch", m, ctx.fig(f"roundtrip_{m}"), lo=f"{m}_lo", hi=f"{m}_hi",
                              title=f"Patching layer {ctx.L}: {lab}", ylabel=lab)
    r = df[df.patch == "reconstruction"].groupby("variant")[["kl", "fve"]].mean().reset_index()
    ctx.plots.scatter(r, "fve", "kl", ctx.fig("kl_vs_fve"), fit=True, title="Does a better FVE mean the base model behaves the same?", xlabel="FVE",
                      ylabel="KL after patching the reconstruction")
    g = ci_table(df.assign(group=df.variant.map(lambda v: C.VARIANTS[v][2])), ["group", "patch"], ["kl", "top1_agree"])
    ctx.table(g, "by_group")
    ctx.plots.grouped_bar(g, "group", "patch", "top1_agree", ctx.fig("roundtrip_group_top1"), lo="top1_agree_lo", hi="top1_agree_hi",
                          title="Top next token unchanged after the round trip", ylabel="share")


# ---------------------------------------------------------------- E45
E45 = Experiment("E45", "Changing the language named in the explanation and patching the result into the base model", after=["S00"])


@E45.step("ar")
def reconstruct(ctx, ar):
    res = baseline(ctx)
    keep = res.language_correct.eq(True) & (res.variant != "eng_Latn")
    rows = res[keep].groupby("variant").head(30)
    texts, meta = {"original": [], "to_english": [], "to_other": []}, []
    for r in rows.itertuples():
        other, oscr = OTHER[C.VARIANTS[r.variant][1]]
        if other == r.language_named:
            other, oscr = "Russian", "Cyrillic"
        e = r.explanation
        texts["original"].append(e)
        texts["to_english"].append(replace_language(e, r.language_named, "English"))
        texts["to_other"].append(replace_language(e, r.language_named, other))
        meta.append({"row": r.Index, "variant": r.variant, "passage_id": r.passage_id, "token_index": r.token_index, "other": other, "other_script": oscr})
    ctx.save("meta", pd.DataFrame(meta))
    ctx.save("recon", {k: ar.reconstruct(v) for k, v in texts.items()})


@E45.step("base")
def patch(ctx, base):
    meta, rec = ctx.load("meta"), ctx.load("recon")
    grows, G = gen_sample(ctx)
    vs = T.vocab_scripts(base.tok, ctx.run.out / "cache" / "vocab_scripts_base.npy", base.vocab_out)
    masks = {s: torch.tensor(vs == s, device=DEVICE) for s in set(vs)}
    seqs, pats = [], {k: [] for k in rec}
    for k, r in enumerate(meta.itertuples()):
        ids = ctx.corpus.passage_ids(r.variant)[r.passage_id]
        seqs.append(base.wrap(ids[:r.token_index + 1]))
        n = G[r.row].norm()
        for name in rec:
            pats[name].append({ctx.L: (len(seqs[-1]) - 1, normalize(rec[name][k], 1.0) * n)})
    out = []
    for a in range(0, len(seqs), 256):
        s = seqs[a:a + 256]
        dists = {"unpatched": base.next_dist(s).to(DEVICE).exp()}
        for name in rec:
            dists[name] = base.next_dist(s, pats[name][a:a + 256]).to(DEVICE).exp()
        for i in range(len(s)):
            r = meta.iloc[a + i]
            own = T.own_scripts(r.variant)
            for name, p in dists.items():
                mass = lambda scr: float(sum(p[i][masks[x]].sum() for x in scr if x in masks))
                out.append({"variant": r.variant, "passage_id": r.passage_id, "token_index": r.token_index, "cond": name,
                            "own_script_mass": mass(own), "latin_mass": mass({"Latin"}), "other_script_mass": mass({r.other_script})})
    ctx.save("mass", pd.DataFrame(out))


@E45.step("cpu")
def analyze(ctx, _):
    df = ctx.load("mass")
    t = ci_table(df, ["variant", "cond"], ["own_script_mass", "latin_mass", "other_script_mass"])
    ctx.table(t, "script_mass")
    piv = df.pivot_table(index=["variant", "passage_id", "token_index"], columns="cond", values=["own_script_mass", "latin_mass", "other_script_mass"])
    rows = []
    for m in ["own_script_mass", "latin_mass", "other_script_mass"]:
        for c in ["to_english", "to_other"]:
            d = (piv[(m, c)] - piv[(m, "original")]).reset_index(name="delta")
            d["metric"], d["edit"] = m, c
            rows.append(d)
    d = pd.concat(rows)
    s = ci_table(d, ["metric", "edit"], ["delta"])
    ctx.table(s, "delta_summary")
    ctx.plots.grouped_bar(s, "metric", "edit", "delta", ctx.fig("delta_script_mass"), lo="delta_lo", hi="delta_hi",
                          title="Next-token probability mass after changing the language named, then reconstructing and patching", ylabel="change vs original explanation")
    for m in ["own_script_mass", "other_script_mass", "latin_mass"]:
        ctx.plots.grouped_bar(t, "variant", "cond", m, ctx.fig(f"mass_{m}"), lo=f"{m}_lo", hi=f"{m}_hi", title=f"{m} by language and condition", ylabel="probability")
