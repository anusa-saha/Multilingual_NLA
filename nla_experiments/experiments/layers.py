import re

import numpy as np
import pandas as pd
import torch

from .. import config as C
from .. import text as T
from ..evaluate import ci_table
from ..linalg import probe_tuned
from ..models import DEVICE
from ..pipeline import Experiment
from .garbling import OUTCOMES
from .language import VARIANTS, labels
from .shared import baseline, gen_sample, layer_sample, passage_means


def layer_matrix(V, l, idx=None):
    x = V[l] if idx is None else V[l][np.asarray(idx)]
    return torch.from_numpy(np.ascontiguousarray(x)).float()


def piece_category(df):
    return np.where(df.pieces <= 1, "single", np.where(df.piece_index == 0, "first", np.where(df.piece_index == df.pieces - 1, "last", "middle")))


# ---------------------------------------------------------------- E19
E19 = Experiment("E19", "Layer sweep: what linear probes can read at every layer", after=["S00"])


@E19.step("cpu")
def analyze(ctx, _):
    rows, V = layer_sample(ctx)
    tr, te = np.flatnonzero(rows.passage_id < 60), np.flatnonzero(rows.passage_id >= 60)
    targets = {"variant": labels(rows, "variant"), "script": labels(rows, "script"), "language": labels(rows, "language"),
               "word end": rows.word_final.fillna(False).astype(int).values, "word split into 2+ tokens": (rows.pieces > 1).astype(int).values}
    groups = rows.passage_id.values[tr]
    out = []
    for l in range(V.shape[0]):
        X = layer_matrix(V, l)
        U = X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-6)
        for name, y in targets.items():
            p = probe_tuned(X[tr], y[tr], X[te], y[te], groups, grid=(1e-4, 1e-3, 1e-2), iters=100)
            out.append({"layer": l, "probe": name, "accuracy": p["acc"], "wd": p["wd"], "row_norm_max_over_median": float(np.percentile(np.linalg.norm(X, axis=1), 100) / np.median(np.linalg.norm(X, axis=1)))})
        for name in ("variant", "script"):
            p = probe_tuned(U[tr], targets[name][tr], U[te], targets[name][te], groups, grid=(1e-4, 1e-3, 1e-2), iters=100)
            out.append({"layer": l, "probe": f"{name} (unit-length inputs)", "accuracy": p["acc"], "wd": p["wd"]})
    out = ctx.table(pd.DataFrame(out), "probes_by_layer")
    ctx.plots.line(out, "layer", "accuracy", ctx.fig("probes_by_layer"), hue="probe", vline=ctx.L,
                   title="Held-out probe accuracy at each layer (dashed = NLA layer)", ylabel="accuracy")


# ---------------------------------------------------------------- E20
E20 = Experiment("E20", "Cross-lingual passage retrieval at every layer", after=["S00"])


@E20.step("cpu")
def analyze(ctx, _):
    pm = passage_means(ctx)
    nl, nv, npas, _ = pm.shape
    eng = VARIANTS.index("eng_Latn")
    out = []
    for l in range(nl):
        E = torch.from_numpy(np.ascontiguousarray(pm[l])).float().to(DEVICE)
        for centered in (True, False):
            Z = E - E.mean(1, keepdim=True) if centered else E
            Z = Z / Z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            for vi, v in enumerate(VARIANTS):
                if vi == eng:
                    continue
                sim = Z[vi] @ Z[eng].T
                acc = float((sim.argmax(1) == torch.arange(npas, device=DEVICE)).float().mean())
                out.append({"layer": l, "variant": v, "centered": centered, "top1": acc})
    out = ctx.table(pd.DataFrame(out), "retrieval")
    c = out[out.centered]
    mat = c.pivot(index="variant", columns="layer", values="top1").reindex([v for v in VARIANTS if v != "eng_Latn"])
    ctx.plots.heatmap(mat.values, list(mat.index), list(mat.columns), ctx.fig("retrieval_heatmap"), cmap="viridis", vmin=0, vmax=1,
                      title="Find the matching English passage from a passage-average vector (language mean removed)", xlabel="layer")
    c = c.assign(group=c.variant.map(lambda v: C.VARIANTS[v][2]))
    g = c.groupby(["group", "layer"]).top1.mean().reset_index()
    ctx.plots.line(g, "layer", "top1", ctx.fig("retrieval_by_group"), hue="group", vline=ctx.L, title="Passage retrieval accuracy by language group",
                   ylabel="top-1 accuracy (100 passages)")
    best = c.loc[c.groupby("variant").top1.idxmax()][["variant", "layer", "top1"]].rename(columns={"layer": "best_layer", "top1": "best_top1"})
    best["top1_at_nla_layer"] = best.variant.map(c[c.layer == ctx.L].set_index("variant").top1)
    ctx.table(best, "best_layer")
    ctx.plots.bar(best, "variant", "best_layer", ctx.fig("best_layer"), ref=ctx.L, title="Layer with the best cross-lingual retrieval (dashed = NLA layer)", ylabel="layer")
    u = out.groupby(["centered", "layer"]).top1.mean().reset_index().assign(centered=lambda d: d.centered.map({True: "language mean removed", False: "raw"}))
    ctx.plots.line(u, "layer", "top1", ctx.fig("retrieval_centering"), hue="centered", vline=ctx.L, title="Retrieval with and without removing the language mean",
                   ylabel="mean top-1")


# ---------------------------------------------------------------- E21
E21 = Experiment("E21", "Logit lens and a linear tuned lens at every layer", after=["S00"])


def _sample_positions(mask, n, gen):
    idx = torch.nonzero(mask)
    if len(idx) > n:
        idx = idx[torch.randperm(len(idx), generator=gen)[:n]]
    return idx


def _kl_chunks(base, h_final, h_layer, translator=None, chunk=512, backward=False):
    """Sum over tokens of KL(final || lens); optionally backpropagates chunk by chunk into the translator."""
    total = 0.0
    for a in range(0, len(h_final), chunk):
        with torch.no_grad():
            lf = base.logits_from_resid(h_final[a:a + chunk]).log_softmax(-1)
        h = h_layer[a:a + chunk].float()
        if translator is not None:
            W, b = translator
            h = h + h @ W + b
        z = base.logits_from_resid(h).log_softmax(-1)
        kl = (lf.exp() * (lf - z)).sum(-1).sum()
        if backward:
            kl.backward()
        total += float(kl)
    return total


def train_tuned_lens(ctx, base):
    """Tuned lens (Belrose et al. 2023): per layer an affine translator h -> h + hW + b, trained to minimise KL to the final-layer prediction."""
    nl, d = base.n_layers, base.d
    last = nl - 1
    seqs = {split: [base.wrap(ids) for v in VARIANTS for p, ids in ctx.corpus.passage_ids(v).items() if lo <= p < hi]
            for split, (lo, hi) in {"train": (C.GEN_PASSAGES, 55), "val": (55, 60)}.items()}
    gen = torch.Generator().manual_seed(C.SEED)

    def batches(split, layers):
        g = gen if split == "train" else torch.Generator().manual_seed(C.SEED + 1)
        order = torch.randperm(len(seqs[split]), generator=g).tolist() if split == "train" else list(range(len(seqs[split])))
        for a in range(0, len(order), base.bs):
            sub = [seqs[split][i] for i in order[a:a + base.bs]]
            ids, mask = base._pad(sub)
            m = mask.bool().clone()
            m[:, :base.offset] = False
            store = {}
            with torch.no_grad(), base.capture(sorted(set(layers) | {last}), store):
                base.model(input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=False)
            pos = _sample_positions(m, C.LENS_TOKENS if split == "train" else 256, g)
            yield {l: store[l][pos[:, 0], pos[:, 1]] for l in set(layers) | {last}}

    group = max(1, int(C.LENS_MEM // (16 * d * d)))
    trained = list(range(last))
    out, curves = {}, []
    for g0 in range(0, len(trained), group):
        layers = trained[g0:g0 + group]
        params = {l: (torch.zeros(d, d, device=DEVICE, requires_grad=True), torch.zeros(d, device=DEVICE, requires_grad=True)) for l in layers}
        opt = torch.optim.AdamW([t for pr in params.values() for t in pr], lr=1e-4, weight_decay=1e-3)
        n_steps = C.LENS_EPOCHS * ((len(seqs["train"]) + base.bs - 1) // base.bs)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + np.cos(np.pi * min(s, n_steps) / n_steps)))
        def validate():
            val, cnt = {l: 0.0 for l in layers}, 0
            with torch.no_grad():
                for hs in batches("val", layers):
                    cnt += len(hs[last])
                    for l in layers:
                        val[l] += _kl_chunks(base, hs[last], hs[l], params[l])
            return {l: val[l] / max(1, cnt) for l in layers}

        init = validate()
        best = {l: (init[l], (torch.zeros(d, d), torch.zeros(d))) for l in layers}
        curves += [{"layer": l, "epoch": -1, "val_kl": init[l]} for l in layers]
        for epoch in range(C.LENS_EPOCHS):
            for hs in batches("train", layers):
                opt.zero_grad()
                n = len(hs[last])
                with torch.enable_grad():
                    for l in layers:
                        W, b = params[l]
                        _kl_chunks(base, hs[last], hs[l], (W, b), backward=True)
                for W, b in params.values():
                    W.grad /= n
                    b.grad /= n
                torch.nn.utils.clip_grad_norm_([t for pr in params.values() for t in pr], 1.0)
                opt.step()
                sched.step()
            val = validate()
            for l in layers:
                v = val[l]
                curves.append({"layer": l, "epoch": epoch, "val_kl": v})
                if v < best[l][0]:
                    best[l] = (v, (params[l][0].detach().cpu().clone(), params[l][1].detach().cpu().clone()))
        for l in layers:
            out[l] = best[l][1]
        params = opt = None
    out[last] = (torch.zeros(d, d), torch.zeros(d))
    return out, pd.DataFrame(curves)


@E21.step("base")
def lens(ctx, base):
    translators, curves = train_tuned_lens(ctx, base)
    ctx.save("training_curves", curves)
    ctx.save("translator_L", translators[ctx.L])
    rows, V = layer_sample(ctx)
    ok = rows.next_id.values >= 0
    te = np.flatnonzero(ok & (rows.passage_id.values >= 60))
    nl = V.shape[0]
    last = nl - 1
    tgt = torch.tensor(rows.next_id.values[te], device=DEVICE)
    F_te = layer_matrix(V, last, te)
    corr = {k: np.zeros((nl, len(te)), bool) for k in ("logit", "tuned")}
    logp = np.zeros((nl, len(te)), np.float32)
    summary = []
    with torch.no_grad():
        for l in range(nl):
            H_te = layer_matrix(V, l, te)
            W, b = (x.to(DEVICE) for x in translators[l])
            kl = {"logit": 0.0, "tuned": 0.0}
            for a in range(0, len(te), 256):
                sl = slice(a, a + 256)
                lf = base.logits_from_resid(F_te[sl].to(DEVICE)).log_softmax(-1)
                h = H_te[sl].to(DEVICE)
                for kind, hh in (("logit", h), ("tuned", h + h @ W + b)):
                    z = base.logits_from_resid(hh).log_softmax(-1)
                    corr[kind][l, sl] = (z.argmax(-1) == tgt[sl]).cpu().numpy()
                    kl[kind] += float((lf.exp() * (lf - z)).sum(-1).sum())
                    if kind == "tuned":
                        logp[l, sl] = z.gather(-1, tgt[sl, None]).squeeze(-1).cpu().numpy()
            for kind in ("logit", "tuned"):
                summary.append({"layer": l, "lens": kind, "accuracy": corr[kind][l].mean(), "kl_to_final": kl[kind] / len(te)})
    ctx.save("summary", pd.DataFrame(summary))
    ctx.save("tokens", rows.iloc[te].reset_index(drop=True))
    ctx.save("arrays", {"logit": corr["logit"], "tuned": corr["tuned"], "logp": logp})


@E21.step("cpu")
def analyze(ctx, _):
    s, toks, arr = ctx.load("summary"), ctx.load("tokens"), ctx.load("arrays")
    ctx.table(s, "lens_summary")
    cur = ctx.table(ctx.load("training_curves"), "tuned_lens_training")
    ctx.plots.line(cur.groupby("epoch").val_kl.mean().reset_index(), "epoch", "val_kl", ctx.fig("tuned_lens_training"),
                   title="Tuned-lens training: held-out KL to the final layer (mean over layers)", ylabel="KL (nats)")
    ctx.plots.line(s, "layer", "accuracy", ctx.fig("lens_accuracy"), hue="lens", vline=ctx.L, title="Next-token accuracy read from each layer", ylabel="top-1 accuracy")
    ctx.plots.line(s, "layer", "kl_to_final", ctx.fig("lens_kl"), hue="lens", vline=ctx.L, title="KL from the final prediction", ylabel="KL (nats)")
    nl = arr["tuned"].shape[0]
    rec = []
    for v in VARIANTS:
        m = (toks.variant == v).values
        for l in range(nl):
            rec.append({"variant": v, "layer": l, "tuned": arr["tuned"][l, m].mean(), "logit": arr["logit"][l, m].mean()})
    rec = ctx.table(pd.DataFrame(rec), "lens_by_variant")
    mat = rec.pivot(index="variant", columns="layer", values="tuned").reindex(VARIANTS)
    ctx.plots.heatmap(mat.values, VARIANTS, list(mat.columns), ctx.fig("tuned_lens_heatmap"), title="Tuned-lens next-token accuracy by language and layer", xlabel="layer")
    g = rec.assign(group=rec.variant.map(lambda v: C.VARIANTS[v][2])).groupby(["group", "layer"]).tuned.mean().reset_index()
    ctx.plots.line(g, "layer", "tuned", ctx.fig("tuned_lens_by_group"), hue="group", vline=ctx.L, title="Tuned-lens accuracy by language group", ylabel="accuracy")
    rel = rec.copy()
    fin = rel[rel.layer == nl - 1].set_index("variant").tuned
    rel["share_of_final"] = rel.tuned / rel.variant.map(fin).clip(lower=1e-6)
    at = rel[rel.layer == ctx.L][["variant", "share_of_final"]]
    ctx.table(at, "share_of_final_at_nla_layer")
    ctx.plots.bar(at, "variant", "share_of_final", ctx.fig("share_of_final_at_nla_layer"),
                  title=f"How much of the final next-token accuracy is already readable at layer {ctx.L}", ylabel="accuracy at NLA layer / final")


# ---------------------------------------------------------------- E22
E22 = Experiment("E22", "Patchscopes: can the base model itself say which token an activation holds, per layer", after=["S00"])
PROMPT = "cat -> cat\n1135 -> 1135\nhello -> hello\n?"


@E22.step("base")
def patch(ctx, base):
    rows, V = layer_sample(ctx)
    sel = rows[(rows.passage_id >= 60)].groupby("variant").head(100)
    idx = sel.index.values
    ids = base.wrap(base.tok(PROMPT, add_special_tokens=False).input_ids)
    pos = len(ids) - 1
    nl = V.shape[0]
    step = 2 if nl <= 32 else 3
    layers = sorted(set(range(0, nl, step)) | {ctx.L})
    out = []
    for l in layers:
        gen = base.patch_generate(ids, l, pos, layer_matrix(V, l, idx), steps=8)
        for r, g in zip(sel.itertuples(), gen):
            first = re.sub(r"^\s*-+>\s*", "", g.split("\n")[0]).strip()
            n = T.norm(first)
            hit = lambda s: bool(T.norm(s)) and T.norm(s) == n
            out.append({"variant": r.variant, "passage_id": r.passage_id, "token_index": r.token_index, "layer": l, "output": first,
                        "token": r.token, "word": r.word, "pieces": r.pieces, "piece_index": r.piece_index, "word_final": r.word_final,
                        "token_hit": hit(r.token), "word_hit": hit(r.word), "so_far_hit": hit(r.word_so_far),
                        "starts_with_token": bool(T.norm(r.token)) and n.startswith(T.norm(r.token))})
    ctx.save("patchscope", pd.DataFrame(out))


@E22.step("cpu")
def analyze(ctx, _):
    df = ctx.load("patchscope")
    df["group"] = df.variant.map(lambda v: C.VARIANTS[v][2])
    for m, lab in [("token_hit", "current token"), ("word_hit", "whole word"), ("so_far_hit", "word read so far")]:
        g = df.groupby(["group", "layer"])[m].mean().reset_index()
        ctx.table(g, f"{m}_by_group")
        ctx.plots.line(g, "layer", m, ctx.fig(f"patchscope_{m}"), hue="group", vline=ctx.L, title=f"Patchscope recovers the {lab}", ylabel="share of tokens")
    mat = df.groupby(["variant", "layer"]).token_hit.mean().unstack().reindex(VARIANTS)
    ctx.plots.heatmap(mat.values, VARIANTS, list(mat.columns), ctx.fig("patchscope_token_heatmap"), title="Patchscope: current token recovered", xlabel="layer")
    at = df[df.layer == ctx.L].groupby("variant")[["token_hit", "word_hit", "so_far_hit"]].mean().reset_index()
    ctx.table(at, "at_nla_layer")
    ctx.plots.bar(at, "variant", "token_hit", ctx.fig("patchscope_at_nla_layer"), title=f"Patchscope at layer {ctx.L}: current token recovered", ylabel="share")
    ctx.table(df.groupby("variant").head(5)[["variant", "layer", "token", "word", "output"]], "examples")


# ---------------------------------------------------------------- E23
E23 = Experiment("E23", "Feeding neighbouring layers (L-4 ... L+4) through the trained NLA", after=["S00"])
OFFSETS = [-4, -2, 2, 4]


@E23.step("base")
def acts(ctx, base):
    rows, _ = gen_sample(ctx, C.FOCUS, C.FOCUS_N)
    layers = [ctx.L + o for o in OFFSETS if 0 <= ctx.L + o < base.n_layers]
    keys = list(dict.fromkeys(zip(rows.variant, rows.passage_id)))
    seqs = [base.wrap(ctx.corpus.passage_ids(v)[p]) for v, p in keys]
    positions = [rows.position[(rows.variant == v) & (rows.passage_id == p)].tolist() for v, p in keys]
    hid = base.hidden(seqs, layers, positions=positions)
    look = {(k, pos): i for i, k in enumerate(keys) for pos in positions[i]}
    for l in layers:
        vec = torch.stack([hid[look[((r.variant, r.passage_id), r.position)]][l][positions[look[((r.variant, r.passage_id), r.position)]].index(r.position)]
                           for r in rows.itertuples()])
        ctx.add_job(f"layer_{l}", rows.assign(layer=l, offset=l - ctx.L), vec)


@E23.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = pd.concat([baseline(ctx, C.FOCUS, C.FOCUS_N).assign(offset=0), ctx.results()])
    res["group"] = res.variant.map(lambda v: C.VARIANTS[v][2])
    t = ctx.table(ci_table(res, ["offset"]), "by_offset")
    for m, lab in OUTCOMES:
        ctx.plots.line(t, "offset", m, ctx.fig(f"offset_{m}"), lo=f"{m}_lo", hi=f"{m}_hi", vline=0,
                       title=f"{lab} when the input comes from another layer", xlabel="layer offset from the NLA layer", ylabel=lab)
    g = ctx.table(ci_table(res, ["group", "offset"]), "by_group_offset")
    for m in ["fve", "identify_top1", "final_exact"]:
        ctx.plots.line(g, "offset", m, ctx.fig(f"group_offset_{m}"), hue="group", lo=f"{m}_lo", hi=f"{m}_hi", vline=0,
                       title=f"{m} by layer offset and language group", xlabel="layer offset")


# ---------------------------------------------------------------- E24
E24 = Experiment("E24", "When a word becomes readable: by piece position, layer and explanation", after=["S00", "E21", "E22"])


@E24.step("cpu")
def analyze(ctx, _):
    toks, arr = ctx.load("tokens", exp="E21"), ctx.load("arrays", exp="E21")
    toks["cat"] = piece_category(toks)
    toks["group"] = toks.variant.map(lambda v: C.VARIANTS[v][2])
    rec = []
    for l in range(arr["tuned"].shape[0]):
        for (g, c), d in toks.groupby(["group", "cat"]):
            rec.append({"layer": l, "group": g, "piece": c, "accuracy": arr["tuned"][l, d.index.values].mean(), "n": len(d)})
    rec = ctx.table(pd.DataFrame(rec), "lens_by_piece")
    for g in rec.group.unique():
        ctx.plots.line(rec[rec.group == g], "layer", "accuracy", ctx.fig(f"lens_by_piece_{g.replace(' ', '_')}"), hue="piece", vline=ctx.L,
                       title=f"Next-token accuracy by position in the word ({g})", ylabel="tuned-lens accuracy")
    ps = ctx.load("patchscope", exp="E22")
    ps["pieces_bucket"] = ps.pieces.clip(upper=4).astype(int).astype(str).str.replace("4", "4+")
    at = ps[ps.layer == ctx.L].groupby("pieces_bucket")[["token_hit", "word_hit", "so_far_hit"]].mean().reset_index()
    ctx.table(at, "patchscope_by_pieces")
    long = at.melt(id_vars="pieces_bucket", var_name="recovered", value_name="share")
    ctx.plots.grouped_bar(long, "pieces_bucket", "recovered", "share", ctx.fig("patchscope_by_pieces"),
                          title=f"Patchscope at layer {ctx.L}, by how many tokens the word has", ylabel="share")
    b = baseline(ctx)
    b["cat"] = piece_category(b)
    claim = b.explanation.map(lambda e: T.norm(T.final_claim(e) or ""))
    b["names_token"] = claim == b.token.map(T.norm)
    b["names_so_far"] = (claim == b.word_so_far.fillna("").map(T.norm)) & (claim != "")
    b["names_whole_word"] = (claim == b.word.fillna("").map(T.norm)) & (claim != "")
    t = ci_table(b, "cat", ["names_token", "names_so_far", "names_whole_word"])
    ctx.table(t, "explanation_claim_by_piece")
    long = t.melt(id_vars="cat", value_vars=["names_token", "names_so_far", "names_whole_word"], var_name="claim", value_name="share")
    ctx.plots.grouped_bar(long, "cat", "claim", "share", ctx.fig("explanation_claim_by_piece"), order=["single", "first", "middle", "last"],
                          title="What the final-token sentence names, by the token's position in its word", ylabel="share")
