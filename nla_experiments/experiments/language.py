from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

from .. import config as C
from .. import text as T
from ..evaluate import ci_table, paired_delta
from ..linalg import leace_fit, probe_tuned, random_basis, variance_decomposition
from ..models import DEVICE, normalize
from ..pipeline import Experiment
from .garbling import OUTCOMES, quote_rows
from .shared import baseline, fit_sample, gen_sample, info, lda_basis, means, passage_means

VARIANTS = list(C.VARIANTS)


def labels(rows, kind):
    if kind == "variant":
        return rows.variant.map(VARIANTS.index).values
    col = rows.variant.map(lambda v: C.VARIANTS[v][1] if kind == "script" else C.VARIANTS[v][0])
    return pd.factorize(col, sort=True)[0]


def unit(X):
    return X / X.norm(dim=-1, keepdim=True).clamp_min(1e-8)


# ---------------------------------------------------------------- E13
E13 = Experiment("E13", "How much of the activation is language: variance split and language-ID probes", after=["S00"])


@E13.step("cpu")
def analyze(ctx, _):
    rows, X = fit_sample(ctx)
    tr, te = (rows.passage_id < 60).values, (rows.passage_id >= 60).values
    res = []
    for kind in ["variant", "script", "language"]:
        y = labels(rows, kind)
        p = probe_tuned(X[tr], y[tr], X[te], y[te], rows.passage_id.values[tr])
        res.append({"probe": kind, "accuracy": p["acc"], "chance": 1 / len(np.unique(y))})
        if kind == "variant":
            conf = p["confusion"] / p["confusion"].sum(1, keepdims=True).clip(1)
            ctx.plots.heatmap(conf, VARIANTS, VARIANTS, ctx.fig("variant_probe_confusion"), cmap="Blues",
                              title=f"Which language the layer-{ctx.L} activation is classified as (held-out passages)", xlabel="predicted", ylabel="true")
            rec = pd.DataFrame({"variant": VARIANTS, "recall": np.diag(conf)})
            ctx.table(rec, "variant_recall")
            ctx.plots.bar(rec, "variant", "recall", ctx.fig("variant_recall"), title="Language-ID probe recall per language", ylabel="recall")
    res = ctx.table(pd.DataFrame(res), "probes")
    ctx.plots.bar(res.rename(columns={"probe": "variant"}), "variant", "accuracy", ctx.fig("probe_accuracy"), sort=False, color_by_variant=False,
                  title=f"Linear probes on layer-{ctx.L} activations (one token at a time)", ylabel="held-out accuracy")
    pm = passage_means(ctx)
    dec = []
    for l in range(pm.shape[0]):
        dec.append({"layer": l, **variance_decomposition(torch.from_numpy(np.ascontiguousarray(pm[l])).float())})
    dec = ctx.table(pd.DataFrame(dec), "variance_by_layer")
    long = dec.melt(id_vars="layer", var_name="component", value_name="share")
    ctx.plots.line(long, "layer", "share", ctx.fig("variance_by_layer"), hue="component", vline=ctx.L,
                   title="Share of passage-average variance: language, passage content, interaction", ylabel="share of variance")


# ---------------------------------------------------------------- E14
E14 = Experiment("E14", "Is language identity kept in the reconstruction, and where does reconstruction error go", after=["S00"])


@E14.step("cpu")
def analyze(ctx, _):
    rows, X = fit_sample(ctx)
    grows, G = gen_sample(ctx)
    R = ctx.recon("baseline", exp="S00")
    res = baseline(ctx)
    Q = lda_basis(ctx, 30)
    Qrs = [random_basis(ctx.d, 30, seed=s) for s in range(10)]
    y, yg = labels(rows, "variant"), labels(grows, "variant")
    Xn, Gn, Rn = unit(X), unit(G), unit(R)
    proj_out = unit(Gn - (Gn - Xn.mean(0)) @ Q @ Q.T)
    acc = []
    for name, Z in [("original activation", Gn), ("reconstruction", Rn), ("original, language subspace removed", proj_out)]:
        acc.append({"input": name, "accuracy": probe_tuned(Xn, y, Z, yg, rows.passage_id.values)["acc"]})
    acc = ctx.table(pd.DataFrame(acc), "probe_on_reconstructions")
    ctx.plots.bar(acc.rename(columns={"input": "variant"}), "variant", "accuracy", ctx.fig("probe_on_reconstructions"), sort=False,
                  color_by_variant=False, title="Language-ID probe trained on real activations, tested on", ylabel="accuracy")
    e = Rn - Gn
    frac = lambda B: ((e @ B) ** 2).sum(1) / (e ** 2).sum(1)
    gc = Gn - Xn.mean(0)
    df = grows[["variant", "passage_id", "token_index"]].copy()
    df["err_in_language_subspace"] = frac(Q).numpy()
    df["err_in_random_subspace"] = torch.stack([frac(Qr) for Qr in Qrs]).mean(0).numpy()
    df["energy_in_language_subspace"] = (((gc @ Q) ** 2).sum(1) / (gc ** 2).sum(1)).numpy()
    df["language_component_cos"] = torch.nn.functional.cosine_similarity((Gn - Xn.mean(0)) @ Q, (Rn - Xn.mean(0)) @ Q, dim=-1).numpy()
    df["fve"] = res.fve.values
    t = ci_table(df, "variant", ["err_in_language_subspace", "err_in_random_subspace", "energy_in_language_subspace", "language_component_cos", "fve"])
    ctx.table(t, "error_energy")
    ctx.plots.bar(t, "variant", "err_in_language_subspace", ctx.fig("error_in_language_subspace"), lo="err_in_language_subspace_lo",
                  hi="err_in_language_subspace_hi", ref=float(df.err_in_random_subspace.mean()),
                  title="Share of reconstruction error inside the 30-d language subspace (dashed = random 30-d)", ylabel="share of error")
    ctx.plots.bar(t, "variant", "language_component_cos", ctx.fig("language_component_kept"), lo="language_component_cos_lo", hi="language_component_cos_hi",
                  title="Language part of the activation: cosine between original and reconstruction", ylabel="cosine")
    ctx.plots.scatter(t, "err_in_language_subspace", "fve", ctx.fig("error_share_vs_fve"), fit=True, xlabel="share of error in language subspace",
                      ylabel="FVE", title="Languages with more language-subspace error reconstruct worse?")


# ---------------------------------------------------------------- E15
E15 = Experiment("E15", "Erasing language information from the input with LEACE", after=["S00"])


@E15.step("cpu")
def jobs(ctx, _):
    rows, X = fit_sample(ctx)
    grows, G = gen_sample(ctx, n=C.FOCUS_N)
    tr, te = (rows.passage_id < 60).values, (rows.passage_id >= 60).values
    checks = []
    for kind in ["variant", "script"]:
        y = labels(rows, kind)
        er = leace_fit(X[tr], y[tr])
        checks.append({"labels": kind, "rank": er.rank, "probe_before": probe_tuned(X[tr], y[tr], X[te], y[te], rows.passage_id.values[tr])["acc"],
                       "probe_after": probe_tuned(er(X[tr]), y[tr], er(X[te]), y[te], rows.passage_id.values[tr])["acc"], "chance": 1 / len(np.unique(y))})
        ctx.add_job(f"leace_{kind}", grows.assign(erased=kind), er(G), gold=G)
    ctx.table(pd.DataFrame(checks), "erasure_checks")


@E15.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    base = baseline(ctx, n=C.FOCUS_N)
    metrics = [m for m, _ in OUTCOMES] + ["names_language", "language_correct"]
    d = []
    for kind, g in res.groupby("erased"):
        for m in metrics:
            mean, lo, hi = paired_delta(base, g, ["variant", "passage_id", "token_index"], m)
            d.append({"erased": kind, "metric": m, "delta": mean, "lo": lo, "hi": hi})
    d = ctx.table(pd.DataFrame(d), "erasure_deltas")
    ctx.plots.grouped_bar(d, "metric", "erased", "delta", ctx.fig("erasure_deltas"), lo="lo", hi="hi",
                          title="Change after erasing language (or script) information from the input", ylabel="change vs original")
    pv = ci_table(pd.concat([base.assign(erased="none"), res]), ["variant", "erased"], ["language_correct", "foreign_quote", "identify_top1"])
    ctx.table(pv, "erasure_by_variant")
    for m in ["language_correct", "identify_top1"]:
        ctx.plots.grouped_bar(pv, "variant", "erased", m, ctx.fig(f"erasure_{m}_by_variant"), title=f"{m} by language, before and after erasure")


# ---------------------------------------------------------------- E16
E16 = Experiment("E16", "Swapping the language component between languages", after=["S00"])
SWAPS = [("hin_Deva", "eng_Latn"), ("eng_Latn", "hin_Deva"), ("ben_Beng", "hin_Deva"), ("srp_Cyrl", "srp_Latn"), ("srp_Latn", "srp_Cyrl"),
         ("urd_Arab", "hin_Deva"), ("tam_Taml", "eng_Latn"), ("zho_Hans", "jpn_Jpan"), ("arb_Arab", "eng_Latn"), ("hau_Latn", "swh_Latn")]


@E16.step("cpu")
def jobs(ctx, _):
    mu = means(ctx)
    for src, tgt in SWAPS:
        rows, vec = gen_sample(ctx, [src], C.FOCUS_N)
        ctx.add_job(f"{src}_to_{tgt}", rows.assign(src=src, tgt=tgt), vec - mu[src] + mu[tgt], gold=vec)


@E16.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    out = []
    for (src, tgt), g in res.groupby(["src", "tgt"]):
        b = baseline(ctx, [src], C.FOCUS_N)
        for cond, d in (("original", b), ("swapped", g)):
            qs = d.quote_script.dropna()
            out.append({"swap": f"{src}->{tgt}", "cond": cond, "names_source": (d.language_named == C.VARIANTS[src][0]).mean(),
                        "names_target": (d.language_named == C.VARIANTS[tgt][0]).mean(),
                        "quote_source_script": qs.isin(T.own_scripts(src)).mean() if len(qs) else np.nan,
                        "quote_target_script": qs.isin(T.own_scripts(tgt)).mean() if len(qs) else np.nan,
                        "support": pd.to_numeric(d.support, errors="coerce").mean(), "identify_top1": pd.to_numeric(d.identify_top1, errors="coerce").mean(),
                        "fve": d.fve.mean()})
    out = ctx.table(pd.DataFrame(out), "swaps")
    for m in ["names_source", "names_target", "quote_source_script", "quote_target_script", "support", "identify_top1"]:
        ctx.plots.grouped_bar(out, "swap", "cond", m, ctx.fig(f"swap_{m}"), title=f"{m}: replacing the source language's average with the target's",
                              ylabel=m)


# ---------------------------------------------------------------- E17
E17 = Experiment("E17", "Integrated gradients on the injected vector: how much of the language naming uses the language subspace", after=["S00"])


def language_tokens(raw, named, offsets):
    if not named or named not in T.LANG_RX:
        return []
    m = T.LANG_RX[named].search(raw)
    if not m:
        return []
    return [i for i, (a, b) in enumerate(offsets) if m.start() <= a < m.end()]


@E17.step("av")
def integrated(ctx, av):
    mu = means(ctx)
    x0 = mu["_global"]
    Q = lda_basis(ctx, 30)
    Qrs = [random_basis(ctx.d, 30, seed=s) for s in range(10)]
    grows, G = gen_sample(ctx)
    keymap = {(r.variant, r.passage_id, r.token_index): i for i, r in enumerate(grows.itertuples())}
    res = baseline(ctx)
    lang_rows = res[res.names_language.astype(bool)].groupby("variant").head(C.GRAD_ROWS)
    q = quote_rows(res, av, max_per_variant=C.GRAD_ROWS)
    items = []
    for r in lang_rows.itertuples():
        _, off = av.encode_targets([r.raw])
        idx = language_tokens(r.raw, r.language_named, off[0])
        if idx:
            items.append(("language", r, idx))
    for r in q.itertuples():
        items.append(("quote", r, list(r.qtok)))
    steps = 20
    alphas = [(k + 0.5) / steps for k in range(steps)]
    out = []
    bs = max(1, av.gbs)
    for target, r, idx in items:
        x = G[keymap[(r.variant, r.passage_id, r.token_index)]]
        gsum = torch.zeros(ctx.d)
        for a in range(0, steps, bs):
            al = torch.tensor(alphas[a:a + bs]).unsqueeze(-1)
            xa = (x0 + al * (x - x0)).to(DEVICE).requires_grad_(True)
            with torch.enable_grad():
                f = av.forced(None, [r.raw] * len(al), slot_embeds=av.inject(xa))
                last = av.run(f, detach=False)["last"]
                pos = torch.tensor([f["content"][0][j] for j in idx], device=DEVICE)
                tg = torch.tensor([f["targets"][0][j] for j in idx], device=DEVICE)
                lp = av.logits_from_resid(last[:, pos]).log_softmax(-1).gather(-1, tg.expand(len(al), -1).unsqueeze(-1)).sum()
                lp.backward()
            gsum += xa.grad.float().sum(0).cpu()
        gbar = gsum / steps
        disp = x - x0
        with torch.no_grad():
            ends = []
            for xe in (x0, x):
                f = av.forced(xe[None], [r.raw])
                last = av.run(f)["last"]
                pos = torch.tensor([f["content"][0][j] for j in idx], device=DEVICE)
                tg = torch.tensor([f["targets"][0][j] for j in idx], device=DEVICE)
                ends.append(float(av.logits_from_resid(last[0, pos]).log_softmax(-1).gather(-1, tg[:, None]).sum()))
        u = (mu[r.variant] - x0)
        u = u / u.norm().clamp_min(1e-8)
        out.append({"target": target, "variant": r.variant, "passage_id": r.passage_id, "token_index": r.token_index,
                    "total": float(gbar @ disp), "exact": ends[1] - ends[0], "language_subspace": float(gbar @ (Q @ (Q.T @ disp))),
                    "random_subspace": float(np.mean([float(gbar @ (Qr @ (Qr.T @ disp))) for Qr in Qrs])), "language_mean_direction": float((gbar @ u) * (u @ disp))})
    ctx.save("ig", pd.DataFrame(out))


@E17.step("cpu")
def analyze(ctx, _):
    df = ctx.load("ig")
    if not len(df):
        ctx.log("no rows with a locatable language name or quote")
        return
    for c in ["language_subspace", "random_subspace", "language_mean_direction"]:
        df[c + "_share"] = df[c] / df.total.where(df.total.abs() > 1e-6)
    ctx.table(df, "ig_rows")
    t = ci_table(df.assign(passage_id=df.passage_id), ["target"], [c + "_share" for c in ["language_subspace", "random_subspace", "language_mean_direction"]])
    ctx.table(t, "ig_shares")
    long = t.melt(id_vars="target", value_vars=["language_subspace_share", "random_subspace_share", "language_mean_direction_share"], var_name="part", value_name="share")
    ctx.plots.grouped_bar(long, "part", "target", "share", ctx.fig("ig_shares"), title="Share of the integrated-gradient attribution (30-d subspaces vs random)",
                          ylabel="share of total attribution")
    ctx.plots.scatter(df.assign(variant=df.target), "exact", "total", ctx.fig("ig_completeness"), label="target", annotate=False, diagonal=True, hue="target",
                      title="IG completeness check", xlabel="exact log-prob change (real minus mean input)", ylabel="sum of attributions")
    pv = ci_table(df, ["variant", "target"], ["language_subspace_share"])
    ctx.plots.grouped_bar(pv, "variant", "target", "language_subspace_share", ctx.fig("ig_language_share_by_variant"),
                          title="Share of attribution in the language subspace, by language", ylabel="share")


# ---------------------------------------------------------------- E18
E18 = Experiment("E18", "Language-specific neurons in the base model (LAPE), their ablation, and SAE language features", after=["S00"])
T18 = ["hin_Deva", "ben_Beng", "tam_Taml", "rus_Cyrl", "arb_Arab", "zho_Hans"]


@contextmanager
def gate_counter(base, counts, state):
    hs = []
    for l, layer in enumerate(base.layers):
        def hook(m, i, o, l=l):
            pos = (o > 0) & state["mask"][..., None]
            counts[l, state["v"]] += pos.sum((0, 1)).float()
        hs.append(layer.mlp.gate_proj.register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@contextmanager
def zero_neurons(base, neurons):
    hs = []
    for l, idx in neurons.items():
        if len(idx) == 0:
            continue
        t = torch.tensor(idx, device=DEVICE)

        def pre(m, a, t=t):
            x = a[0].clone()
            x[..., t] = 0
            return (x,)
        hs.append(base.layers[l].mlp.down_proj.register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@E18.step("base")
def lape(ctx, base):
    nl = base.n_layers
    inter = base.layers[0].mlp.gate_proj.out_features
    counts = torch.zeros(nl, len(VARIANTS), inter, device=DEVICE)
    totals = torch.zeros(len(VARIANTS), device=DEVICE)
    state = {}
    with torch.no_grad(), gate_counter(base, counts, state):
        for vi, v in enumerate(VARIANTS):
            seqs = [base.wrap(ids) for p, ids in ctx.corpus.passage_ids(v).items() if p >= C.GEN_PASSAGES]
            for a in range(0, len(seqs), base.bs):
                ids, mask = base._pad(seqs[a:a + base.bs])
                m = mask.bool().clone()
                m[:, :base.offset] = False
                state.update(mask=m, v=vi)
                base.model(input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=False)
                totals[vi] += m.sum()
    p = (counts / totals[None, :, None]).cpu()
    probs = p.permute(0, 2, 1).contiguous().float()
    flatp = probs.flatten()
    q = flatp.kthvalue(round(len(flatp) * 0.95)).values.item()
    normed = probs / probs.sum(-1, keepdim=True)
    normed[torch.isnan(normed)] = 0
    ent = -(normed * torch.where(normed > 0, normed.log(), torch.zeros_like(normed))).sum(-1)
    ent[(probs > q).sum(-1) == 0] = float("inf")
    k = round(ent.numel() * 0.01)
    flat = ent.flatten().topk(k, largest=False).indices
    sel = probs.view(-1, len(VARIANTS))[flat]
    spec = {v: {} for v in VARIANTS}
    for j, vi in zip(*torch.where(sel > q)):
        l, n = divmod(int(flat[j]), inter)
        spec[VARIANTS[int(vi)]].setdefault(l, []).append(n)
    ctx.save("lape", {"prob": p.half(), "threshold": q, "specific": spec, "selected": flat})
    rng = np.random.default_rng(C.SEED)
    chosen = set(flat.tolist())
    losses = []
    for v in T18:
        neurons = {l: idx for l, idx in spec[v].items() if l <= ctx.L}
        rand = {}
        for l, idx in neurons.items():
            pool = np.setdiff1d(np.arange(inter), [i % inter for i in chosen if i // inter == l])
            rand[l] = rng.choice(pool, size=len(idx), replace=False).tolist()
        rows, _ = gen_sample(ctx, [v], C.FOCUS_N)
        pids = sorted(set(rows.passage_id))
        seqs = [base.wrap(ctx.corpus.passage_ids(v)[p]) for p in pids]
        positions = [rows.position[rows.passage_id == p].tolist() for p in pids]
        for cond, nn in (("lape", neurons), ("random", rand)):
            with zero_neurons(base, nn):
                hid = base.hidden(seqs, [ctx.L], positions=positions)
            look = {(p, pos): hid[i][ctx.L][j] for i, p in enumerate(pids) for j, pos in enumerate(positions[i])}
            vec = torch.stack([look[(r.passage_id, r.position)] for r in rows.itertuples()])
            ctx.add_job(f"{cond}_{v}", rows.assign(ablated=cond, n_neurons=sum(len(x) for x in nn.values())), vec)
        for test in (v, "eng_Latn"):
            ts = [base.wrap(ids) for p, ids in ctx.corpus.passage_ids(test).items() if p < 10]
            for cond, nn in (("none", {}), ("lape", neurons), ("random", rand)):
                with zero_neurons(base, nn):
                    lp = base.token_logprobs(ts)
                last = base.n_layers - 1
                nll = float(np.mean([-x[last][0][base.offset:].mean().item() for x in lp]))
                losses.append({"ablated_language": v, "tested_on": "same language" if test == v else "English", "cond": cond, "nll": nll,
                               "n_neurons": sum(len(x) for x in nn.values())})
    ctx.save("losses", pd.DataFrame(losses))


@E18.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    lp = ctx.load("lape")
    nl = lp["prob"].shape[0]
    mat = np.array([[len(lp["specific"][v].get(l, [])) for l in range(nl)] for v in VARIANTS])
    ctx.plots.heatmap(mat, VARIANTS, list(range(nl)), ctx.fig("lape_counts"), cmap="magma", title="Language-specific neurons per layer (LAPE)",
                      xlabel="layer", ylabel="language")
    tot = pd.DataFrame({"variant": VARIANTS, "neurons": mat.sum(1), "before_nla_layer": mat[:, :ctx.L + 1].sum(1)})
    ctx.table(tot, "lape_totals")
    ctx.plots.bar(tot, "variant", "before_nla_layer", ctx.fig("lape_totals"), title=f"Language-specific neurons in layers 0–{ctx.L}", ylabel="neurons")
    loss = ctx.table(ctx.load("losses"), "ablation_loss")
    loss["label"] = loss.ablated_language + " / " + loss.tested_on
    ctx.plots.grouped_bar(loss, "label", "cond", "nll", ctx.fig("ablation_loss"), title="Base-model loss after zeroing neurons (language-specific vs random)",
                          ylabel="mean next-token loss (nats)")
    res = ctx.results()
    d = []
    for (v, cond), g in res.groupby(["variant", "ablated"]):
        b = baseline(ctx, [v], C.FOCUS_N)
        for m in ["language_correct", "names_language", "own_script_quote", "foreign_quote", "identify_top1", "support", "fve"]:
            mean, lo, hi = paired_delta(b, g, ["variant", "passage_id", "token_index"], m)
            d.append({"variant": v, "ablated": cond, "metric": m, "delta": mean, "lo": lo, "hi": hi})
    d = ctx.table(pd.DataFrame(d), "explanation_deltas")
    for m in ["language_correct", "own_script_quote", "identify_top1"]:
        ctx.plots.grouped_bar(d[d.metric == m], "variant", "ablated", "delta", ctx.fig(f"ablation_{m}"), lo="lo", hi="hi",
                              title=f"Change in {m} after zeroing that language's neurons before layer {ctx.L}", ylabel="change")


@E18.step("cpu")
def sae_features(ctx, _):
    from ..sae import load_sae
    sae = load_sae(ctx.spec, ctx.L)
    if sae is None:
        ctx.log("no SAE; skipped SAE feature analysis")
        return
    rows, X = fit_sample(ctx)
    fire = torch.zeros(len(VARIANTS), sae.n, device=DEVICE)
    meanact = torch.zeros_like(fire)
    for i, v in enumerate(VARIANTS):
        xv = X[(rows.variant == v).values]
        for a in range(0, len(xv), 512):
            z = sae.encode(xv[a:a + 512])
            fire[i] += (z > 0).float().sum(0)
            meanact[i] += z.sum(0)
        fire[i] /= len(xv)
        meanact[i] /= len(xv)
    share = fire / fire.sum(0, keepdim=True).clamp_min(1e-9)
    sel = (share.max(0).values > 0.3) & (fire.max(0).values > 0.05)
    owner = share.argmax(0)
    feats = pd.DataFrame({"feature": torch.nonzero(sel).flatten().cpu().numpy()})
    feats["owner"] = [VARIANTS[i] for i in owner[sel].cpu().tolist()]
    feats["share"] = share.max(0).values[sel].cpu().numpy()
    feats["fire_rate"] = fire.max(0).values[sel].cpu().numpy()
    ctx.table(feats.sort_values(["owner", "share"], ascending=[True, False]), "sae_language_features")
    cnt = feats.groupby("owner").size().reindex(VARIANTS, fill_value=0).reset_index()
    cnt.columns = ["variant", "features"]
    ctx.plots.bar(cnt, "variant", "features", ctx.fig("sae_language_features"), title=f"Language-selective SAE features at layer {ctx.L}", ylabel="features")
    ctx.save("sae_stats", {"fire": fire.cpu(), "meanact": meanact.cpu(), "selective": sel.cpu(), "owner": owner.cpu()})
