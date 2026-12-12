import numpy as np
import pandas as pd
import torch

from .. import config as C
from .. import text as T
from ..evaluate import ci_table, paired_delta
from ..models import DEVICE
from ..pipeline import Experiment, processor
from .shared import baseline, fit_sample, gen_sample, info, lda_basis, means

OUTCOMES = [("own_script_quote", "Quote in own script"), ("foreign_quote", "Quote in another non-Latin script"),
            ("foreign_script", "Any foreign-script letters"), ("support", "Quote word support"), ("identify_top1", "English passage at rank 1"),
            ("fve", "FVE"), ("final_exact", "Final-token claim exact"), ("complete", "Explanation complete")]


def script_masks(av, ctx):
    vs = T.vocab_scripts(av.tok, ctx.run.out / "cache" / "vocab_scripts_av.npy", av.vocab_out)
    return vs, {s: torch.tensor(vs == s, device=DEVICE) for s in set(vs)}


def own_foreign_masks(masks, variant):
    own = T.own_scripts(variant)
    o = torch.zeros_like(next(iter(masks.values())))
    f = torch.zeros_like(o)
    for s, m in masks.items():
        if s in own:
            o |= m
        elif T.is_foreign(s, variant):
            f |= m
    return o, f


def quote_rows(res, av, max_per_variant=40):
    """Rows whose first claimed quote can be located in the raw text; adds token indices of its first three tokens."""
    out = []
    for v, g in res.groupby("variant", sort=False):
        if C.VARIANTS[v][1] == "Latin":
            continue
        k = 0
        for r in g.itertuples():
            qs = T.claimed_quotes(r.explanation)
            if not qs or k >= max_per_variant:
                continue
            span = T.quote_span(r.raw, qs[0])
            if not span:
                continue
            _, off = av.encode_targets([r.raw])
            idx = [i for i, (a, b) in enumerate(off[0]) if span[0] <= a < span[1]][:3]
            if not idx:
                continue
            sc = T.dominant_script(qs[0])
            kind = "own" if sc in T.own_scripts(v) else ("foreign" if T.is_foreign(sc, v) else "latin")
            d = r._asdict()
            d.pop("Index", None)
            out.append({**d, "qtok": idx, "qkind": kind})
            k += 1
    return pd.DataFrame(out)


def script_metric(av, store_last, f, rows, masks):
    vals = []
    for i, r in enumerate(rows.itertuples()):
        pos = torch.tensor([f["content"][i][j] for j in r.qtok], device=DEVICE)
        z = av.logits_from_resid(store_last[i, pos]).log_softmax(-1)
        o, fm = own_foreign_masks(masks, r.variant)
        if not o.any() or not fm.any():
            vals.append(z.sum() * 0)
            continue
        vals.append((z[:, o].logsumexp(-1) - z[:, fm].logsumexp(-1)).mean())
    return torch.stack(vals)


# ---------------------------------------------------------------- E07
E07 = Experiment("E07", "Attribution patching: which verbalizer heads push quotes into the wrong script", after=["S00"])


@E07.step("av")
def attribute(ctx, av):
    _, masks = script_masks(av, ctx)
    rows = quote_rows(baseline(ctx), av)
    if not len(rows):
        ctx.log("no located quotes in non-Latin languages; nothing to attribute")
        return
    grows, gvec = gen_sample(ctx)
    keymap = {(r.variant, r.passage_id, r.token_index): i for i, r in enumerate(grows.itertuples())}
    vec = gvec[[keymap[(r.variant, r.passage_id, r.token_index)] for r in rows.itertuples()]]
    nl, H, hd = av.n_layers, av.n_heads, av.head_dim
    G = torch.zeros(len(rows), nl, H * hd)
    S = torch.zeros(len(rows), nl, H)
    sumx = torch.zeros(nl, H * hd, dtype=torch.float64)
    cnt = 0
    clean = torch.zeros(len(rows))
    bs = av.gbs
    for a in range(0, len(rows), bs):
        sub = rows.iloc[a:a + bs]
        f = av.forced(vec[a:a + bs], sub.raw.tolist(), grad=True)
        with torch.enable_grad():
            st = av.run(f, layers=range(nl), where="heads", detach=False)
            for l in range(nl):
                st[l].retain_grad()
            M = script_metric(av, st["last"], f, sub, masks)
            M.sum().backward()
        m = f["mask"].unsqueeze(-1).float()
        for l in range(nl):
            g, x = st[l].grad.float() * m, st[l].detach().float() * m
            G[a:a + bs, l] = g.sum(1).cpu()
            S[a:a + bs, l] = (g * x).view(*g.shape[:2], H, hd).sum((1, 3)).cpu()
            sumx[l] += x.sum((0, 1)).double().cpu()
        cnt += float(m.sum())
        clean[a:a + bs] = M.detach().cpu()
    mean = (sumx / cnt).float()
    attr = (G.view(len(rows), nl, H, hd) * mean.view(1, nl, H, hd)).sum(-1) - S
    ctx.save("rows", rows.drop(columns=["qtok"]).assign(clean=clean.numpy()))
    ctx.save("attr", attr)
    ctx.save("head_means", mean)
    flat = attr.mean(0).flatten()
    order = flat.argsort(descending=True)
    rng = np.random.default_rng(C.SEED)
    test = [("top", int(i)) for i in order[:10]] + [("bottom", int(i)) for i in order[-10:]] + [("random", int(i)) for i in rng.choice(nl * H, 10, replace=False)]
    sub = rows.iloc[:min(48, len(rows))]
    val = []
    with torch.no_grad():
        f = av.forced(vec[:len(sub)], sub.raw.tolist())
        base_m = script_metric(av, av.run(f)["last"], f, sub, masks)
        for kind, i in test:
            l, h = divmod(i, H)
            with av.ablate_heads({l: [h]}, {l: mean[l]}):
                m_ab = script_metric(av, av.run(f)["last"], f, sub, masks)
            val.append({"kind": kind, "layer": l, "head": h, "estimated": float(attr[:len(sub), l, h].mean()), "actual": float((m_ab - base_m).mean())})
    ctx.save("validation", pd.DataFrame(val))


@E07.step("cpu")
def analyze(ctx, _):
    if not ctx.has("attr"):
        return
    rows, attr, val = ctx.load("rows"), ctx.load("attr"), ctx.load("validation")
    nl, H = attr.shape[1:]
    p = ctx.plots
    p.heatmap(attr.mean(0).numpy(), list(range(nl)), list(range(H)), ctx.fig("head_attribution_all"), center=0,
              title="Estimated change in own-vs-foreign script preference if a head is mean-ablated", xlabel="head", ylabel="layer")
    for grp in ["own", "foreign"]:
        m = rows.qkind.values == grp
        if m.sum() > 5:
            p.heatmap(attr[m].mean(0).numpy(), list(range(nl)), list(range(H)), ctx.fig(f"head_attribution_{grp}_quotes"), center=0,
                      title=f"Head attribution on {grp}-script quotes (n = {m.sum()})", xlabel="head", ylabel="layer")
    flat = attr.mean(0).flatten()
    top = pd.DataFrame([{"layer": int(i) // H, "head": int(i) % H, "attribution": float(flat[i])} for i in flat.argsort(descending=True)])
    ctx.table(top, "heads_ranked")
    top["label"] = "L" + top["layer"].astype(str) + "H" + top["head"].astype(str)
    p.bar(pd.concat([top.head(15), top.tail(15)]), "label", "attribution", ctx.fig("heads_top_bottom"), sort=False,
          title="Heads whose removal most helps (top) or hurts (bottom) own-script quotes", ylabel="estimated change", ref=0)
    p.scatter(val.assign(variant=val.kind), "estimated", "actual", ctx.fig("validation"), label="kind", annotate=False, fit=True, diagonal=True, hue="kind",
              title="Attribution estimate vs actual ablation", xlabel="estimated change", ylabel="actual change")
    ctx.table(val, "validation")
    layer = pd.DataFrame({"layer": range(nl), "attribution": attr.mean(0).sum(-1).numpy()})
    p.line(layer, "layer", "attribution", ctx.fig("by_layer"), title="Summed head attribution per verbalizer layer", ylabel="estimated change")


# ---------------------------------------------------------------- E08
E08 = Experiment("E08", "Steering the verbalizer toward the passage's own script", after=["S00"])
ALPHAS = [0.05, 0.1, 0.2]


@E08.step("av")
def vectors(ctx, av):
    layer = av.n_layers // 2
    rows = quote_rows(baseline(ctx), av, max_per_variant=60)
    if not len(rows):
        ctx.save("steer", {"layer": layer, "norm": 0.0, "per": {}, "global": None, "counts": {}})
        return
    grows, gvec = gen_sample(ctx)
    keymap = {(r.variant, r.passage_id, r.token_index): i for i, r in enumerate(grows.itertuples())}
    vec = gvec[[keymap[(r.variant, r.passage_id, r.token_index)] for r in rows.itertuples()]]
    H = []
    with torch.no_grad():
        for a in range(0, len(rows), av.bs // 4):
            sub = rows.iloc[a:a + av.bs // 4]
            f = av.forced(vec[a:a + av.bs // 4], sub.raw.tolist())
            st = av.run(f, layers=[layer])
            for i, r in enumerate(sub.itertuples()):
                H.append(st[layer][i, f["content"][i][r.qtok[0]]].float().cpu())
    H = torch.stack(H)
    rows = rows.drop(columns=["qtok"])
    norm = float(H.norm(dim=-1).mean())
    allmean = H.mean(0)
    per, diffs = {}, []
    for v, g in rows.groupby("variant"):
        own = H[(rows.variant == v).values & (rows.qkind == "own").values]
        fo = H[(rows.variant == v).values & (rows.qkind == "foreign").values]
        if len(own) >= 3:
            per[v] = own.mean(0) - allmean
        if len(own) >= 3 and len(fo) >= 3:
            diffs.append(own.mean(0) - fo.mean(0))
    glob = torch.stack(diffs).mean(0) if diffs else None
    unit = lambda x: x / x.norm().clamp_min(1e-8)
    ctx.save("steer", {"layer": layer, "norm": norm, "per": {v: unit(x) for v, x in per.items()}, "global": None if glob is None else unit(glob),
                       "counts": rows.groupby(["variant", "qkind"]).size().to_dict()})


@E08.step("cpu")
def jobs(ctx, _):
    s = ctx.load("steer")
    rows, vec = gen_sample(ctx, C.FOCUS, C.FOCUS_N)
    for a in ALPHAS:
        if s["global"] is not None:
            ctx.add_job(f"global_a{a:g}", rows.assign(steer="global", alpha=a), vec, steer=(s["layer"], s["global"] * s["norm"], a))
        for v in C.FOCUS:
            if v in s["per"]:
                m = (rows.variant == v).values
                ctx.add_job(f"own_a{a:g}_{v}", rows[m].assign(steer="own", alpha=a), vec[m], steer=(s["layer"], s["per"][v] * s["norm"], a))


def compare_to_baseline(ctx, res, by):
    base = baseline(ctx, C.FOCUS, C.FOCUS_N)
    base = base[base.variant.isin(set(res.variant))].assign(**{k: "baseline" for k in by if k not in ("variant",)})
    allr = pd.concat([base, res], ignore_index=True)
    return ci_table(allr, by, [m for m, _ in OUTCOMES])


@E08.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    if not len(res):
        ctx.log("no steering jobs (no usable quotes); nothing to analyze")
        return
    ctx.table(compare_to_baseline(ctx, res.assign(cond_label=res.steer + "_" + res.alpha.astype(str)), ["cond_label"]), "steering")
    base = baseline(ctx, C.FOCUS, C.FOCUS_N)
    for kind in ["global", "own"]:
        sub = res[res.steer == kind]
        if not len(sub):
            continue
        b0 = base[base.variant.isin(set(sub.variant))].assign(alpha=0.0)
        t = ci_table(pd.concat([b0, sub]), ["alpha"], [m for m, _ in OUTCOMES])
        ctx.table(t, f"steering_{kind}_by_alpha")
        for m, lab in OUTCOMES:
            ctx.plots.line(t, "alpha", m, ctx.fig(f"{kind}_{m}"), lo=f"{m}_lo", hi=f"{m}_hi", title=f"{lab} vs steering strength ({kind} vector)",
                           xlabel="steering strength (share of residual norm)", ylabel=lab)
        pv = ci_table(pd.concat([b0, sub]), ["variant", "alpha"], ["own_script_quote", "foreign_quote", "identify_top1"])
        ctx.table(pv, f"steering_{kind}_by_variant")
        mat = pv.pivot(index="variant", columns="alpha", values="foreign_quote")
        ctx.plots.heatmap(mat.values, list(mat.index), list(mat.columns), ctx.fig(f"{kind}_foreign_by_variant"), fmt=".2f",
                          title=f"Foreign-script quotes by language and strength ({kind})", xlabel="strength", cmap="magma_r")


# ---------------------------------------------------------------- E09
E09 = Experiment("E09", "Classifier-free guidance against a null input", after=["S00"])
GAMMAS = [0.5, 1.0, 2.0]


@E09.step("cpu")
def jobs(ctx, _):
    mu = means(ctx)
    rows, vec = gen_sample(ctx, C.FOCUS, C.FOCUS_N)
    for g in GAMMAS:
        ctx.add_job(f"cfg_global_g{g:g}", rows.assign(null="global", gamma=g), vec, cfg=g, null=mu["_global"])
    for v in C.FOCUS:
        m = (rows.variant == v).values
        ctx.add_job(f"cfg_language_g1_{v}", rows[m].assign(null="language", gamma=1.0), vec[m], cfg=1.0, null=mu[v])


@E09.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    base = baseline(ctx, C.FOCUS, C.FOCUS_N)
    g = res[res.null == "global"]
    t = ci_table(pd.concat([base.assign(gamma=0.0), g]), ["gamma"], [m for m, _ in OUTCOMES])
    ctx.table(t, "cfg_by_gamma")
    for m, lab in OUTCOMES:
        ctx.plots.line(t, "gamma", m, ctx.fig(f"cfg_{m}"), lo=f"{m}_lo", hi=f"{m}_hi", title=f"{lab} vs guidance strength (null = average activation)",
                       xlabel="guidance strength", ylabel=lab)
    lang = res[res.null == "language"]
    rows = []
    for m, lab in OUTCOMES:
        mean, lo, hi = paired_delta(base, lang, ["variant", "passage_id", "token_index"], m)
        rows.append({"metric": m, "delta": mean, "lo": lo, "hi": hi})
    d = ctx.table(pd.DataFrame(rows), "language_null_delta")
    ctx.plots.bar(d.rename(columns={"metric": "variant"}), "variant", "delta", ctx.fig("language_null_delta"), lo="lo", hi="hi", sort=False,
                  color_by_variant=False, title="Guidance away from the language's average activation: change vs baseline", ylabel="change", ref=0)


# ---------------------------------------------------------------- E10
E10 = Experiment("E10", "Sparse-autoencoder feature edits on the input (Gemma Scope 2)", after=["S00"], models=["gemma12b"])


@E10.step("cpu")
def jobs(ctx, _):
    from ..sae import load_sae
    sae = load_sae(ctx.spec, ctx.L)
    if sae is None:
        ctx.log("no SAE available; skipped")
        return
    frows, X = fit_sample(ctx)
    variants = list(C.VARIANTS)
    acts = torch.zeros(len(variants), sae.n, device=DEVICE)
    act_sum = torch.zeros_like(acts)
    for i, v in enumerate(variants):
        xv = X[(frows.variant == v).values]
        for a in range(0, len(xv), 512):
            z = sae.encode(xv[a:a + 512])
            acts[i] += (z > 0).float().sum(0)
            act_sum[i] += z.sum(0)
        typical = act_sum[i] / acts[i].clamp_min(1)
        acts[i] /= max(1, len(xv))
        act_sum[i] = typical
    share = acts / acts.sum(0, keepdim=True).clamp_min(1e-9)
    sel = (share.max(0).values > 0.3) & (acts.max(0).values > 0.05)
    owner = share.argmax(0)
    ctx.save("feature_stats", {"fire_rate": acts.cpu(), "selective": sel.cpu(), "owner": owner.cpu()})
    rows, vec = gen_sample(ctx, C.FOCUS, C.FOCUS_N)
    owner_scr = [C.VARIANTS[variants[j]][1] for j in owner.tolist()]
    out = {k: [] for k in ("ablate_foreign", "ablate_own", "boost_own")}
    cache = {}
    for i, r in enumerate(rows.itertuples()):
        if r.variant not in cache:
            own_f = sel & torch.tensor([s in T.own_scripts(r.variant) for s in owner_scr], device=DEVICE)
            foreign_f = sel & torch.tensor([T.is_foreign(s, r.variant) for s in owner_scr], device=DEVICE)
            rate = acts[variants.index(r.variant)] * own_f
            top = torch.zeros_like(own_f)
            top[rate.topk(min(20, int(own_f.sum()) or 1)).indices] = True
            cache[r.variant] = (own_f, foreign_f, top & own_f)
        own_f, foreign_f, top = cache[r.variant]
        x = vec[i:i + 1].to(DEVICE)
        a = sae.encode(x)[0]
        out["ablate_foreign"].append(x[0] - (a * foreign_f) @ sae.W_dec)
        out["ablate_own"].append(x[0] - (a * own_f) @ sae.W_dec)
        out["boost_own"].append(x[0] + ((top & (a == 0)).float() * act_sum[variants.index(r.variant)]) @ sae.W_dec)
    for k, vs in out.items():
        ctx.add_job(k, rows.assign(edit=k), torch.stack(vs).cpu(), gold=vec)


@E10.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    if not len(res):
        return
    t = compare_to_baseline(ctx, res, ["edit"])
    ctx.table(t, "sae_edits")
    for m, lab in OUTCOMES[:6]:
        ctx.plots.bar(t.rename(columns={"edit": "variant"}), "variant", m, ctx.fig(f"sae_{m}"), lo=f"{m}_lo", hi=f"{m}_hi", sort=False,
                      color_by_variant=False, title=f"{lab} after SAE feature edits", ylabel=lab)


# ---------------------------------------------------------------- E11
E11 = Experiment("E11", "Decoding constraints inside quotes: script mask, held-out language lexicon, and an oracle copy bound", after=["S00"])


def _in_quote(text):
    i = text.find("<explanation>")
    t = text[i:] if i >= 0 else text
    if t.count('"') % 2 == 1:
        return True
    return t.rfind("“") > t.rfind("”") or t.rfind("「") > t.rfind("」")


@processor("script_mask")
def script_mask(av, payload):
    tok = av.tok
    ntok = len(tok)

    def fn(step, gen_ids, lg, keys):
        for i, ids in enumerate(gen_ids):
            if not ids or not _in_quote(tok.decode(ids)):
                continue
            v = keys[i][0]
            tail = ids[-6:]
            for c in lg[i].topk(min(200, lg.shape[-1])).indices.tolist():
                if c >= ntok:
                    lg[i, c] = float("-inf")
                    continue
                if any(T.is_foreign(sc, v) for sc in T.new_scripts(tok, tail, c)):
                    lg[i, c] = float("-inf")
                else:
                    break
        return lg
    return fn


@processor("allowed_tokens")
def allowed_tokens(av, payload):
    """Inside quotes, only tokens from an allowed set: per passage (oracle copy bound) or per language (held-out lexicon)."""
    tok, allowed, by, cache = av.tok, payload["allowed"], payload["by"], {}
    always = torch.tensor(payload["always"], device=DEVICE)

    def mask_for(key, width):
        k = key[0] if by == "variant" else (key[0], int(key[1]))
        if k not in cache:
            m = torch.zeros(width, dtype=torch.bool, device=DEVICE)
            n = min(width, len(always))
            m[:n] = always[:n]
            ids = allowed.get(k, [])
            if ids:
                m[torch.tensor(ids, dtype=torch.long, device=DEVICE)] = True
            cache[k] = m
        return cache[k]

    def fn(step, gen_ids, lg, keys):
        for i, ids in enumerate(gen_ids):
            if ids and _in_quote(tok.decode(ids)):
                lg[i, ~mask_for(keys[i], lg.shape[-1])] = float("-inf")
        return lg
    return fn


def _token_set(tok, texts):
    ids = set()
    for text in texts:
        ids |= set(tok(text, add_special_tokens=False).input_ids)
        for w in set(text.split()):
            ids |= set(tok(w, add_special_tokens=False).input_ids) | set(tok(" " + w, add_special_tokens=False).input_ids)
    return sorted(ids)


@E11.step("av")
def jobs(ctx, av):
    rows, vec = gen_sample(ctx, C.FOCUS, C.FOCUS_N)
    ctx.add_job("script_mask", rows.assign(constraint="script_mask"), vec, processor=("script_mask", {}))
    vocab = av.tok.convert_ids_to_tokens(list(range(len(av.tok))))
    always = [bool(s) and (('"' in s) or ("”" in s) or all(not ch.isalpha() for ch in av.tok.convert_tokens_to_string([s]))) for s in vocab]
    lexicon = {v: _token_set(av.tok, [t for p, t in ctx.corpus.texts(v).items() if p >= C.GEN_PASSAGES]) for v in C.FOCUS}
    ctx.add_job("language_lexicon", rows.assign(constraint="language_lexicon"), vec,
                processor=("allowed_tokens", {"allowed": lexicon, "by": "variant", "always": always}))
    oracle = {(v, int(pid)): _token_set(av.tok, [ctx.corpus.texts(v)[pid]]) for v, pid in set(zip(rows.variant, rows.passage_id))}
    ctx.add_job("copy_oracle", rows.assign(constraint="copy_oracle (upper bound)"), vec,
                processor=("allowed_tokens", {"allowed": oracle, "by": "passage", "always": always}))


@E11.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    t = ctx.table(compare_to_baseline(ctx, res, ["constraint"]), "constraints")
    for m, lab in OUTCOMES:
        ctx.plots.bar(t.rename(columns={"constraint": "variant"}), "variant", m, ctx.fig(f"constraint_{m}"), lo=f"{m}_lo", hi=f"{m}_hi", sort=False,
                      color_by_variant=False, title=f"{lab} under decoding constraints (copy_oracle = upper bound that sees the passage)", ylabel=lab)
    pv = ci_table(pd.concat([baseline(ctx, C.FOCUS, C.FOCUS_N).assign(constraint="baseline"), res]), ["variant", "constraint"], ["support", "foreign_quote"])
    ctx.table(pv, "constraints_by_variant")
    ctx.plots.grouped_bar(pv, "variant", "constraint", "support", ctx.fig("constraint_support_by_variant"), lo="support_lo", hi="support_hi",
                          title="Quote word support by language and constraint", ylabel="support")


# ---------------------------------------------------------------- E12
E12 = Experiment("E12", "Input-side fixes and the trade-off across all garbling fixes", after=["S00", "E08", "E09", "E10", "E11"])


@E12.step("cpu")
def jobs(ctx, _):
    mu = means(ctx)
    Q = lda_basis(ctx, 30)
    rows, vec = gen_sample(ctx, C.FOCUS, C.FOCUS_N)
    lang = torch.stack([mu[v] for v in rows.variant])
    edits = {"remove_language_mean_half": vec - 0.5 * (lang - mu["_global"]), "remove_language_mean": vec - (lang - mu["_global"]),
             "move_to_english_mean": vec - lang + mu["eng_Latn"], "project_out_language_subspace": vec - (vec - mu["_global"]) @ Q @ Q.T}
    for k, v in edits.items():
        ctx.add_job(k, rows.assign(fix=k), v, gold=vec)


@E12.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    t = ctx.table(compare_to_baseline(ctx, res, ["fix"]), "input_fixes")
    for m, lab in OUTCOMES:
        ctx.plots.bar(t.rename(columns={"fix": "variant"}), "variant", m, ctx.fig(f"fix_{m}"), lo=f"{m}_lo", hi=f"{m}_hi", sort=False,
                      color_by_variant=False, title=f"{lab} after input-side edits", ylabel=lab)
    pts = []
    base = baseline(ctx, C.FOCUS, C.FOCUS_N)
    keys = ["variant", "passage_id", "token_index"]
    sources = [("E08", "steer", "alpha"), ("E09", "null", "gamma"), ("E10", "edit", None), ("E11", "constraint", None), ("E12", "fix", None)]
    for eid, key, setting in sources:
        r = ctx.results(exp=eid)
        if not len(r):
            continue
        for k, g in r.groupby([key] + ([setting] if setting else [])):
            k = k if isinstance(k, tuple) else (k,)
            rec = {"method": f"{eid} {k[0]}", "setting": str(k[1]) if len(k) > 1 else "-", "n": len(g)}
            for m, _ in OUTCOMES:
                rec[f"delta_{m}"], rec[f"delta_{m}_lo"], rec[f"delta_{m}_hi"] = paired_delta(base, g, keys, m)
            pts.append(rec)
    if not pts:
        return
    pts = ctx.table(pd.DataFrame(pts), "tradeoff")
    pts["variant"] = pts.method + " " + pts.setting
    for content in ["identify_top1", "support", "fve"]:
        ctx.plots.scatter(pts, f"delta_{content}", "delta_foreign_quote", ctx.fig(f"tradeoff_{content}"), label="variant",
                          title="Change vs baseline on the same tokens: wrong-script quoting vs content kept",
                          xlabel=f"change in {content} (right = more content kept)", ylabel="change in foreign-script quote rate (down = better)")
