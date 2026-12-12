import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import config as C
from .. import text as T
from ..evaluate import ci_table, paired_delta
from ..linalg import linear_cka, random_basis
from ..models import DEVICE, chunks, rms_scale
from ..pipeline import Experiment
from .garbling import OUTCOMES, quote_rows
from .language import VARIANTS, language_tokens
from .shared import baseline, gen_sample, lda_basis, means

MATS = {"q_proj": ("read", "attn"), "k_proj": ("read", "attn"), "v_proj": ("read", "attn"), "o_proj": ("write", "attn"),
        "gate_proj": ("read", "mlp"), "up_proj": ("read", "mlp"), "down_proj": ("write", "mlp")}


def _local(repo):
    if Path(repo).is_dir():
        return Path(repo)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"]))


def _index(path):
    idx = path / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
        return {k: path / f for k, f in wm.items()}
    out = {}
    from safetensors import safe_open
    for f in path.glob("*.safetensors"):
        with safe_open(str(f), "pt") as h:
            out.update({k: f for k in h.keys()})
    return out


def _by_suffix(index):
    out = {}
    for k, f in index.items():
        if "vision" in k or "multi_modal" in k:
            continue
        m = re.search(r"layers\.(\d+)\.(.+)$", k)
        if m:
            out[f"{m.group(1)}.{m.group(2)}"] = (k, f)
        elif k.endswith("embed_tokens.weight"):
            out["embed"] = (k, f)
    return out


def _get(entry):
    from safetensors import safe_open
    k, f = entry
    with safe_open(str(f), "pt", device=DEVICE if DEVICE == "cpu" else "cuda:0") as h:
        return h.get_tensor(k).float()


# ---------------------------------------------------------------- E37
E37 = Experiment("E37", "What fine-tuning changed: SVD of verbalizer minus base weights, aligned with each layer's language subspace", after=["S00"])


@E37.step("cpu")
def analyze(ctx, _):
    base = _by_suffix(_index(_local(ctx.spec["base"])))
    av = _by_suffix(_index(_local(ctx.spec["av"])))
    gemma = "gemma" in ctx.spec["base"].lower()
    from ..linalg import lda
    from .shared import layer_sample
    lrows, LV = layer_sample(ctx)
    ylab = pd.factorize(lrows.variant)[0]
    bases = {}

    def basis(l):
        if l not in bases:
            bases[l] = lda(torch.from_numpy(np.ascontiguousarray(LV[l])).float(), ylab, 30).to(DEVICE)
        return bases[l]
    nl = max(int(k.split(".")[0]) for k in base if k[0].isdigit()) + 1
    rows = []
    for l in range(nl):
        norms = {}
        for name in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            key = f"{l}.{name}.weight"
            if key in base:
                w = _get(base[key])
                norms[name] = (1 + w) if gemma else w
        for mat, (kind, block) in MATS.items():
            key = next((k for k in base if k.startswith(f"{l}.") and k.endswith(f"{block if block == 'mlp' else 'self_attn'}.{mat}.weight")), None)
            if key is None or key not in av:
                continue
            Wb, Wa = _get(base[key]), _get(av[key])
            if Wb.shape != Wa.shape:
                continue
            D = Wa - Wb
            if kind == "read":
                g = norms.get("input_layernorm") if block == "attn" else norms.get("pre_feedforward_layernorm" if gemma else "post_attention_layernorm")
                M = D * g[None, :] if g is not None else D
            else:
                g = norms.get("post_attention_layernorm" if block == "attn" else "post_feedforward_layernorm") if gemma else None
                M = g[:, None] * D if g is not None else D
            U, S, V = torch.svd_lowrank(M, q=40, niter=4)
            dirs = V[:, :8] if kind == "read" else U[:, :8]
            fro2 = float((M ** 2).sum())
            rows.append({"layer": l, "matrix": mat, "relative_change": float(D.norm() / Wb.norm().clamp_min(1e-12)),
                         "top8_energy": float((S[:8] ** 2).sum() / max(fro2, 1e-20)), "sv1": float(S[0]),
                         "lda_alignment": float((basis(l - 1 if kind == "read" else l).T @ dirs).pow(2).sum() / 8) if (kind == "write" or l > 0) else np.nan,
                         "random_expectation": 30 / ctx.d})
            del Wb, Wa, D, M
    df = ctx.table(pd.DataFrame(rows), "weight_change")
    for m, lab in [("relative_change", "||ΔW|| / ||W||"), ("top8_energy", "share of change in top 8 directions"), ("lda_alignment", "overlap with language subspace")]:
        mat = df.pivot(index="layer", columns="matrix", values=m)
        ctx.plots.heatmap(mat.values, list(mat.index), list(mat.columns), ctx.fig(f"weights_{m}"), title=f"Fine-tuning change: {lab}", ylabel="layer")
    g = df.groupby("layer")[["lda_alignment", "random_expectation"]].mean().reset_index().melt(id_vars="layer", var_name="kind", value_name="overlap")
    ctx.plots.line(g, "layer", "overlap", ctx.fig("lda_alignment_by_layer"), hue="kind", vline=ctx.L,
                   title="Do the main weight changes point into the language subspace?", ylabel="mean squared cosine")
    if "embed" in base and "embed" in av:
        Eb, Ea = _get(base["embed"]), _get(av["embed"])
        if Eb.shape == Ea.shape:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(ctx.spec["av"])
            n = min(len(tok), Eb.shape[0])
            nb, da = Eb[:n].float().norm(dim=-1), (Ea[:n].float() - Eb[:n].float()).norm(dim=-1)
            dn = (da / torch.maximum(nb, nb.median())).cpu()
            vs = T.vocab_scripts(tok, ctx.run.out / "cache" / "vocab_scripts_av.npy")[:n]
            top = dn.topk(1000).indices.numpy()
            share = pd.DataFrame({"script": vs[top]}).value_counts(normalize=True).rename("top_changed").reset_index()
            allv = pd.DataFrame({"script": vs[:len(dn)]}).value_counts(normalize=True).rename("vocabulary").reset_index()
            sh = ctx.table(share.merge(allv, on="script", how="outer").fillna(0), "embedding_change_by_script")
            ctx.plots.grouped_bar(sh.melt(id_vars="script", var_name="set", value_name="share"), "script", "set", "share", ctx.fig("embedding_change_by_script"),
                                  title="Scripts among the 1000 most-changed input embeddings", ylabel="share")
            ctx.table(pd.DataFrame({"token": [tok.decode([int(i)]) for i in top[:100]], "relative_change": dn[top[:100]].numpy(),
                                    "abs_change": da[top[:100]].cpu().numpy(), "base_norm": nb[top[:100]].cpu().numpy()}), "top_changed_tokens")


# ---------------------------------------------------------------- E38
E38 = Experiment("E38", "Direct logit attribution: which verbalizer heads write the language name and the first quoted token", after=["S00"])


@E38.step("av")
def dla(ctx, av):
    res = baseline(ctx)
    grows, G = gen_sample(ctx)
    keymap = {(r.variant, r.passage_id, r.token_index): i for i, r in enumerate(grows.itertuples())}
    key = lambda r: keymap[(r.variant, r.passage_id, r.token_index)]
    items = []
    for r in res[res.names_language.astype(bool)].groupby("variant").head(20).itertuples():
        _, off = av.encode_targets([r.raw])
        idx = language_tokens(r.raw, r.language_named, off[0])
        if idx:
            items.append((key(r), r.raw, "language", idx[0], r.variant))
    for r in quote_rows(res, av, max_per_variant=20).itertuples():
        items.append((key(r), r.raw, "quote_" + r.qkind, r.qtok[0], r.variant))
    nl, H = av.n_layers, av.n_heads
    WU = av.unembed()
    WUm = sum(WU[i:i + 16384].float().sum(0) for i in range(0, WU.shape[0], 16384)) / WU.shape[0]
    acc = {}
    last = nl - 1
    bs = max(1, av.bs // 16)
    with torch.no_grad():
        for b in chunks(items, bs):
            f = av.forced(G[[x[0] for x in b]], [x[1] for x in b])
            sh, sa, si, so = {}, {}, {}, {}
            layers = list(range(nl))
            with av.capture(layers, sh, "heads"), av.capture(layers, sa, "attn_out"), av.capture(layers, si, "in"), av.capture(layers, so, "out"):
                av.model(inputs_embeds=f["embeds"], attention_mask=f["mask"], logits_to_keep=1, use_cache=False)
            for i, (_, _, kind, j, v) in enumerate(b):
                p = f["content"][i][j]
                tgt = f["targets"][i][j]
                dv = av.dla_vector(so[last][i, p], WU[tgt].float() - WUm)
                heads = torch.zeros(nl, H)
                mlp = torch.zeros(nl)
                for l in range(nl):
                    hc = av.head_contributions(l, sh[l][i, p], sa[l][i, p])
                    heads[l] = (hc @ dv).cpu()
                    mlp[l] = float(((so[l][i, p] - si[l][i, p]).float() - hc.sum(0)) @ dv)
                key = (kind, C.VARIANTS[v][2])
                a = acc.setdefault(key, [torch.zeros(nl, H), torch.zeros(nl), 0])
                a[0] += heads
                a[1] += mlp
                a[2] += 1
    out = {k: {"heads": h / n, "mlp": m / n, "n": n} for k, (h, m, n) in acc.items()}
    ctx.save("dla", out)


@E38.step("cpu")
def analyze(ctx, _):
    d = ctx.load("dla")
    kinds = sorted({k for k, _ in d})
    tops = []
    for kind in kinds:
        ks = [k for k in d if k[0] == kind]
        n = sum(d[k]["n"] for k in ks)
        heads = sum(d[k]["heads"] * d[k]["n"] for k in ks) / n
        nl, H = heads.shape
        ctx.plots.heatmap(heads.numpy(), list(range(nl)), list(range(H)), ctx.fig(f"dla_heads_{kind}"), center=0,
                          title=f"Direct logit attribution per head: {kind.replace('_', ' ')} token (n = {n})", xlabel="head", ylabel="layer")
        mlp = pd.DataFrame([{"layer": l, "group": k[1], "mlp": float(d[k]["mlp"][l])} for k in ks for l in range(nl)])
        ctx.plots.line(mlp, "layer", "mlp", ctx.fig(f"dla_mlp_{kind}"), hue="group", title=f"Direct logit attribution per MLP: {kind.replace('_', ' ')}",
                       ylabel="logit contribution")
        flat = heads.flatten()
        for i in flat.argsort(descending=True)[:20].tolist():
            tops.append({"kind": kind, "layer": i // H, "head": i % H, "dla": float(flat[i])})
    ctx.table(pd.DataFrame(tops), "top_heads")
    if any(k[0] == "quote_own" for k in d) and any(k[0] == "quote_foreign" for k in d):
        avg = lambda kind: sum(d[k]["heads"] * d[k]["n"] for k in d if k[0] == kind) / sum(d[k]["n"] for k in d if k[0] == kind)
        diff = avg("quote_own") - avg("quote_foreign")
        ctx.plots.heatmap(diff.numpy(), list(range(diff.shape[0])), list(range(diff.shape[1])), ctx.fig("dla_own_minus_foreign"), center=0,
                          title="Head DLA: own-script minus foreign-script first quote token", xlabel="head", ylabel="layer")


# ---------------------------------------------------------------- E39
E39 = Experiment("E39", "Where in the verbalizer the injected vector is used, for each part of the explanation", after=["S00"])
PARTS = ["frame", "quote", "context", "final"]


@E39.step("av")
def attribute(ctx, av):
    mu = means(ctx)["_global"]
    res = baseline(ctx).groupby("variant").head(25).reset_index(drop=True)
    grows, G = gen_sample(ctx)
    keymap = {(r.variant, r.passage_id, r.token_index): i for i, r in enumerate(grows.itertuples())}
    vec = G[[keymap[(r.variant, r.passage_id, r.token_index)] for r in res.itertuples()]]
    nl = av.n_layers
    layers = list(range(nl))
    A = np.full((len(res), len(PARTS), nl + 1), np.nan, np.float32)
    exact = np.full((len(res), len(PARTS)), np.nan, np.float32)
    bs = max(1, av.gbs)
    for a in range(0, len(res), bs):
        sub = res.iloc[a:a + bs]
        raws = sub.raw.tolist()
        B = len(sub)
        with torch.no_grad():
            fn = av.forced(mu.expand(B, -1), raws)
            stn = av.run(fn, layers=layers)
            null_slot = {l: stn[l][:, av.slot].float() for l in layers}
            null_emb = fn["slot"][:, av.slot].float()
            lpn = [av.logits_from_resid(stn["last"][i, fn["content"][i]]).log_softmax(-1).gather(-1, torch.tensor(fn["targets"][i], device=DEVICE)[:, None]).squeeze(-1)
                   for i in range(B)]
        f = av.forced(vec[a:a + B], raws, grad=True)
        parts = [T.token_parts(r, o) for r, o in zip(raws, f["offsets"])]
        with torch.enable_grad():
            st = av.run(f, layers=layers, detach=False)
            for l in layers:
                st[l].retain_grad()
            lp = [av.logits_from_resid(st["last"][i, f["content"][i]]).log_softmax(-1).gather(-1, torch.tensor(f["targets"][i], device=DEVICE)[:, None]).squeeze(-1)
                  for i in range(B)]
            for k, part in enumerate(PARTS):
                masks = [torch.tensor([p == part for p in parts[i]], device=DEVICE) for i in range(B)]
                if not any(m.any() for m in masks):
                    continue
                M = sum((lp[i] * masks[i]).sum() / masks[i].sum().clamp_min(1) for i in range(B))
                for l in layers:
                    st[l].grad = None
                f["slot"].grad = None
                M.backward(retain_graph=k < len(PARTS) - 1)
                for i in range(B):
                    if not masks[i].any():
                        continue
                    A[a + i, k, 0] = float(f["slot"].grad[i, av.slot].float() @ (f["slot"][i, av.slot].float() - null_emb[i]))
                    for l in layers:
                        A[a + i, k, l + 1] = float(st[l].grad[i, av.slot].float() @ (st[l][i, av.slot].detach().float() - null_slot[l][i]))
                    exact[a + i, k] = float(((lp[i].detach() - lpn[i]) * masks[i]).sum() / masks[i].sum())
    ctx.save("attr", {"A": A, "exact": exact, "rows": res[["variant", "passage_id", "token_index", "fve"]]})


@E39.step("cpu")
def analyze(ctx, _):
    d = ctx.load("attr")
    A, ex, rows = d["A"], d["exact"], d["rows"]
    grp = rows.variant.map(lambda v: C.VARIANTS[v][2]).values
    rec = []
    for k, part in enumerate(PARTS):
        for g in np.unique(grp):
            m = grp == g
            for l in range(A.shape[2]):
                rec.append({"part": part, "group": g, "depth": l, "attribution": float(np.nanmean(A[m, k, l]))})
    rec = ctx.table(pd.DataFrame(rec), "attribution_by_depth")
    for part in PARTS:
        ctx.plots.line(rec[rec.part == part], "depth", "attribution", ctx.fig(f"depth_{part}"), hue="group",
                       title=f"Linear estimate of the input's effect on the {part}, read at each verbalizer layer (0 = embedding)",
                       xlabel="verbalizer layer (0 = input embedding)", ylabel="log-prob per token")
    sc = pd.DataFrame({"part": np.repeat(PARTS, len(rows)), "estimate": A[:, :, 0].T.flatten(), "exact": ex.T.flatten()}).dropna()
    ctx.plots.scatter(sc.assign(variant=sc.part), "exact", "estimate", ctx.fig("estimate_vs_exact"), label="part", annotate=False, hue="part", diagonal=True,
                      title="Attribution at the input vs exact real-minus-null log-prob", xlabel="exact (nats per token)", ylabel="attribution estimate")
    ctx.table(sc.groupby("part").apply(lambda g: g.estimate.corr(g.exact), include_groups=False).reset_index(name="correlation"), "estimate_vs_exact")


# ---------------------------------------------------------------- E40
E40 = Experiment("E40", "Ablating the verbalizer heads found by attribution and DLA", after=["S00", "E07", "E38"])


@E40.step("cpu")
def jobs(ctx, _):
    f7, f38 = ctx.run.out / "E07" / "tables" / "heads_ranked.csv", ctx.run.out / "E38" / "tables" / "top_heads.csv"
    if not f7.exists() or not ctx.has("head_means", exp="E07"):
        ctx.log("E07 produced no head ranking; skipped")
        return
    ranked = pd.read_csv(f7)
    means_ = ctx.load("head_means", exp="E07")
    dla = pd.read_csv(f38) if f38.exists() else pd.DataFrame(columns=["kind", "layer", "head"])
    rows, vec = gen_sample(ctx, C.FOCUS, C.FOCUS_N)
    nl = means_.shape[0]
    H = int(ranked["head"].max()) + 1
    as_map = lambda df: {int(l): g["head"].astype(int).tolist() for l, g in df.groupby("layer")}
    mean_map = lambda hm: {l: means_[l] for l in hm}
    rng = np.random.default_rng(C.SEED)
    sets = {f"script_heads_k{k}": ranked.head(k) for k in (5, 10, 20)}
    sets["language_heads_k10"] = dla[dla.kind == "language"].head(10)
    flat = rng.choice(nl * H, 10, replace=False)
    sets["random_k10"] = pd.DataFrame({"layer": flat // H, "head": flat % H})
    for name, df in sets.items():
        if not len(df):
            continue
        hm = as_map(df)
        ctx.add_job(name, rows.assign(ablated=name), vec, ablate=(hm, mean_map(hm)))


@E40.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    if not len(res):
        return
    base = baseline(ctx, C.FOCUS, C.FOCUS_N)
    d = []
    for name, g in res.groupby("ablated"):
        for m in [m for m, _ in OUTCOMES] + ["names_language", "language_correct"]:
            mean, lo, hi = paired_delta(base, g, ["variant", "passage_id", "token_index"], m)
            d.append({"ablated": name, "metric": m, "delta": mean, "lo": lo, "hi": hi})
    d = ctx.table(pd.DataFrame(d), "deltas")
    ctx.plots.grouped_bar(d, "metric", "ablated", "delta", ctx.fig("ablation_deltas"), lo="lo", hi="hi",
                          title="Change after mean-ablating verbalizer heads during generation", ylabel="change vs baseline")


# ---------------------------------------------------------------- E41
E41 = Experiment("E41", "How far the verbalizer drifted from the base model: CKA per layer and SAE feature diffing", after=["S00"])


def _drift_inputs(ctx, tok, prefix):
    res = baseline(ctx).sample(n=min(200, len(baseline(ctx))), random_state=C.SEED)
    rng = np.random.default_rng(C.SEED)
    seqs, pos = [], []
    for raw in res.raw:
        ids = prefix + tok(raw, add_special_tokens=False).input_ids[:96]
        cand = list(range(len(prefix) + 2, len(ids)))
        if len(cand) < 4:
            continue
        seqs.append(ids)
        pos.append(sorted(rng.choice(cand, size=min(16, len(cand)), replace=False).tolist()))
    return seqs, pos


def _prefix(tok):
    plain = tok("a", add_special_tokens=False).input_ids
    wrapped = tok("a", add_special_tokens=True).input_ids
    return wrapped[:wrapped.index(plain[0])]


def _states(model_obj, seqs, pos):
    nl = model_obj.n_layers
    out = []
    for s, p in zip(seqs, pos):
        st = {}
        with torch.no_grad(), model_obj.capture(range(nl), st):
            model_obj.model(input_ids=torch.tensor([s], device=DEVICE), logits_to_keep=1, use_cache=False)
        out.append(torch.stack([st[l][0, p] for l in range(nl)], 1).bfloat16().cpu())
    return torch.cat(out)


@E41.step("av")
def av_states(ctx, av):
    from transformers import AutoTokenizer
    btok = AutoTokenizer.from_pretrained(ctx.spec["base"])
    seqs, pos = _drift_inputs(ctx, av.tok, _prefix(btok))
    used = sorted({t for s in seqs for t in s})
    if btok.convert_ids_to_tokens(used) != av.tok.convert_ids_to_tokens(used):
        ctx.log("base and verbalizer tokenizers disagree on these ids; drift analysis skipped")
        ctx.save("skip.json", {"skip": True})
        return
    ctx.save("inputs", {"seqs": seqs, "pos": pos})
    ctx.save("av_states", _states(av, seqs, pos))


@E41.step("base")
def compare(ctx, base):
    if ctx.has("skip.json"):
        return
    inp = ctx.load("inputs")
    A = ctx.load("av_states").float()
    Bs = _states(base, inp["seqs"], inp["pos"]).float()
    rows = []
    for l in range(A.shape[1]):
        rows.append({"layer": l, "cka": linear_cka(A[:, l], Bs[:, l]),
                     "cosine": float(torch.nn.functional.cosine_similarity(A[:, l], Bs[:, l], dim=-1).mean())})
    ctx.save("cka", pd.DataFrame(rows))
    from ..sae import load_sae
    sae = load_sae(ctx.spec, ctx.L)
    if sae is None:
        return
    xa, xb = A[:, ctx.L].to(DEVICE), Bs[:, ctx.L].to(DEVICE)
    za, zb = sae.encode(xa), sae.encode(xb)
    fve = lambda x, z: float(1 - ((sae.decode(z) - x) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())
    fa, fb = (za > 0).float().mean(0), (zb > 0).float().mean(0)
    diff = (fa - fb).cpu()
    top = diff.abs().topk(50).indices
    ctx.save("sae_diff", {"fve_av": fve(xa, za), "fve_base": fve(xb, zb),
                          "top": pd.DataFrame({"feature": top.numpy(), "fire_av": fa.cpu()[top].numpy(), "fire_base": fb.cpu()[top].numpy()})})


@E41.step("cpu")
def analyze(ctx, _):
    if ctx.has("skip.json"):
        return
    c = ctx.table(ctx.load("cka"), "cka")
    long = c.melt(id_vars="layer", var_name="measure", value_name="similarity")
    ctx.plots.line(long, "layer", "similarity", ctx.fig("cka_by_layer"), hue="measure", vline=ctx.L,
                   title="Same text through base and verbalizer: similarity of internal states", ylabel="similarity")
    if ctx.has("sae_diff"):
        s = ctx.load("sae_diff")
        ctx.table(pd.DataFrame([{"sae_fve_on_verbalizer": s["fve_av"], "sae_fve_on_base": s["fve_base"]}]), "sae_fit")
        ctx.table(s["top"], "sae_features_changed")
        t = s["top"].head(25).assign(label=lambda d: "f" + d.feature.astype(str))
        ctx.plots.grouped_bar(t.melt(id_vars=["feature", "label"], value_vars=["fire_av", "fire_base"], var_name="model", value_name="firing"), "label", "model",
                              "firing", ctx.fig("sae_features_changed"), title=f"Layer-{ctx.L} SAE features whose firing changed most", ylabel="firing rate")
