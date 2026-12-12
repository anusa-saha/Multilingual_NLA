from collections import Counter

import numpy as np
import pandas as pd
import torch

from .. import config as C
from .. import text as T
from ..evaluate import ci_table, paired_delta
from ..linalg import probe_tuned
from ..models import DEVICE, chunks
from ..pipeline import Experiment
from .garbling import OUTCOMES
from .language import VARIANTS, labels
from .shared import baseline, fit_sample, gen_sample, means

K_HEADS = 16


# ---------------------------------------------------------------- E31
E31 = Experiment("E31", "Word-assembly heads in the base model: find them by attention, then ablate them", after=["S00"])


def word_masks(df, T_len, offset):
    """same: from the last piece of a multi-piece word to its earlier pieces.
    ctrl: from the first piece of a word to the previous token, which belongs to another word (controls for local attention)."""
    same = torch.zeros(T_len, T_len, dtype=torch.bool)
    ctrl = torch.zeros(T_len, T_len, dtype=torch.bool)
    w = df.word_index.values
    fin = df.word_final.fillna(False).values.astype(bool)
    pieces, pidx = df.pieces.values, df.piece_index.values
    for i in range(len(df)):
        q = offset + i
        if fin[i] and pieces[i] > 1:
            ks = [offset + j for j in range(max(0, i - pieces[i] + 1), i) if w[j] == w[i]]
            if ks:
                same[q, ks] = True
        if pidx[i] == 0 and i > 0:
            ctrl[q, q - 1] = True
    return same, ctrl


@E31.step("base_eager")
def scores(ctx, base):
    L, nl, H, hd = ctx.L, base.n_layers, base.n_heads, base.head_dim
    layers = list(range(L + 1))
    ws, pv = torch.zeros(nl, H, device=DEVICE), torch.zeros(nl, H, device=DEVICE)
    hsum = torch.zeros(nl, H * hd, dtype=torch.float64, device=DEVICE)
    state = {"nq": 0, "nc": 0, "ntok": 0}
    hs = []
    for l in layers:
        def attn_hook(m, i, o, l=l):
            A = o[1].float()
            ws[l] += (A * state["same"][:, None]).sum((0, 2, 3))
            pv[l] += (A * state["prev"][:, None]).sum((0, 2, 3))

        def head_hook(m, a, l=l):
            hsum[l] += (a[0].float() * state["mask"][..., None]).sum((0, 1)).double()
        hs.append(base.layers[l].self_attn.register_forward_hook(attn_hook))
        hs.append(base.layers[l].self_attn.o_proj.register_forward_pre_hook(head_hook))
    try:
        with torch.no_grad():
            for v in C.FOCUS:
                tok = ctx.corpus.tokens(v)
                pids = sorted(p for p in tok.passage_id.unique() if p < C.GEN_PASSAGES)
                for b in chunks(pids, max(1, base.bs // 4)):
                    seqs = [base.wrap(ctx.corpus.passage_ids(v)[p]) for p in b]
                    ids, mask = base._pad(seqs)
                    Tl = ids.shape[1]
                    sm = [word_masks(tok[tok.passage_id == p].sort_values("token_index"), Tl, base.offset) for p in b]
                    state["same"] = torch.stack([s for s, _ in sm]).to(DEVICE)
                    state["prev"] = torch.stack([p for _, p in sm]).to(DEVICE)
                    state["mask"] = mask.float()
                    state["nq"] += int(state["same"].any(-1).sum())
                    state["nc"] += int(state["prev"].any(-1).sum())
                    state["ntok"] += int(mask.sum())
                    base.model(input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    same_mass = (ws / max(1, state["nq"])).cpu()
    prev = (pv / max(1, state["nc"])).cpu()
    score = same_mass - prev
    means_ = (hsum / max(1, state["ntok"])).float().cpu()
    flat = [(float(score[l, h]), l, h) for l in layers for h in range(H)]
    flat.sort(reverse=True)
    k = min(K_HEADS, len(flat) // 2)
    top = flat[:k]
    rng = np.random.default_rng(C.SEED)
    rest = flat[k:]
    rand = [rest[i] for i in rng.choice(len(rest), k, replace=False)]
    to_map = lambda lst: {l: [h for _, l2, h in lst if l2 == l] for l in sorted({l for _, l, _ in lst})}
    ctx.save("heads", {"score": score, "same_mass": same_mass, "prev": prev, "means": means_, "top": to_map(top), "random": to_map(rand)})


@E31.step("base")
def ablate(ctx, base):
    hd = ctx.load("heads")
    rows, vec0 = gen_sample(ctx, C.FOCUS, C.FOCUS_N)
    keys = list(dict.fromkeys(zip(rows.variant, rows.passage_id)))
    seqs = [base.wrap(ctx.corpus.passage_ids(v)[p]) for v, p in keys]
    positions = [rows.position[(rows.variant == v) & (rows.passage_id == p)].tolist() for v, p in keys]
    look = {k: i for i, k in enumerate(keys)}
    chk = []
    for cond in ("top", "random"):
        means_ = {l: hd["means"][l] for l in hd[cond]}
        with base.ablate_heads(hd[cond], means_):
            hid = base.hidden(seqs, [ctx.L], positions=positions)
            lp = base.token_logprobs(seqs[:40])
        vec = torch.stack([hid[look[(r.variant, r.passage_id)]][ctx.L][positions[look[(r.variant, r.passage_id)]].index(r.position)] for r in rows.itertuples()])
        ctx.add_job(f"ablate_{cond}", rows.assign(ablated=cond), vec)
        last = base.n_layers - 1
        chk.append({"cond": cond, "cos_to_original": float(torch.nn.functional.cosine_similarity(vec, vec0, dim=-1).mean()),
                    "nll": float(np.mean([-x[last][0][base.offset:].mean().item() for x in lp]))})
    lp = base.token_logprobs(seqs[:40])
    chk.append({"cond": "none", "cos_to_original": 1.0, "nll": float(np.mean([-x[base.n_layers - 1][0][base.offset:].mean().item() for x in lp]))})
    ctx.save("checks", pd.DataFrame(chk))


@E31.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    hd = ctx.load("heads")
    nl, H = hd["score"].shape
    ctx.plots.heatmap(hd["score"].numpy()[:ctx.L + 1], list(range(ctx.L + 1)), list(range(H)), ctx.fig("word_assembly_scores"), center=0,
                      title="Word-assembly score: attention to earlier pieces of the same word minus attention to a previous other word", xlabel="head", ylabel="layer")
    ctx.plots.heatmap(hd["same_mass"].numpy()[:ctx.L + 1], list(range(ctx.L + 1)), list(range(H)), ctx.fig("same_word_attention"), cmap="magma",
                      title="Attention from a word's last piece to its earlier pieces", xlabel="head", ylabel="layer")
    ctx.plots.heatmap(hd["prev"].numpy()[:ctx.L + 1], list(range(ctx.L + 1)), list(range(H)), ctx.fig("previous_token_scores"), cmap="magma",
                      title="Attention from a word's first piece to the previous (other-word) token", xlabel="head", ylabel="layer")
    ctx.table(ctx.load("checks"), "ablation_checks")
    res = ctx.results()
    base = baseline(ctx, C.FOCUS, C.FOCUS_N)
    d = []
    for cond, g in res.groupby("ablated"):
        for subset, m_ in (("all tokens", lambda x: x), ("last piece of 2+ piece word", lambda x: x[(x.pieces > 1) & x.word_final.astype(bool)]),
                           ("single-token word", lambda x: x[x.pieces <= 1])):
            for m, _ in OUTCOMES:
                mean, lo, hi = paired_delta(m_(base), m_(g), ["variant", "passage_id", "token_index"], m)
                d.append({"ablated": cond, "subset": subset, "metric": m, "delta": mean, "lo": lo, "hi": hi})
    d = ctx.table(pd.DataFrame(d), "deltas")
    for m in ["final_exact", "identify_top1", "support", "fve"]:
        s = d[d.metric == m]
        ctx.plots.grouped_bar(s, "subset", "ablated", "delta", ctx.fig(f"ablation_{m}"), lo="lo", hi="hi",
                              title=f"Change in {m}: word-assembly heads vs random heads removed", ylabel="change")


# ---------------------------------------------------------------- E32
E32 = Experiment("E32", "Cross-script patching: one word's native-script state patched into romanized text, layer by layer", after=["S00"])


def aligned_words(corpus, rom, nat, max_pid):
    tr, tn = corpus.tokens(rom), corpus.tokens(nat)
    out = {}
    for p in range(max_pid):
        a, b = tr[tr.passage_id == p], tn[tn.passage_id == p]
        pairs = []
        for s in sorted(set(a.sentence_index) & set(b.sentence_index)):
            sa, sb = a[(a.sentence_index == s) & a.word_final.astype(bool)], b[(b.sentence_index == s) & b.word_final.astype(bool)]
            aligned = sa.sentence_aligned.fillna(False).astype(bool).all() and sb.sentence_aligned.fillna(False).astype(bool).all()
            if aligned and len(sa) == len(sb) and len(sa) > 0:
                pairs += list(zip(sa.position.tolist(), sb.position.tolist(), sa.token_index.tolist()))
        if pairs:
            out[p] = pairs
    return out


def _patched_states(base, seqs, layer, patches):
    """Each sequence ends at the patched word; the residual at (layer, last position) is replaced; returns the layer-L state there."""
    def edits(items):
        def f(h):
            h = h.clone()
            for j, (_, s, v) in enumerate(items):
                h[j, len(s) - 1] = v.to(h.device, h.dtype)
            return h
        return {layer: f}

    def fn(items, store, ids, mask):
        return [store[base.L][j, len(s) - 1].float().cpu() for j, (_, s, _) in enumerate(items)]
    return torch.stack(base.map(seqs, [base.L], fn, edits=edits, extra=patches))


@E32.step("base")
def patch(ctx, base):
    L = ctx.L
    grid = sorted({0, L // 4, L // 2, 3 * L // 4, L})
    pairs = [(r, n) for r, n in C.SCRIPT_PAIRS if not r.startswith("zho")]
    rng = np.random.default_rng(C.SEED)
    cos = []
    for rom, nat in pairs:
        al = aligned_words(ctx.corpus, rom, nat, C.GEN_PASSAGES)
        words = [(p, a, b, t) for p in sorted(al) for a, b, t in al[p]]
        if not words:
            continue
        words = [words[i] for i in sorted(rng.choice(len(words), size=min(300, len(words)), replace=False))]
        pids = sorted({w[0] for w in words})
        npos = {p: [b for q, _, b, _ in words if q == p] for p in pids}
        rpos = {p: [a for q, a, _, _ in words if q == p] for p in pids}
        nh = base.hidden([base.wrap(ctx.corpus.passage_ids(nat)[p]) for p in pids], sorted(set(grid) | {L}), positions=[npos[p] for p in pids])
        rh = base.hidden([base.wrap(ctx.corpus.passage_ids(rom)[p]) for p in pids], [L], positions=[rpos[p] for p in pids])
        pi = {p: i for i, p in enumerate(pids)}
        nat_at = lambda w, l: nh[pi[w[0]]][l][npos[w[0]].index(w[2])]
        rom_L = torch.stack([rh[pi[w[0]]][L][rpos[w[0]].index(w[1])] for w in words])
        nat_L = torch.stack([nat_at(w, L) for w in words])
        seqs = [base.wrap(ctx.corpus.passage_ids(rom)[w[0]])[:w[1] + 1] for w in words]
        tok = ctx.corpus.tokens(rom).set_index(["passage_id", "token_index"])
        meta = []
        for p, a, b, t in words:
            r = tok.loc[(p, t)]
            meta.append({"variant": rom, "passage_id": p, "token_index": t, "position": a, "token": r.token, "word_index": r.word_index,
                         "pieces": r.pieces, "piece_index": r.piece_index, "word_final": True, "native": nat})
        meta = pd.DataFrame(meta)
        n_job = min(60, len(words))
        ctx.add_job(f"{rom}_unpatched", meta.head(n_job).assign(patch_layer=-1), rom_L[:n_job])
        for l in grid:
            ph = _patched_states(base, seqs, l, [nat_at(w, l) for w in words])
            c_p = torch.nn.functional.cosine_similarity(ph, nat_L, dim=-1)
            c_r = torch.nn.functional.cosine_similarity(rom_L, nat_L, dim=-1)
            cos += [{"pair": f"{rom}->{nat}", "layer": l, "cos_patched": float(x), "cos_unpatched": float(y)} for x, y in zip(c_p, c_r)]
            ctx.add_job(f"{rom}_l{l}", meta.head(n_job).assign(patch_layer=l), ph[:n_job])
    ctx.save("cos", pd.DataFrame(cos))


@E32.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    cos = ctx.load("cos")
    g = cos.groupby(["pair", "layer"])[["cos_patched", "cos_unpatched"]].mean().reset_index()
    ctx.table(g, "cosine")
    ctx.plots.line(g, "layer", "cos_patched", ctx.fig("cosine_by_layer"), hue="pair", vline=ctx.L,
                   title=f"Layer-{ctx.L} state of a romanized word after patching in its native-script state at one layer", xlabel="layer patched",
                   ylabel="cosine to native-script state")
    res = ctx.results()
    res["names_native_script"] = res.quote_script.isin(["Devanagari", "Arabic", "Bengali", "Sinhala", "Cyrillic"]).where(res.quote_script.notna())
    t = ci_table(res, ["variant", "patch_layer"], ["names_native_script", "names_language", "language_correct", "identify_top1", "fve"])
    ctx.table(t, "explanations")
    for m in ["names_native_script", "language_correct", "identify_top1"]:
        ctx.plots.line(t, "patch_layer", m, ctx.fig(f"explanations_{m}"), hue="variant", vline=ctx.L,
                       title=f"{m} after patching native-script states into romanized text", xlabel="layer patched")


# ---------------------------------------------------------------- E33
E33 = Experiment("E33", "Distributed alignment search on parallel passages: the smallest subspace that carries the verbalizer's language behaviour", after=["S00"])
DAS_K = [4, 16, 64]
N_FORCED = 24


def _pairs(res, n, rng):
    """Pairs of tokens from the same (parallel) passage in two different languages: content matched, language differs."""
    by_p = {p: g for p, g in res.reset_index(drop=True).groupby("passage_id")}
    pids = [p for p, g in by_p.items() if g.variant.nunique() >= 2]
    out = []
    while len(out) < n:
        g = by_p[pids[rng.integers(len(pids))]]
        a, b = rng.choice(g.index.values, 2, replace=False)
        if g.variant[a] != g.variant[b]:
            out.append((a, b))
    return out


def _kl_batch(av, xb, xs, raws, W=None):
    raws = [r for r in raws]
    with torch.no_grad():
        f = av.forced(xs, raws, max_targets=N_FORCED)
        last = av.run(f)["last"]
    K = min(N_FORCED, min(len(c) for c in f["content"]))
    pos = torch.tensor([c[:K] for c in f["content"]], device=DEVICE)
    ar = torch.arange(len(raws), device=DEVICE)[:, None]
    with torch.no_grad():
        ps = av.logits_from_resid(last[ar, pos]).log_softmax(-1)
    x = xb if W is None else xb + (xs - xb) @ W @ W.T
    f2 = av.forced(None, raws, slot_embeds=av.inject(x), max_targets=N_FORCED)
    last2 = av.run(f2, detach=False)["last"]
    pp = av.logits_from_resid(last2[ar, pos]).log_softmax(-1)
    return (ps.exp() * (ps - pp)).sum(-1).mean()


@E33.step("av")
def das(ctx, av):
    from .shared import lda_basis
    from ..linalg import random_basis
    rng = np.random.default_rng(C.SEED)
    res = baseline(ctx)
    grows, G = gen_sample(ctx)
    tr_idx = np.flatnonzero(res.passage_id.values < 10)
    te_idx = np.flatnonzero(res.passage_id.values >= 10)
    tr = [(tr_idx[a], tr_idx[b]) for a, b in _pairs(res.iloc[tr_idx], 768, rng)]
    te = [(te_idx[a], te_idx[b]) for a, b in _pairs(res.iloc[te_idx], 256, rng)]
    bs = max(2, av.gbs * 2)
    out, bases = [], {}
    raws = res.raw.tolist()

    def evaluate(W):
        tot = 0.0
        for b in chunks(te, bs):
            ib, isr = [x for x, _ in b], [y for _, y in b]
            with torch.no_grad():
                tot += float(_kl_batch(av, G[ib].to(DEVICE), G[isr].to(DEVICE), [raws[i] for i in isr], W)) * len(b)
        return tot / len(te)
    kl0 = evaluate(None)
    for k in DAS_K:
        lin = torch.nn.utils.parametrizations.orthogonal(torch.nn.Linear(k, ctx.d, bias=False).to(DEVICE).float())
        opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
        n_steps = 300
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + np.cos(np.pi * s / n_steps)))
        for step in range(n_steps):
            b = [tr[i] for i in rng.choice(len(tr), bs, replace=False)]
            ib, isr = [x for x, _ in b], [y for _, y in b]
            with torch.enable_grad():
                loss = _kl_batch(av, G[ib].to(DEVICE), G[isr].to(DEVICE), [raws[i] for i in isr], lin.weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        W = lin.weight.detach()
        bases[k] = W.cpu()
        cands = [("DAS", W), ("random", random_basis(ctx.d, k, seed=k).to(DEVICE))]
        if k <= len(C.VARIANTS) - 1:
            cands.append(("LDA", lda_basis(ctx, k).to(DEVICE)))
        for name, B in cands:
            kl = evaluate(B)
            out.append({"method": name, "k": k, "kl": kl, "kl_unpatched": kl0, "reduction": 1 - kl / kl0})
    ctx.save("das", pd.DataFrame(out))
    ctx.save("bases", bases)
    k = 16
    ib, isr = [x for x, _ in te], [y for _, y in te]
    rows = grows.iloc[ib].reset_index(drop=True).assign(src_variant=res.variant.values[isr], src_passage=res.passage_id.values[isr])
    for name, B in (("DAS", bases[k].to(DEVICE)), ("LDA", lda_basis(ctx, k).to(DEVICE)), ("random", random_basis(ctx.d, k, seed=k).to(DEVICE))):
        xb, xs = G[ib].to(DEVICE), G[isr].to(DEVICE)
        ctx.add_job(f"{name}_k{k}", rows.assign(method=name), (xb + (xs - xb) @ B @ B.T).cpu())
    ctx.add_job("source_full", rows.assign(method="full swap"), G[isr])


@E33.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    d = ctx.table(ctx.load("das"), "kl_reduction")
    ctx.plots.line(d, "k", "reduction", ctx.fig("kl_reduction"), hue="method", logx=True,
                   title="Share of the source explanation's behaviour moved by swapping a k-dim subspace", xlabel="subspace size k", ylabel="KL reduction")
    res = ctx.results()
    res["names_source"] = res.language_named == res.src_variant.map(lambda v: C.VARIANTS[v][0])
    res["names_base"] = res.language_named == res.variant.map(lambda v: C.VARIANTS[v][0])
    t = ci_table(res, "method", ["names_source", "names_base", "identify_top1"])
    ctx.table(t, "language_switch")
    long = t.melt(id_vars="method", value_vars=["names_source", "names_base"], var_name="names", value_name="share")
    ctx.plots.grouped_bar(long, "method", "names", "share", ctx.fig("language_switch"), title="After swapping a 16-dim subspace: which language is named",
                          ylabel="share")


# ---------------------------------------------------------------- E34
E34 = Experiment("E34", "Attribution graphs on parallel passages (circuit-tracer, Gemma Scope 2 transcoders) and SAE features of the injected vector behind language naming",
                 after=["S00"], models=["gemma12b"])
TRACE_VARIANTS = ["eng_Latn", "hin_Deva", "hin_Latn", "ben_Beng", "rus_Cyrl", "arb_Arab", "zho_Hans"]


@E34.step("av")
def feature_attr(ctx, av):
    from ..sae import load_sae
    from .language import language_tokens
    sae = load_sae(ctx.spec, ctx.L)
    if sae is None:
        ctx.save("attr", pd.DataFrame())
        return
    res = baseline(ctx)
    grows, G = gen_sample(ctx)
    rows = res[res.names_language.astype(bool) & (res.variant != "eng_Latn")].groupby("variant").head(10)
    rec = []
    for r in rows.itertuples():
        _, off = av.encode_targets([r.raw])
        idx = language_tokens(r.raw, r.language_named, off[0])
        if not idx:
            continue
        x = G[r.Index].to(DEVICE).float().requires_grad_(True)
        with torch.enable_grad():
            f = av.forced(None, [r.raw], slot_embeds=av.inject(x[None]))
            last = av.run(f, detach=False)["last"]
            pos = torch.tensor([f["content"][0][j] for j in idx], device=DEVICE)
            tg = torch.tensor([f["targets"][0][j] for j in idx], device=DEVICE)
            av.logits_from_resid(last[0, pos]).log_softmax(-1).gather(-1, tg[:, None]).sum().backward()
        with torch.no_grad():
            a = sae.encode(x[None])[0]
            attr = a * (sae.W_dec @ x.grad.float())
        top = attr.abs().topk(20).indices
        rec += [{"variant": r.variant, "passage_id": r.passage_id, "token_index": r.token_index, "position": r.position, "feature": int(i),
                 "attr": float(attr[i]), "act": float(a[i]), "named": r.language_named} for i in top]
    ctx.save("attr", pd.DataFrame(rec))


@E34.step("cpu")
def analyze_features(ctx, _):
    attr = ctx.load("attr")
    if not len(attr):
        return
    top = attr.groupby(["variant", "feature"]).attr.mean().reset_index()
    top = top.sort_values("attr", ascending=False).groupby("variant").head(5)
    ctx.table(top, "top_features_by_language")
    top["label"] = top.variant + " f" + top.feature.astype(str)
    ctx.plots.bar(top.head(40), "label", "attr", ctx.fig("top_features"), sort=False, color_by_variant=False,
                  title=f"Layer-{ctx.L} SAE features of the injected vector that most support naming the language", ylabel="mean attribution")


def _prompt(corpus, v, p):
    s = corpus.sentences(v)
    text = s[(s.passage_id == p) & (s.sentence_index == 0)].text.iloc[0]
    if v.startswith(("zho", "jpn")):
        return text[:max(4, int(len(text) * 0.7))]
    w = text.split()
    return " ".join(w[:max(4, int(len(w) * 0.7))])


GEMMA_IT_PREFIX = [2, 105, 2364, 107]


def _chat_ids(model, text):
    """<bos><start_of_turn>user\n + text: circuit-tracer requires these exact four ids for Gemma-3-IT and leaves them out of the graph."""
    return torch.tensor(GEMMA_IT_PREFIX + model.tokenizer(text, add_special_tokens=False).input_ids)


@E34.step("tracer")
def graphs(ctx, model):
    from circuit_tracer import attribute
    from circuit_tracer.graph import compute_graph_scores, compute_node_influence, find_threshold
    nl = ctx.load("info.json", exp="S00")["n_layers"]
    feats, layers, scores = [], [], []
    gdir = ctx.path("data/graphs")
    gdir.mkdir(parents=True, exist_ok=True)
    for p in range(C.TRACER_PASSAGES):
        for v in TRACE_VARIANTS:
            prompt = _prompt(ctx.corpus, v, p)
            g = attribute(_chat_ids(model, prompt), model, max_n_logits=10, desired_logit_prob=0.95, batch_size=C.TRACER_BATCH, max_feature_nodes=C.TRACER_NODES, offload="cpu")
            A = g.adjacency_matrix.float().to(DEVICE)
            n_f, n_t, n_l = len(g.selected_features), len(g.input_tokens), len(g.logit_targets)
            w = torch.zeros(A.shape[0], device=DEVICE)
            w[-n_l:] = g.logit_probabilities.float().to(DEVICE)
            infl = compute_node_influence(A, w)
            keep = infl[:n_f] >= find_threshold(infl[:n_f], 0.8)
            af = g.active_features[g.selected_features].cpu()
            for i in range(n_f):
                feats.append({"variant": v, "passage_id": p, "layer": int(af[i, 0]), "pos": int(af[i, 1]), "feature": int(af[i, 2]),
                              "influence": float(infl[i]), "kept": bool(keep[i]), "activation": float(g.activation_values[i])})
            err = infl[n_f:n_f + nl * n_t].view(nl, n_t).sum(1).cpu()
            fl = torch.zeros(nl)
            fl.index_add_(0, af[:, 0].long(), infl[:n_f].cpu())
            tok_inf = float(infl[n_f + nl * n_t:n_f + nl * n_t + n_t].sum())
            for l in range(nl):
                layers.append({"variant": v, "passage_id": p, "layer": l, "feature_influence": float(fl[l]), "error_influence": float(err[l])})
            rep, comp = compute_graph_scores(g)
            scores.append({"variant": v, "passage_id": p, "prompt": prompt, "n_tokens": n_t, "replacement_score": float(rep), "completeness_score": float(comp),
                           "token_influence": tok_inf, "top_logit_prob": float(g.logit_probabilities.max())})
            if p < 2:
                g.to_pt(str(gdir / f"{v}_p{p}.pt"))
            del g, A, infl
            from ..models import free
            free()
    ctx.save("graph_features", pd.DataFrame(feats))
    ctx.save("graph_layers", pd.DataFrame(layers))
    ctx.save("graph_scores", pd.DataFrame(scores))


@E34.step("cpu")
def analyze_graphs(ctx, _):
    f, lay, sc = ctx.load("graph_features"), ctx.load("graph_layers"), ctx.load("graph_scores")
    ctx.table(sc, "graph_scores")
    t = sc.groupby("variant")[["replacement_score", "completeness_score"]].mean().reset_index()
    long = t.melt(id_vars="variant", var_name="score", value_name="value")
    ctx.plots.grouped_bar(long, "variant", "score", "value", ctx.fig("graph_scores"), order=TRACE_VARIANTS,
                          title="How much of each language's computation the transcoder graph explains", ylabel="score")
    lay["error_share"] = lay.error_influence / (lay.error_influence + lay.feature_influence).clip(lower=1e-12)
    e = lay.groupby(["variant", "layer"]).error_share.mean().reset_index()
    ctx.plots.line(e, "layer", "error_share", ctx.fig("error_share_by_layer"), hue="variant", vline=ctx.L,
                   title="Share of influence through transcoder error nodes, by layer", ylabel="error share")
    dist = lay.groupby(["variant", "layer"]).feature_influence.sum().reset_index()
    dist["share"] = dist.feature_influence / dist.groupby("variant").feature_influence.transform("sum")
    ctx.plots.line(dist, "layer", "share", ctx.fig("influence_by_layer"), hue="variant", vline=ctx.L,
                   title="Where feature influence on the next token sits, by layer", ylabel="share of feature influence")
    k = f[f.kept]
    present = k.groupby(["passage_id", "layer", "feature"]).variant.nunique().rename("n_languages").reset_index()
    k = k.merge(present, on=["passage_id", "layer", "feature"])
    k["shared"] = k.n_languages >= 2
    sh = k.groupby(["variant", "layer"]).apply(lambda g: g.influence[g.shared].sum() / max(g.influence.sum(), 1e-12), include_groups=False)
    sh = sh.reset_index(name="shared_share")
    ctx.table(sh, "shared_influence_by_layer")
    ctx.plots.line(sh, "layer", "shared_share", ctx.fig("shared_influence_by_layer"), hue="variant", vline=ctx.L,
                   title="Influence through features also used by another language for the same passage", ylabel="share of influence")
    W = k.groupby(["variant", "passage_id", "layer", "feature"]).influence.sum()
    rows = []
    for (p, l), g in W.groupby(level=["passage_id", "layer"]):
        g = g.droplevel([1, 2])
        piv = g.unstack("variant") if "variant" in g.index.names else None
        if piv is None:
            continue
        piv = piv.fillna(0)
        for a in piv.columns:
            for b in piv.columns:
                if a < b:
                    rows.append({"passage_id": p, "layer": l, "a": a, "b": b,
                                 "weighted_jaccard": float(np.minimum(piv[a], piv[b]).sum() / max(np.maximum(piv[a], piv[b]).sum(), 1e-12))})
    if rows:
        j = ctx.table(pd.DataFrame(rows), "pairwise_overlap")
        for part, m in (("up to NLA layer", j.layer <= ctx.L), ("after NLA layer", j.layer > ctx.L)):
            mm = j[m].groupby(["a", "b"]).weighted_jaccard.mean()
            mat = np.full((len(TRACE_VARIANTS), len(TRACE_VARIANTS)), np.nan)
            for (a, b), val in mm.items():
                i, k2 = TRACE_VARIANTS.index(a), TRACE_VARIANTS.index(b)
                mat[i, k2] = mat[k2, i] = val
            ctx.plots.heatmap(mat, TRACE_VARIANTS, TRACE_VARIANTS, ctx.fig(f"pairwise_overlap_{'early' if 'up' in part else 'late'}"), fmt=".2f",
                              title=f"Weighted overlap of influential features between languages ({part})")


# ---------------------------------------------------------------- E35
E35 = Experiment("E35", "Shared byte pieces across scripts and script confusions", after=["S00"])


@E35.step("cpu")
def analyze(ctx, _):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ctx.spec["base"])
    freq, partial = {}, []
    for v in VARIANTS:
        c = Counter(int(t) for ids in ctx.corpus.passage_ids(v).values() for t in ids)
        freq[v] = c
        bad = sum(n for t, n in c.items() if "�" in tok.decode([t]) or tok.convert_ids_to_tokens(t).startswith("<0x"))
        partial.append({"variant": v, "byte_piece_share": bad / sum(c.values())})
    partial = pd.DataFrame(partial)
    ov = np.zeros((len(VARIANTS), len(VARIANTS)))
    for i, a in enumerate(VARIANTS):
        ta = sum(freq[a].values())
        for j, b in enumerate(VARIANTS):
            tb = sum(freq[b].values())
            keys = set(freq[a]) | set(freq[b])
            mn = sum(min(freq[a].get(k, 0) / ta, freq[b].get(k, 0) / tb) for k in keys)
            ov[i, j] = mn
    ctx.plots.heatmap(ov, VARIANTS, VARIANTS, ctx.fig("token_overlap"), cmap="viridis", title="Token-frequency overlap between languages")
    res = baseline(ctx)
    mu = means(ctx)
    g = mu["_global"]
    rows = []
    for v in VARIANTS:
        if C.VARIANTS[v][1] == "Latin":
            continue
        q = res[(res.variant == v) & res.quote_script.notna()]
        for s in sorted(set(C.VARIANTS[w][1] for w in VARIANTS) - T.own_scripts(v) - {"Latin"}):
            ws = [w for w in VARIANTS if C.VARIANTS[w][1] == s]
            rows.append({"variant": v, "script": s, "swap_rate": float((q.quote_script == s).mean()) if len(q) else np.nan,
                         "token_overlap": max(ov[VARIANTS.index(v), VARIANTS.index(w)] for w in ws),
                         "activation_cos": max(float(torch.nn.functional.cosine_similarity(mu[v] - g, mu[w] - g, dim=0)) for w in ws)})
    rows = ctx.table(pd.DataFrame(rows), "swap_vs_similarity")
    rows["label"] = rows.variant + "→" + rows.script
    ctx.plots.scatter(rows.assign(variant=rows.label), "token_overlap", "swap_rate", ctx.fig("swap_vs_token_overlap"), fit=True,
                      title="Quotes in another script vs shared tokens", xlabel="token overlap with that script's languages", ylabel="share of quotes in that script")
    ctx.plots.scatter(rows.assign(variant=rows.label), "activation_cos", "swap_rate", ctx.fig("swap_vs_activation_similarity"), fit=True,
                      title="Quotes in another script vs similar average activations", xlabel="cosine of centred language means", ylabel="share of quotes in that script")
    b = ci_table(res, "variant", ["foreign_quote", "garbled"]).merge(partial, on="variant")
    ctx.table(b, "byte_pieces")
    ctx.plots.scatter(b, "byte_piece_share", "foreign_quote", ctx.fig("byte_pieces_vs_foreign_quotes"), fit=True,
                      title="Byte-level pieces vs wrong-script quotes", xlabel="share of tokens that are partial characters", ylabel="foreign-script quote rate")


# ---------------------------------------------------------------- E36
E36 = Experiment("E36", "Outlier dimensions: do a few huge coordinates carry language identity", after=["S00"])


@E36.step("cpu")
def jobs(ctx, _):
    rows, X = fit_sample(ctx)
    m = X.abs().mean(0)
    xc = X - X.mean(0)
    kurt = (xc ** 4).mean(0) / (xc ** 2).mean(0).clamp_min(1e-12) ** 2
    top = m.topk(10).indices
    rng = np.random.default_rng(C.SEED)
    rand = torch.tensor(rng.choice(np.setdiff1d(np.arange(ctx.d), top.numpy()), 10, replace=False))
    tr, te = (rows.passage_id < 60).values, (rows.passage_id >= 60).values
    y = labels(rows, "variant")
    acc = [{"dims": name, "accuracy": probe_tuned(X[tr][:, idx], y[tr], X[te][:, idx], y[te], rows.passage_id.values[tr])["acc"]} for name, idx in
           (("10 largest dimensions", top), ("10 random dimensions", rand), ("all", torch.arange(ctx.d)))]
    ctx.table(pd.DataFrame(acc), "probe_by_dims")
    ctx.save("dims", {"mean_abs": m, "kurtosis": kurt, "top": top, "random": rand})
    mu = means(ctx)["_global"]
    grows, G = gen_sample(ctx, C.FOCUS, C.FOCUS_N)
    for name, idx in (("outliers_to_mean", top), ("random_dims_to_mean", rand)):
        E = G.clone()
        E[:, idx] = mu[idx]
        ctx.add_job(name, grows.assign(edit=name), E, gold=G)


@E36.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    dims = ctx.load("dims")
    s = pd.DataFrame({"rank": np.arange(ctx.d), "mean_abs": np.sort(dims["mean_abs"].numpy())[::-1]})
    ctx.plots.line(s.head(200), "rank", "mean_abs", ctx.fig("dimension_magnitudes"), markers=False, title="Mean |activation| per dimension (largest 200)",
                   xlabel="dimension rank", ylabel="mean |value|")
    acc = pd.read_csv(ctx.dir / "tables" / "probe_by_dims.csv")
    ctx.plots.bar(acc.rename(columns={"dims": "variant"}), "variant", "accuracy", ctx.fig("probe_by_dims"), sort=False, color_by_variant=False,
                  title="Language-ID probe using only some dimensions", ylabel="accuracy")
    res = ctx.results()
    base = baseline(ctx, C.FOCUS, C.FOCUS_N)
    d = []
    for e, g in res.groupby("edit"):
        for m, _ in OUTCOMES:
            mean, lo, hi = paired_delta(base, g, ["variant", "passage_id", "token_index"], m)
            d.append({"edit": e, "metric": m, "delta": mean, "lo": lo, "hi": hi})
    d = ctx.table(pd.DataFrame(d), "deltas")
    ctx.plots.grouped_bar(d, "metric", "edit", "delta", ctx.fig("edit_deltas"), lo="lo", hi="hi", title="Setting dimensions to their average: change vs original",
                          ylabel="change")
