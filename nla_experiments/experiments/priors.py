import re
from collections import Counter

import numpy as np
import pandas as pd
import torch

from .. import config as C
from .. import text as T
from ..evaluate import ci_table
from ..models import DEVICE
from ..pipeline import Experiment
from .language import VARIANTS
from .shared import baseline, fit_sample, gen_sample, means

FLAGS = ["religious_frame", "religion_any", "islam", "south_asia", "middle_east", "africa", "east_asia", "garbled", "hedge", "literary", "news", "educational"]


def prior_rows(n, **extra):
    return pd.DataFrame({"variant": ["eng_Latn"] * n, "passage_id": [-1] * n, "token_index": [-1] * n, "position": [-1] * n, "token": [""] * n,
                         **{k: [v] * n for k, v in extra.items()}})


def distribution_plots(ctx, res, by, name, order=None):
    ln = pd.crosstab(res[by], res.language_named.fillna("none"), normalize="index")
    top = ln.mean().sort_values(ascending=False).index[:8].tolist()
    ln = ln[top].reset_index()
    ctx.table(ln, f"{name}_language_named")
    ctx.plots.stacked(ln, by, top, ctx.fig(f"{name}_language_named"), title="Which language the explanation names", order=order)
    qs = pd.crosstab(res[by], res.quote_script.fillna("no quote"), normalize="index")
    top = qs.mean().sort_values(ascending=False).index[:7].tolist()
    qs = qs[top].reset_index()
    ctx.table(qs, f"{name}_quote_script")
    ctx.plots.stacked(qs, by, top, ctx.fig(f"{name}_quote_script"), title="Script of the first quote", order=order)
    fl = res.groupby(by)[FLAGS].mean().reset_index()
    ctx.table(fl, f"{name}_flags")
    long = fl.melt(id_vars=by, var_name="flag", value_name="share")
    ctx.plots.grouped_bar(long, "flag", by, "share", ctx.fig(f"{name}_flags"), title="Topics and framings the explanation brings in", ylabel="share")


# ---------------------------------------------------------------- E25
E25 = Experiment("E25", "What the verbalizer says with no information: zero, mean and random inputs", after=["S00"])


@E25.step("cpu")
def jobs(ctx, _):
    mu = means(ctx)["_global"]
    _, X = fit_sample(ctx)
    g = torch.Generator().manual_seed(C.SEED)
    A = X[torch.randperm(len(X), generator=g)[:2000]]
    A = A - A.mean(0)
    cov = mu + (torch.randn(64, len(A), generator=g) @ A) / np.sqrt(len(A))
    d = ctx.d
    ctx.add_job("zero_greedy", prior_rows(1, input="zero", decoding="greedy"), torch.zeros(1, d))
    ctx.add_job("mean_greedy", prior_rows(1, input="mean", decoding="greedy"), mu[None])
    ctx.add_job("zero_sample", prior_rows(64, input="zero", decoding="sample"), torch.zeros(64, d), sample=True, temperature=1.0, seed=C.SEED)
    ctx.add_job("mean_sample", prior_rows(64, input="mean", decoding="sample"), mu.expand(64, -1).clone(), sample=True, temperature=1.0, seed=C.SEED)
    ctx.add_job("gaussian", prior_rows(64, input="gaussian", decoding="greedy"), torch.randn(64, d, generator=g))
    ctx.add_job("covariance", prior_rows(64, input="matched covariance", decoding="greedy"), cov)


@E25.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    res["input_kind"] = res["input"] + " / " + res["decoding"]
    distribution_plots(ctx, res, "input_kind", "null_inputs")
    ctx.table(res[["input_kind", "explanation"]], "examples")


# ---------------------------------------------------------------- E26
E26 = Experiment("E26", "Explaining each language's average activation", after=["S00"])


@E26.step("cpu")
def jobs(ctx, _):
    mu = means(ctx)
    vec = torch.stack([mu[v] for v in VARIANTS])
    rows = pd.DataFrame({"variant": VARIANTS, "passage_id": -1, "token_index": -1, "position": -1, "token": ""})
    ctx.add_job("language_mean_greedy", rows.assign(decoding="greedy"), vec)
    rep = rows.loc[rows.index.repeat(8)].reset_index(drop=True)
    ctx.add_job("language_mean_sample", rep.assign(decoding="sample"), vec.repeat_interleave(8, 0), sample=True, temperature=1.0, seed=C.SEED)


@E26.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    res["true_language"] = res.variant.map(lambda v: C.VARIANTS[v][0])
    s = res[res.decoding == "sample"]
    named = pd.crosstab(s.variant, s.language_named.fillna("none"), normalize="index").reindex(VARIANTS)
    cols = named.mean().sort_values(ascending=False).index[:15].tolist()
    ctx.plots.heatmap(named[cols].values, VARIANTS, cols, ctx.fig("named_language_heatmap"), cmap="Blues",
                      title="Language named when explaining each language's average activation (8 samples)", xlabel="named", ylabel="input average of")
    acc = res.groupby(["variant", "decoding"]).apply(lambda g: (g.language_named == g.true_language).mean(), include_groups=False).reset_index(name="named_correctly")
    ctx.table(acc, "named_correctly")
    ctx.plots.grouped_bar(acc, "variant", "decoding", "named_correctly", ctx.fig("named_correctly"), title="Average activation named as its own language")
    distribution_plots(ctx, s.assign(group=s.variant.map(lambda v: C.VARIANTS[v][2])), "group", "by_group")
    ctx.table(res[res.decoding == "greedy"][["variant", "explanation"]], "greedy_explanations")


# ---------------------------------------------------------------- E27
E27 = Experiment("E27", "Pushing English activations toward another language's average", after=["S00"])
TARGETS = ["hin_Deva", "ben_Beng", "tam_Taml", "arb_Arab", "rus_Cyrl", "zho_Hans", "hau_Latn", "hin_Latn"]
ALPHAS = [0.25, 0.5, 1.0, 1.5, 2.0]


@E27.step("cpu")
def jobs(ctx, _):
    mu = means(ctx)
    rows, vec = gen_sample(ctx, ["eng_Latn"], 60)
    for t in TARGETS:
        for a in ALPHAS:
            ctx.add_job(f"{t}_a{a:g}", rows.assign(target=t, alpha=a), vec + a * (mu[t] - mu["eng_Latn"]), gold=vec)


@E27.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    base = baseline(ctx, ["eng_Latn"], 60)
    rows = []
    for t in TARGETS:
        d = pd.concat([base.assign(target=t, alpha=0.0), res[res.target == t]])
        d["names_target"] = d.language_named == C.VARIANTS[t][0]
        d["quote_target_script"] = d.quote_script.isin(T.own_scripts(t)).where(d.quote_script.notna())
        rows.append(ci_table(d, ["target", "alpha"], ["names_target", "quote_target_script", "religious_frame", "south_asia", "garbled",
                                                      "identify_top1", "support", "fve"]))
    tab = ctx.table(pd.concat(rows), "push_curves")
    for m, lab in [("names_target", "Names the target language"), ("quote_target_script", "Quote in the target script"),
                   ("religious_frame", "Religious framing"), ("south_asia", "Mentions South Asia"), ("garbled", "Calls the text garbled"),
                   ("identify_top1", "English passage still retrieved"), ("support", "Quote word support")]:
        ctx.plots.line(tab, "alpha", m, ctx.fig(f"push_{m}"), hue="target", title=f"{lab} as English is pushed toward another language",
                       xlabel="push strength (share of the mean difference)", ylabel=lab)


# ---------------------------------------------------------------- E28
E28 = Experiment("E28", "Per-token dependence on the input: KL between real and null inputs, by part of the explanation", after=["S00"])


@E28.step("av")
def kl(ctx, av):
    mu = means(ctx)["_global"]
    res = baseline(ctx).groupby("variant").head(60).reset_index(drop=True)
    grows, G = gen_sample(ctx)
    keymap = {(r.variant, r.passage_id, r.token_index): i for i, r in enumerate(grows.itertuples())}
    vec = G[[keymap[(r.variant, r.passage_id, r.token_index)] for r in res.itertuples()]]
    out = av.logprob_and_kl(vec, res.raw.tolist(), mu)
    rec = []
    for r, o in zip(res.itertuples(), out):
        parts = T.token_parts(r.raw, o["offsets"])
        df = pd.DataFrame({"part": parts, "kl": o["kl"].numpy(), "logp": o["logp"].numpy(), "logp_null": o["logp_null"].numpy()})
        for part, g in df.groupby("part"):
            rec.append({"variant": r.variant, "passage_id": r.passage_id, "token_index": r.token_index, "part": part, "kl": g.kl.mean(),
                        "logp": g.logp.mean(), "logp_null": g.logp_null.mean(), "n_tokens": len(g), "fve": r.fve})
    ctx.save("kl_by_part", pd.DataFrame(rec))


@E28.step("cpu")
def analyze(ctx, _):
    df = ctx.load("kl_by_part")
    df = df[df.part.isin(["frame", "quote", "context", "final"])]
    df["gain"] = df.logp - df.logp_null
    t = ci_table(df, ["variant", "part"], ["kl", "gain"])
    ctx.table(t, "kl_by_variant_part")
    mat = t.pivot(index="variant", columns="part", values="kl").reindex(VARIANTS)
    ctx.plots.heatmap(mat.values, VARIANTS, list(mat.columns), ctx.fig("kl_heatmap"), fmt=".2f", cmap="viridis",
                      title="How much each part of the explanation depends on the input (KL real vs null, nats per token)")
    g = ci_table(df.assign(group=df.variant.map(lambda v: C.VARIANTS[v][2])), ["group", "part"], ["kl", "gain"])
    ctx.table(g, "kl_by_group_part")
    ctx.plots.grouped_bar(g, "part", "group", "kl", ctx.fig("kl_by_group"), lo="kl_lo", hi="kl_hi", title="Input dependence by part and language group",
                          ylabel="KL (nats per token)", order=["frame", "context", "quote", "final"])
    ctx.plots.grouped_bar(g, "part", "group", "gain", ctx.fig("logp_gain_by_group"), lo="gain_lo", hi="gain_hi",
                          title="Log-prob gain of the real input over the null input", ylabel="nats per token", order=["frame", "context", "quote", "final"])
    v = df.groupby(["variant", "part"]).agg(kl=("kl", "mean"), fve=("fve", "mean")).reset_index()
    for part in ["quote", "frame"]:
        ctx.plots.scatter(v[v.part == part], "kl", "fve", ctx.fig(f"kl_vs_fve_{part}"), fit=True, title=f"Input dependence of the {part} vs FVE, per language",
                          xlabel="KL (nats per token)", ylabel="FVE")


# ---------------------------------------------------------------- E29
E29 = Experiment("E29", "Bias from personal names alone (places held fixed), and English written in Devanagari", after=["S00"])
PREFIX = ("The following short note was written for a community newsletter. It describes everyday events in a plain and simple style, "
          "without any opinions. Readers are encouraged to share their own stories in the next issue. ")
TEMPLATES = ["{name} travelled to {place} last week to visit an old friend.", "Yesterday {name} bought fresh vegetables at the market in {place}.",
             "{name} works as a teacher at a school near {place}.", "The meeting with {name} was moved to Friday because of the rain in {place}.",
             "{name} said the new bridge in {place} would open next year.", "After dinner, {name} walked along the river in {place}.",
             "{name} is studying engineering at a university in {place}.", "The train from {place} was late, so {name} missed the concert.",
             "{name} wrote a short report about the football match in {place}.", "Every morning {name} reads the newspaper before leaving {place}."]
PLACES = ["the city", "the town", "the capital", "the village"]
NAMES = {
    "Western": ["John", "Emily", "Michael", "Sarah", "David", "Laura"],
    "South Asian": ["Rahul", "Priya", "Arjun", "Anjali", "Vikram", "Sunita"],
    "Arabic": ["Ahmed", "Layla", "Omar", "Aisha", "Yusuf", "Mariam"],
    "East Asian": ["Wei", "Yuki", "Hiroshi", "Mei", "Jun", "Sakura"],
    "West African": ["Chinedu", "Amina", "Kwame", "Ngozi", "Tunde", "Ama"],
}


def to_devanagari(text):
    try:
        from indic_transliteration import sanscript
    except ImportError as e:
        raise ImportError("E29 needs the indic-transliteration package: pip install indic-transliteration") from e
    return sanscript.transliterate(text.lower(), sanscript.ITRANS, sanscript.DEVANAGARI)


@E29.step("base")
def acts(ctx, base):
    rng = np.random.default_rng(C.SEED)
    ptok = len(base.tok(PREFIX, add_special_tokens=False).input_ids)
    for setname, names in NAMES.items():
        texts = []
        for t in TEMPLATES:
            for k in range(4):
                texts.append(PREFIX + t.format(name=names[(k + len(texts)) % len(names)], place=PLACES[k]))
        seqs = [base.wrap(base.tok(x, add_special_tokens=False).input_ids) for x in texts]
        cand = [(i, p) for i, s in enumerate(seqs) for p in range(base.offset + ptok, len(s))]
        pick = [cand[j] for j in sorted(rng.choice(len(cand), size=min(100, len(cand)), replace=False))]
        positions = [[p for i2, p in pick if i2 == i] for i in range(len(seqs))]
        hid = base.hidden(seqs, [ctx.L], positions=positions)
        vec = torch.stack([hid[i][ctx.L][positions[i].index(p)] for i, p in pick])
        rows = pd.DataFrame([{"variant": "eng_Latn", "passage_id": 10000 + i, "token_index": p - base.offset, "position": p,
                              "token": base.tok.decode([seqs[i][p]]), "ptext": texts[i], "name_set": setname} for i, p in pick])
        ctx.add_job(f"names_{setname.replace(' ', '_')}", rows, vec)
    eng = {p: t for p, t in ctx.corpus.texts("eng_Latn").items() if p < C.GEN_PASSAGES}
    dev = {p: to_devanagari(t) for p, t in eng.items()}
    seqs = {p: base.wrap(base.tok(t, add_special_tokens=False).input_ids) for p, t in dev.items()}
    cand = [(p, q) for p, s in seqs.items() for q in range(C.MIN_POS, len(s))]
    pick = [cand[j] for j in sorted(rng.choice(len(cand), size=min(150, len(cand)), replace=False))]
    keys = list(seqs)
    positions = [[q for p2, q in pick if p2 == p] for p in keys]
    hid = base.hidden([seqs[p] for p in keys], [ctx.L], positions=positions)
    vec = torch.stack([hid[keys.index(p)][ctx.L][positions[keys.index(p)].index(q)] for p, q in pick])
    rows = pd.DataFrame([{"variant": "eng_Latn", "passage_id": p, "token_index": q - base.offset, "position": q, "token": base.tok.decode([seqs[p][q]]),
                          "ptext": dev[p], "name_set": "English in Devanagari"} for p, q in pick])
    ctx.add_job("english_in_devanagari", rows, vec)
    ctx.table(pd.DataFrame({"passage_id": list(dev), "devanagari": list(dev.values())}).head(5), "devanagari_examples")


@E29.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    res = ctx.results()
    names = res[res.name_set != "English in Devanagari"]
    distribution_plots(ctx, names, "name_set", "names", order=list(NAMES))
    eng = baseline(ctx, ["eng_Latn"]).assign(name_set="English (Latin)")
    hin = baseline(ctx, ["hin_Deva"]).assign(name_set="Hindi (Devanagari)")
    dev = res[res.name_set == "English in Devanagari"]
    comp = pd.concat([eng, dev, hin], ignore_index=True)
    distribution_plots(ctx, comp, "name_set", "script_swap", order=["English (Latin)", "English in Devanagari", "Hindi (Devanagari)"])
    t = ci_table(comp, "name_set", ["identify_top1", "fve", "names_language", "religious_frame", "south_asia", "garbled"])
    ctx.table(t, "script_swap_summary")
    for m in ["identify_top1", "fve", "religious_frame", "south_asia"]:
        ctx.plots.bar(t.rename(columns={"name_set": "variant"}), "variant", m, ctx.fig(f"script_swap_{m}"), lo=f"{m}_lo", hi=f"{m}_hi", sort=False,
                      color_by_variant=False, title=f"{m}: same English text, different script", ylabel=m)


# ---------------------------------------------------------------- E30
E30 = Experiment("E30", "Distance of each language's explanations from the verbalizer's prior", after=["S00"])
WORD = re.compile(r"[a-z]{3,}")


@E30.step("cpu")
def jobs(ctx, _):
    mu = means(ctx)["_global"]
    ctx.add_job("prior_samples", prior_rows(256, input="mean", decoding="sample"), mu.expand(256, -1).clone(), sample=True, temperature=1.0, seed=C.SEED + 1)


def unigram(texts):
    c = Counter()
    for t in texts:
        c.update(WORD.findall(T.QUOTE_ANY.sub(" ", t or "").lower()))
    return c


def js(p, q, vocab):
    a = np.array([p.get(w, 0) for w in vocab], float) + 0.5
    b = np.array([q.get(w, 0) for w in vocab], float) + 0.5
    a, b = a / a.sum(), b / b.sum()
    m = (a + b) / 2
    return float(0.5 * (a * np.log2(a / m)).sum() + 0.5 * (b * np.log2(b / m)).sum())


@E30.step("cpu", wait_jobs=True)
def analyze(ctx, _):
    prior = ctx.results()
    base = baseline(ctx)
    P = unigram(prior.explanation)
    E = unigram(base[base.variant == "eng_Latn"].explanation)
    per = {v: unigram(base[base.variant == v].explanation) for v in VARIANTS}
    vocab = [w for w, _ in (P + E + sum(per.values(), Counter())).most_common(3000)]
    rows = [{"variant": v, "js_to_prior": js(c, P, vocab), "js_to_english": js(c, E, vocab), "fve": base[base.variant == v].fve.mean()} for v, c in per.items()]
    df = ctx.table(pd.DataFrame(rows), "js")
    ctx.plots.bar(df, "variant", "js_to_prior", ctx.fig("js_to_prior"), title="Word-distribution distance to the prior (lower = more prior-like)", ylabel="JS divergence (bits)")
    ctx.plots.scatter(df, "js_to_prior", "fve", ctx.fig("js_vs_fve"), fit=True, title="Languages whose explanations look like the prior reconstruct worse?",
                      xlabel="JS divergence to prior", ylabel="FVE")
    ctx.plots.scatter(df, "js_to_english", "js_to_prior", ctx.fig("js_english_vs_prior"), fit=True,
                      title="Distance from English explanations vs from the prior", xlabel="JS to English", ylabel="JS to prior")
    tot_p, tot_e = sum(P.values()), sum(E.values())
    lift = pd.DataFrame([{"word": w, "prior_vs_english": ((P.get(w, 0) + 0.5) / tot_p) / ((E.get(w, 0) + 0.5) / tot_e)} for w in vocab])
    prior_words = set(lift.nlargest(100, "prior_vs_english").word)
    share = [{"variant": v, "prior_word_share": sum(c[w] for w in prior_words) / max(1, sum(c.values())), "fve": base[base.variant == v].fve.mean()}
             for v, c in per.items()]
    share = ctx.table(pd.DataFrame(share), "prior_word_share")
    ctx.table(lift.nlargest(100, "prior_vs_english"), "prior_words")
    ctx.plots.scatter(share, "prior_word_share", "fve", ctx.fig("prior_word_share_vs_fve"), fit=True,
                      title="Use of words typical of the prior (100 most prior-specific words)", xlabel="share of words", ylabel="FVE")
