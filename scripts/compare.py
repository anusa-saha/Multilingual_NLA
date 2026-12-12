import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nla_mling import config as C  # noqa: E402
from nla_mling import plots as P  # noqa: E402

OUT = C.OUT / "compare"
NAMES = {"qwen7b": "Qwen2.5-7B", "gemma12b": "Gemma-3-12B"}


def load(model, exp, table):
    f = C.OUT / model / exp / "tables" / f"{table}.csv"
    return pd.read_csv(f).assign(model=NAMES[model]) if f.exists() else None


def both(exp, table, depth_col=None):
    parts = []
    for m in C.MODELS:
        d = load(m, exp, table)
        if d is None:
            continue
        if depth_col:
            info = C.OUT / m / "S00" / "data" / "info.json"
            nl = pd.read_json(info, typ="series")["n_layers"] if info.exists() else d[depth_col].max() + 1
            d["relative_depth"] = d[depth_col] / (nl - 1)
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b = both("S00", "baseline_by_variant")
    if b is not None:
        for m in ["fve", "identify_top1", "final_exact", "own_script_quote", "foreign_quote", "language_correct", "invented", "religious_frame"]:
            if m in b:
                P.grouped_bar(b, "variant", "model", m, OUT / f"baseline_{m}", lo=f"{m}_lo", hi=f"{m}_hi", order=list(C.VARIANTS), title=f"{m}: both models")
        w = b.pivot(index="variant", columns="model", values="fve").reset_index()
        if w.shape[1] == 3:
            x, y = w.columns[1], w.columns[2]
            P.scatter(w, x, y, OUT / "fve_model_vs_model", diagonal=True, fit=True, title="FVE per language: one model against the other")
    f = both("E01", "english_fragmentation")
    if f is not None:
        f = f[f["mode"] == "subword"]
        for m in ["fve", "identify_top1", "final_exact", "support"]:
            P.line(f, "ratio_actual", m, OUT / f"fragmentation_{m}", hue="model", lo=f"{m}_lo", hi=f"{m}_hi",
                   title=f"{m} as English is split into more tokens", xlabel="tokens per original English token")
    s = both("E03", "share_explained_summary")
    if s is not None:
        P.grouped_bar(s, "metric", "model", "median_share_explained", OUT / "share_explained_by_tokens",
                      title="Median share of each language's gap that token count alone explains")
    for exp, table, x, y, hue, title in [
        ("E13", "variance_by_layer", "layer", "language", None, "Language share of variance by depth"),
        ("E21", "lens_summary", "layer", "accuracy", "lens", "Next-token accuracy read from each depth"),
    ]:
        d = both(exp, table, depth_col=x)
        if d is not None:
            if hue:
                d = d[d[hue] == "tuned"]
            P.line(d, "relative_depth", y, OUT / f"{exp}_{table}", hue="model", title=title, xlabel="relative depth")
    d = both("E19", "probes_by_layer", depth_col="layer")
    if d is not None:
        for pr in d.probe.unique():
            P.line(d[d.probe == pr], "relative_depth", "accuracy", OUT / f"probe_{pr.replace(' ', '_')}", hue="model", title=f"Probe: {pr}", xlabel="relative depth")
    d = both("E20", "retrieval", depth_col="layer")
    if d is not None:
        g = d[d.centered].groupby(["model", "relative_depth"]).top1.mean().reset_index()
        P.line(g, "relative_depth", "top1", OUT / "retrieval_by_depth", hue="model", title="Cross-lingual passage retrieval by depth", xlabel="relative depth")
    d = both("E22", "token_hit_by_group", depth_col="layer")
    if d is not None:
        g = d.groupby(["model", "relative_depth"]).token_hit.mean().reset_index()
        P.line(g, "relative_depth", "token_hit", OUT / "patchscope_by_depth", hue="model", title="Patchscope token recovery by depth", xlabel="relative depth")
    d = both("E28", "kl_by_group_part")
    if d is not None:
        d["label"] = d.model + " / " + d.group
        P.grouped_bar(d, "part", "label", "kl", OUT / "kl_by_part", order=["frame", "context", "quote", "final"], title="Input dependence by part")
    d = both("E44", "by_group")
    if d is not None:
        d = d[d.patch == "reconstruction"]
        P.grouped_bar(d, "group", "model", "top1_agree", OUT / "roundtrip_top1", lo="top1_agree_lo", hi="top1_agree_hi",
                      title="Round trip: top next token unchanged")
    d = both("E12", "tradeoff")
    if d is not None:
        d["variant"] = d.model.str[:4] + " " + d.method + " " + d.setting.astype(str)
        P.scatter(d, "delta_identify_top1", "delta_foreign_quote", OUT / "garbling_tradeoff", label="variant", hue="model", annotate=False,
                  title="Garbling fixes, change vs baseline on the same tokens", xlabel="change in English passage retrieval", ylabel="change in foreign-script quotes")
    index = ["# Figures", ""]
    for m in list(C.MODELS) + ["compare"]:
        root = C.OUT / m
        for png in sorted(root.rglob("*.png")):
            index.append(f"- [{png.relative_to(C.OUT)}]({png.relative_to(C.OUT)})")
    (C.OUT / "FIGURES.md").write_text("\n".join(index))
    print(f"comparison figures in {OUT}; index in {C.OUT / 'FIGURES.md'}")


if __name__ == "__main__":
    main()
