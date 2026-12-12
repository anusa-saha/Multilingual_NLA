from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

GROUP_COLORS = {"English": "#000000", "Other": "#0072B2", "South Asian": "#D55E00", "Romanized": "#009E73"}
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
})


def _save(fig, path, data=None):
    path = Path(path)
    if path.suffix in (".png", ".csv"):
        path = path.with_suffix("")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_name(path.name + ".png"))
    plt.close(fig)
    if data is not None:
        data.to_csv(path.with_name(path.name + ".csv"), index=False)


def group_color(variant):
    return GROUP_COLORS.get(C.VARIANTS.get(variant, ("", "", "Other"))[2], "#777777")


def bar(df, x, y, path, lo=None, hi=None, title="", ylabel=None, color_by_variant=True, sort=True, ref=None, horizontal=None):
    d = df.sort_values(y, ascending=False) if sort else df
    horizontal = len(d) > 12 if horizontal is None else horizontal
    fig, ax = plt.subplots(figsize=(5.2, max(2.6, 0.18 * len(d) + 0.8)) if horizontal else (max(3.5, 0.35 * len(d) + 1), 3))
    cols = [group_color(v) for v in d[x]] if color_by_variant and x == "variant" else PALETTE[0]
    labels = [_label(v) for v in d[x]]
    err = None if lo is None else np.vstack([(d[y] - d[lo]).clip(lower=0), (d[hi] - d[y]).clip(lower=0)])
    if horizontal:
        ax.barh(range(len(d)), d[y], xerr=err, color=cols, error_kw={"lw": 0.7})
        ax.set_yticks(range(len(d)), labels)
        ax.invert_yaxis()
        ax.set_xlabel(ylabel or y)
        if ref is not None:
            ax.axvline(ref, color="#999999", lw=0.8, ls="--")
    else:
        ax.bar(range(len(d)), d[y], yerr=err, color=cols, error_kw={"lw": 0.7})
        ax.set_xticks(range(len(d)), labels, rotation=60, ha="right")
        ax.set_ylabel(ylabel or y)
        if ref is not None:
            ax.axhline(ref, color="#999999", lw=0.8, ls="--")
    ax.set_title(title)
    _save(fig, path, d)


def grouped_bar(df, x, hue, y, path, lo=None, hi=None, title="", ylabel=None, order=None, hue_order=None):
    order = order or list(dict.fromkeys(df[x]))
    hue_order = hue_order or list(dict.fromkeys(df[hue]))
    w = 0.8 / len(hue_order)
    fig, ax = plt.subplots(figsize=(max(4, 0.45 * len(order) * max(1, len(hue_order) / 2) + 1.5), 3.2))
    for k, h in enumerate(hue_order):
        s = df[df[hue] == h].set_index(x).reindex(order)
        err = None if lo is None else np.vstack([(s[y] - s[lo]).clip(lower=0), (s[hi] - s[y]).clip(lower=0)])
        ax.bar(np.arange(len(order)) + (k - (len(hue_order) - 1) / 2) * w, s[y], w, yerr=err, label=str(h),
               color=PALETTE[k % len(PALETTE)], error_kw={"lw": 0.6})
    ax.set_xticks(range(len(order)), [_label(o) for o in order], rotation=50 if len(order) > 5 else 0, ha="right" if len(order) > 5 else "center")
    ax.set_ylabel(ylabel or y)
    ax.set_title(title)
    ax.legend(ncol=min(4, len(hue_order)), loc="upper left", bbox_to_anchor=(0, -0.28 if len(order) > 5 else -0.12))
    _save(fig, path, df)


def line(df, x, y, path, hue=None, lo=None, hi=None, title="", xlabel=None, ylabel=None, vline=None, logx=False, markers=True):
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    groups = [(None, df)] if hue is None else list(df.groupby(hue, sort=False))
    for k, (h, g) in enumerate(groups):
        g = g.sort_values(x)
        c = group_color(h) if hue == "variant" and len(groups) > 8 else PALETTE[k % len(PALETTE)]
        ax.plot(g[x], g[y], marker="o" if markers else None, ms=3, lw=1.2, color=c, label=None if h is None else _label(h))
        if lo is not None:
            ax.fill_between(g[x], g[lo], g[hi], color=c, alpha=0.15, lw=0)
    if vline is not None:
        ax.axvline(vline, color="#999999", lw=0.8, ls="--")
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title)
    if hue is not None:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), ncol=1 if len(groups) <= 14 else 2)
    _save(fig, path, df)


def scatter(df, x, y, path, label="variant", title="", xlabel=None, ylabel=None, diagonal=False, fit=False, annotate=True, hue=None):
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    if hue is not None:
        for k, (h, g) in enumerate(df.groupby(hue, sort=False)):
            ax.scatter(g[x], g[y], s=16, color=PALETTE[k % len(PALETTE)], label=str(h))
        ax.legend(loc="best")
    else:
        cols = [group_color(v) for v in df[label]] if label in df and label == "variant" else PALETTE[0]
        ax.scatter(df[x], df[y], s=16, color=cols)
    if annotate and label in df:
        for _, r in df.iterrows():
            ax.annotate(_short(r[label]), (r[x], r[y]), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ok = df[[x, y]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if diagonal and len(ok):
        lims = [min(ok[x].min(), ok[y].min()), max(ok[x].max(), ok[y].max())]
        ax.plot(lims, lims, color="#999999", lw=0.8, ls="--")
    if fit and len(ok) > 2 and ok[x].std() > 0 and ok[y].std() > 0:
        b = np.polyfit(ok[x].astype(float), ok[y].astype(float), 1)
        xs = np.linspace(ok[x].min(), ok[x].max(), 50)
        ax.plot(xs, np.polyval(b, xs), color="#999999", lw=0.8)
        r = np.corrcoef(ok[x], ok[y])[0, 1]
        ax.text(0.02, 0.98, f"r = {r:.2f}, n = {len(ok)}", transform=ax.transAxes, va="top", fontsize=7)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title)
    _save(fig, path, df)


def heatmap(mat, rows, cols, path, title="", cmap="viridis", center=None, fmt=None, xlabel="", ylabel="", vmin=None, vmax=None):
    mat = np.asarray(mat, float)
    fig, ax = plt.subplots(figsize=(max(3.5, 0.28 * len(cols) + 1.6), max(2.5, 0.22 * len(rows) + 1)))
    if center is not None:
        m = np.nanmax(np.abs(mat - center)) if np.isfinite(mat).any() else 1
        vmin, vmax, cmap = center - m, center + m, "RdBu_r"
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks(range(len(cols)), [_short(c) for c in cols], rotation=90 if len(cols) > 6 else 0, fontsize=6 if len(cols) > 20 else 8)
    ax.set_yticks(range(len(rows)), [_short(r) for r in rows], fontsize=6 if len(rows) > 20 else 8)
    if fmt and mat.size <= 400:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=5)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines[:].set_visible(False)
    _save(fig, path, pd.DataFrame(mat, index=[str(r) for r in rows], columns=[str(c) for c in cols]).reset_index())


def stacked(df, x, cols, path, title="", ylabel="share", order=None):
    d = df.set_index(x).reindex(order) if order else df.set_index(x)
    fig, ax = plt.subplots(figsize=(max(4, 0.32 * len(d) + 1.5), 3.2))
    bottom = np.zeros(len(d))
    for k, c in enumerate(cols):
        ax.bar(range(len(d)), d[c].fillna(0), bottom=bottom, color=PALETTE[k % len(PALETTE)], label=c)
        bottom += d[c].fillna(0).values
    ax.set_xticks(range(len(d)), [_label(v) for v in d.index], rotation=60, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    _save(fig, path, d.reset_index())


def hist(values_by_label, path, title="", xlabel="", bins=40):
    fig, ax = plt.subplots(figsize=(4.4, 3))
    for k, (lab, v) in enumerate(values_by_label.items()):
        ax.hist(np.asarray(v, float)[np.isfinite(v)], bins=bins, alpha=0.5, color=PALETTE[k % len(PALETTE)], label=str(lab), density=True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    ax.set_title(title)
    ax.legend()
    _save(fig, path)


def _label(v):
    if v in C.VARIANTS:
        from .data import label
        return label(v)
    return str(v)


def _short(v):
    s = str(v)
    return s if len(s) <= 14 else s[:13] + "…"


def curve_points(curve, points, x, y, path, lo=None, hi=None, px=None, title="", xlabel=None, ylabel=None, curve_label="English, fragmented", hue=None):
    """A fitted curve (e.g. fragmented English) with natural languages as labelled points."""
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    groups = [(curve_label, curve)] if hue is None else list(curve.groupby(hue, sort=False))
    for k, (h, g) in enumerate(groups):
        g = g.sort_values(x)
        ax.plot(g[x], g[y], color=PALETTE[k % len(PALETTE)] if hue else "#000000", lw=1.4, marker="o", ms=3, label=str(h))
        if lo is not None:
            ax.fill_between(g[x], g[lo], g[hi], color=PALETTE[k % len(PALETTE)] if hue else "#000000", alpha=0.12, lw=0)
    if points is not None and len(points):
        px = px or x
        ax.scatter(points[px], points[y], s=14, color=[group_color(v) for v in points["variant"]], zorder=3)
        for _, r in points.iterrows():
            ax.annotate(_short(r["variant"]), (r[px], r[y]), fontsize=5.5, xytext=(2, 1), textcoords="offset points")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title)
    ax.legend(loc="best")
    data = pd.concat([curve.assign(series="curve"), points.assign(series="languages") if points is not None else None])
    _save(fig, path, data)
