"""Prepare survey data for behavioural infection simulations."""

import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats
from collections import Counter
from pathlib import Path

# Config
INPUT = Path("../experiment_data/empirical_data/DCMS.csv")
OUT_DIR = Path("output")
DATA_DIR = Path("../experiment_data/empirical_data")

RENAME = {
    "Q13_1": "communication_preevent",
    "Q13_3": "communication_steward",
    "Q13_4": "communication_announcements",
    "Q19_3": "others_adhere_mask",
    "Q19_2": "others_adhere_dist",
    "Q21_3": "adherence_mask",
    "Q21_2": "adherence_dist",
}
KEEP_AS_IS = [
    "distancing_clarity", "SSI_crowd", "SSI_management",
    "SSI_stewards", "comfort_proximity",
]
TARGETS = ["adherence_mask", "adherence_dist"]

# Paired rows for combined-influence plots: (var1, var2) shown for mask (left) and dist (right)
# For "others_adhere" the measure-specific variable is swapped automatically per target
COMBO_ROWS = [
    ("SSI_crowd", "others_adhere", True),
    ("SSI_stewards", "communication_steward", False),
    ("SSI_management", "communication_steward", False),
    ("SSI_management", "communication_announcements", False),
    ("SSI_management", "distancing_clarity", False),
    ("SSI_stewards", "distancing_clarity", False),
    ("comfort_proximity", "others_adhere", True),
    ("SSI_stewards", "communication_preevent", False),
    ("SSI_management", "communication_preevent", False),
    ("SSI_management", "communication", False),
]

LABELS = {
    "communication": "Communication effectiveness",
    "communication_preevent": "Pre-event communication",
    "communication_steward": "Communication by stewards",
    "communication_announcements": "Communication via announcements",
    "distancing_clarity": "Clarity of distancing information",
    "SSI_crowd": "SSI with the crowd",
    "SSI_management": "SSI with the management",
    "SSI_stewards": "SSI with stewards",
    "comfort_proximity": "Comfort with close proximity",
    "others_adhere_mask": "Perceived mask adherence of others",
    "others_adhere_dist": "Perceived distancing adherence of others",
    "others_adhere": "Perceived adherence of others",
    "adherence_mask": "Own adherence to mask wearing ",
    "adherence_dist": "Own adherence to  physical distancing",
}

LIKERT_LABELS = [
    "Strongly\ndisagree", "Somewhat\ndisagree", "Neither agree\nnor disagree",
    "Somewhat\nagree", "Strongly\nagree",
]
EFFECTIVENESS_LABELS = [
    "Very\nineffective", "Somewhat\nineffective", "Neither effective\nnor ineffective",
    "Somewhat\neffective", "Very\neffective",
]
SCALE_LABELS = {
    c: EFFECTIVENESS_LABELS for c in
    ("communication", "communication_preevent", "communication_steward",
     "communication_announcements")
}
LIKERT_BIN_EDGES = np.linspace(1, 5, 5 + 1)
N_BINS = len(LIKERT_BIN_EDGES) - 1

# Publication-figure settings (single column of a two-column layout)
MM = 1 / 25.4
PUB_FIG_SIZE = (88 * MM, 60 * MM)
PUB_RC = {
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "ps.fonttype": 42,
    "figure.dpi": 300,
}
EXTREME_LOW_MAX, EXTREME_HIGH_MIN = 1.5, 4.5
EXTREME_COMBOS = [
    ("SSI_crowd", "others_adhere", True, "extremes_SSIcrowd_othersadhere"),
    ("SSI_management", "communication_preevent", False, "extremes_SSImanagement_preevent"),
    ("SSI_stewards", "communication_steward", False, "extremes_SSIstewards_commsteward"),
]

plt.rcParams.update({"font.size": 12, "figure.dpi": 150})


def label(col):
    return LABELS.get(col, col)


def ticklabels(col):
    return SCALE_LABELS.get(col, LIKERT_LABELS)


def likert_axis(ax, col, axis="x", fontsize=7):
    if axis == "x":
        ax.set_xlim(0.7, 5.3)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(ticklabels(col), fontsize=fontsize)
    else:
        ax.set_ylim(0.7, 5.3)
        ax.set_yticks(range(1, 6))
        ax.set_yticklabels(ticklabels(col), fontsize=fontsize)


def minmax(s):
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else pd.Series(0.0, index=s.index)


# 1. Load & select
df = pd.read_csv(INPUT)
df["communication"] = df[[f"Q13_{i}" for i in range(1, 2)]].mean(axis=1)

cols = {**{v: v for v in KEEP_AS_IS}, **RENAME, "communication": "communication"}
df = df[list(cols.keys())].rename(columns=RENAME).dropna()

predictors = [c for c in df.columns if c not in TARGETS]

# 2. Normalise targets only; predictors stay on the 1–5 scale for plotting
for c in TARGETS:
    df[c] = minmax(df[c])

# 3. Distribution plots
all_vars = predictors + TARGETS
ncols, nrows = 4, -(-len(all_vars) // 4)  # ceil division
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.4 * nrows))
for i, col in enumerate(all_vars):
    ax = axes.flat[i]
    is_target = col in TARGETS
    bins = np.linspace(0, 1, 21) if is_target else np.linspace(1, 5, 17)
    color = "coral" if is_target else "steelblue"
    ax.hist(df[col], bins=bins, color=color, edgecolor="white", alpha=0.8)
    ax.set_title(label(col), fontsize=10)
    if is_target:
        ax.set(xlabel="Normalised adherence", xlim=(0, 1))
    else:
        ax.set_xlabel("Response")
        likert_axis(ax, col, "x", fontsize=6)
for j in range(len(all_vars), nrows * ncols):
    axes.flat[j].set_visible(False)
fig.tight_layout()
fig.savefig(OUT_DIR / "distributions.png")
plt.close(fig)
print("Saved distributions.png")


# 4. Scatter + regression
def weighted_scatter(ax, x, y, xcol, ycol):
    """Scatter with point size = count of identical (x,y) pairs."""
    combos = list(zip(np.round(x, 4), np.round(y, 4)))
    counts = Counter(combos)
    weights = [counts[(round(xi, 4), round(yi, 4))] for xi, yi in zip(x, y)]
    ax.scatter(x, y, s=[max(w * 3, 5) for w in weights], alpha=0.4)
    res = stats.linregress(x, y)
    xs = np.array([x.min(), x.max()])
    ax.plot(xs, res.slope * xs + res.intercept, "r-", lw=2)
    ax.set(xlabel=label(xcol), ylabel=label(ycol), ylim=(-0.05, 1.05))
    likert_axis(ax, xcol, "x", fontsize=7)
    ax.set_title(f"r^2={res.rvalue ** 2:.3f}", fontsize=10)


n_pred = len(predictors)
fig, axes = plt.subplots(n_pred, 2, figsize=(13, 3.4 * n_pred))
for i, pred in enumerate(predictors):
    for j, tgt in enumerate(TARGETS):
        x, y = df[pred].to_numpy(), df[tgt].to_numpy()
        weighted_scatter(axes[i, j], x, y, pred, tgt)
fig.tight_layout()
fig.savefig(OUT_DIR / "scatter_regressions.png")
plt.close(fig)
print("Saved scatter_regressions.png")


# 5. Combined influence: heatmap of mean target by two binned predictors
def combo_heatmap(ax, df, var1, var2, target):
    """Mean target in a var1 x var2 grid."""
    idx = range(N_BINS)
    b1 = pd.cut(df[var1], bins=LIKERT_BIN_EDGES, labels=False, include_lowest=True)
    b2 = pd.cut(df[var2], bins=LIKERT_BIN_EDGES, labels=False, include_lowest=True)
    grouped = df.groupby([b1, b2])
    grid = grouped[target].mean().unstack().reindex(index=idx, columns=idx)
    sizes = grouped.size().unstack().reindex(index=idx, columns=idx).fillna(0)
    im = ax.imshow(grid.values, origin="lower", aspect="auto",
                   cmap="RdYlGn", vmin=0, vmax=1)
    ax.set(xticks=idx, yticks=idx, xlabel=label(var2), ylabel=label(var1))
    ax.set_xticklabels(ticklabels(var2), fontsize=7)
    ax.set_yticklabels(ticklabels(var1), fontsize=7)
    ax.set_title(f"→ {label(target)}", fontsize=10)
    for r in idx:
        for c in idx:
            v, n = grid.values[r, c], sizes.values[r, c]
            if not np.isnan(v) and n >= 5:
                ax.text(c, r, f"{v:.2f}\nn={int(n)}", ha="center", va="center", fontsize=7)
    return im


n_rows = len(COMBO_ROWS)
fig, axes = plt.subplots(n_rows, 2, figsize=(18, 4.5 * n_rows))

for i, (v1, v2_base, swap_others) in enumerate(COMBO_ROWS):
    for j, (tgt, suffix) in enumerate([("adherence_mask", "_mask"), ("adherence_dist", "_dist")]):
        v2 = (v2_base + suffix) if swap_others else v2_base
        im = combo_heatmap(axes[i, j], df, v1, v2, tgt)

fig.tight_layout(rect=[0, 0, 0.94, 0.97])
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.3, label="Mean adherence (0–1)",
             location="right", pad=0.02)
fig.suptitle("Combined influence on adherence: Mask wearing (left), physical distancing (right)",
             fontsize=14)
fig.savefig(OUT_DIR / "combined_influence.png", bbox_inches="tight")
plt.close(fig)
print("Saved combined_influence.png")

# 5b. Combined influence after neighbourhood pooling of sparse cells
N_MIN_POOL = 30


def neighbour_layers(n_bins=N_BINS):
    """Grid offsets grouped into successive enrichment layers.

    Ordered by Chebyshev distance first (how many rings out) and Manhattan
    distance second, so a cell is enriched by its four direct (rook)
    neighbours before its four diagonal ones, completing the 3×3 block before
    the next ring is considered:

        layer 0 -> ( 0,±1), (±1, 0)          direct neighbours
        layer 1 -> (±1,±1)                   diagonal neighbours
        layer 2 -> ( 0,±2), (±2, 0)          next ring, straight
        layer 3 -> (±1,±2), (±2,±1)          next ring, knight-ish
        layer 4 -> (±2,±2)                   next ring, corners
        ...
    """
    layers = {}
    for dr in range(-(n_bins - 1), n_bins):
        for dc in range(-(n_bins - 1), n_bins):
            if (dr, dc) == (0, 0):
                continue
            key = (max(abs(dr), abs(dc)), abs(dr) + abs(dc))
            layers.setdefault(key, []).append((dr, dc))
    return [layers[k] for k in sorted(layers)]


NEIGHBOUR_LAYERS = neighbour_layers()


def pooled_cells(df, var1, var2, target, n_min=N_MIN_POOL):
    """Per-cell observations after enriching sparse cells from their neighbours.

    A cell with fewer than `n_min` observations absorbs the next layer of
    neighbours, and keeps absorbing further layers until it reaches `n_min`
    or the grid is exhausted. Enrichment always draws on the *original* cell
    contents, so pooling never cascades: a cell that has itself been enriched
    does not pass borrowed observations on to anyone else. Observations are
    therefore reused across cells and the pooled counts sum to more than len(df).

    Returns dicts keyed by (row, col): pooled values, original n, layers absorbed.
    """
    b1 = pd.cut(df[var1], bins=LIKERT_BIN_EDGES, labels=False, include_lowest=True)
    b2 = pd.cut(df[var2], bins=LIKERT_BIN_EDGES, labels=False, include_lowest=True)
    keep = b1.notna() & b2.notna() & df[target].notna()
    vals = df.loc[keep, target]

    cells = {(r, c): np.empty(0) for r in range(N_BINS) for c in range(N_BINS)}
    for (r, c), grp in vals.groupby([b1[keep].astype(int), b2[keep].astype(int)]):
        cells[(int(r), int(c))] = grp.to_numpy()

    pooled, own_n, used = {}, {}, {}
    for r in range(N_BINS):
        for c in range(N_BINS):
            pool = [cells[(r, c)]]
            own_n[(r, c)] = pool[0].size
            k = 0
            while sum(a.size for a in pool) < n_min and k < len(NEIGHBOUR_LAYERS):
                for dr, dc in NEIGHBOUR_LAYERS[k]:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < N_BINS and 0 <= cc < N_BINS:
                        pool.append(cells[(rr, cc)])
                k += 1
            used[(r, c)] = k
            pooled[(r, c)] = np.concatenate(pool)
    return pooled, own_n, used


def pooled_grid(df, var1, var2, target, n_min=N_MIN_POOL):
    """Cell means, pooled n, original n and absorbed layers on the var1 x var2 grid."""
    pooled, own_n, used = pooled_cells(df, var1, var2, target, n_min)
    shape = (N_BINS, N_BINS)
    mean = np.full(shape, np.nan)
    pooled_n = np.zeros(shape, dtype=int)
    own = np.zeros(shape, dtype=int)
    layers = np.zeros(shape, dtype=int)
    for (r, c), arr in pooled.items():
        pooled_n[r, c] = arr.size
        own[r, c] = own_n[(r, c)]
        layers[r, c] = used[(r, c)]
        if arr.size:
            mean[r, c] = arr.mean()
    return mean, pooled_n, own, layers


def pooled_heatmap(ax, df, var1, var2, target, n_min=N_MIN_POOL):
    """Heatmap of the neighbourhood-pooled mean target in a var1 x var2 grid."""
    grid, sizes, own, used = pooled_grid(df, var1, var2, target, n_min)
    idx = range(N_BINS)
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set(xticks=list(idx), yticks=list(idx), xlabel=label(var2), ylabel=label(var1))
    ax.set_xticklabels(ticklabels(var2), fontsize=7)
    ax.set_yticklabels(ticklabels(var1), fontsize=7)
    ax.set_title(f"→ {label(target)}", fontsize=10)
    for r in idx:
        for c in idx:
            if np.isnan(grid[r, c]):
                continue
            txt = f"{grid[r, c]:.2f}\nn={sizes[r, c]}"
            if used[r, c]:
                txt += f"\n(own {own[r, c]}, +{used[r, c]})"
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                                           ec="black", lw=1.4, ls=":"))
            ax.text(c, r, txt, ha="center", va="center", fontsize=6.5)
    return im, sizes, own, used


fig, axes = plt.subplots(n_rows, 2, figsize=(18, 4.5 * n_rows))

for i, (v1, v2_base, swap_others) in enumerate(COMBO_ROWS):
    for j, (tgt, suffix) in enumerate([("adherence_mask", "_mask"), ("adherence_dist", "_dist")]):
        v2 = (v2_base + suffix) if swap_others else v2_base
        im, sizes, own, used = pooled_heatmap(axes[i, j], df, v1, v2, tgt)
        if j == 0:
            print(f"  {v1} × {v2}: {(used > 0).sum()}/{used.size} cells enriched, "
                  f"max {used.max()} layer(s), Σn {own.sum()} → {sizes.sum()}")

fig.tight_layout(rect=[0, 0, 0.94, 0.97])
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.3, label="Mean adherence (0–1)",
             location="right", pad=0.02)
fig.suptitle(f"Combined influence after neighbourhood pooling (n_min={N_MIN_POOL}) — "
             "Mask wearing (left) · Physical distancing (right)\n"
             "dotted border = cell enriched from neighbours",
             fontsize=14)
fig.savefig(OUT_DIR / "combined_influence_pooled.png", bbox_inches="tight")
plt.close(fig)
print("Saved combined_influence_pooled.png")


# 5c. Appendix figures: original (left) vs. neighbourhood-pooled (right) 5x5 grids
APPENDIX_RC = {
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 300,
    "ps.fonttype": 42,
}
APPENDIX_COMBOS = [
    ("SSI_stewards", "communication_steward", False, "appendix_SSIstewards_commsteward"),
    ("SSI_crowd", "others_adhere", True, "appendix_SSIcrowd_othersadhere"),
]


def raw_grid(df, var1, var2, target):
    """Mean target and cell count on the plain var1 x var2 grid (no pooling)."""
    b1 = pd.cut(df[var1], bins=LIKERT_BIN_EDGES, labels=False, include_lowest=True)
    b2 = pd.cut(df[var2], bins=LIKERT_BIN_EDGES, labels=False, include_lowest=True)
    idx = range(N_BINS)
    grouped = df.groupby([b1, b2])[target]
    mean = grouped.mean().unstack().reindex(index=idx, columns=idx).values
    n = grouped.size().unstack().reindex(index=idx, columns=idx).fillna(0).values.astype(int)
    return mean, n


def appendix_panel(ax, mean, sizes, var1, var2, title, enriched=None, ylabel=True):
    cmap = plt.cm.RdYlGn.copy()
    edges = np.arange(N_BINS + 1) - 0.5
    im = ax.pcolormesh(edges, edges, np.ma.masked_invalid(mean), cmap=cmap, vmin=0, vmax=1,
                       edgecolors="white", linewidth=0.6)
    ax.set_facecolor("0.92")
    idx = range(N_BINS)
    ax.set_xticks(list(idx), ticklabels(var2))
    ax.set_yticks(list(idx), ticklabels(var1))
    ax.set_xlim(-0.5, N_BINS - 0.5)
    ax.set_ylim(-0.5, N_BINS - 0.5)
    ax.set_xlabel(label(var2))
    if ylabel:
        ax.set_ylabel(label(var1))
    ax.set_title(title)
    for r in idx:
        for c in idx:
            v, n = mean[r, c], sizes[r, c]
            if np.isnan(v):
                continue
            ax.text(c, r, f"{v:.2f}\n$n={int(n)}$", ha="center", va="center",
                    fontsize=7.5, color="white" if (v < 0.30 or v > 0.85) else "black")
            if enriched is not None and enriched[r, c]:
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                                           ec="black", lw=1.3, ls=(0, (2, 2))))
    return im


with mpl.rc_context(APPENDIX_RC):
    for v1, v2_base, swap_others, fname in APPENDIX_COMBOS:
        fig, axes = plt.subplots(2, 2, figsize=(9, 9.2), constrained_layout=True)
        for row, (tgt, suffix, measure) in enumerate([
                ("adherence_mask", "_mask", "Mask wearing"),
                ("adherence_dist", "_dist", "Physical distancing")]):
            v2 = (v2_base + suffix) if swap_others else v2_base
            mean_raw, n_raw = raw_grid(df, v1, v2, tgt)
            mean_pool, n_pool, _, used = pooled_grid(df, v1, v2, tgt)
            appendix_panel(axes[row, 0], mean_raw, n_raw, v1, v2, f"{measure} (original)")
            im = appendix_panel(axes[row, 1], mean_pool, n_pool, v1, v2,
                                f"{measure} (after merging)", enriched=used > 0, ylabel=False)
        for ax in axes.flatten():
            ax.tick_params(axis='x', rotation=90)
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), location="right", shrink=0.6, pad=0.02)
        cbar.set_label("Mean adherence")
        fig.suptitle(f"{label(v1)} × {label(v2_base)}")
        fig.savefig(OUT_DIR / f"{fname}.eps", format="eps")
        plt.close(fig)
        print(f"Saved {fname}.eps")


# 6. Extreme-response 2x2 heatmaps for the article (EPS, one column)
def extreme_pooled_grid(df, var1, var2, target, n_min=N_MIN_POOL):
    # Corners of the pooled grid: each anchor bin enriched from its neighbours.
    mean, pooled_n, _, _ = pooled_grid(df, var1, var2, target, n_min)
    corners = np.ix_([0, N_BINS - 1], [0, N_BINS - 1])
    return mean[corners], pooled_n[corners]

def extreme_ticklabels(col):
    labels = ticklabels(col)
    return [labels[0], labels[-1]]


with mpl.rc_context(PUB_RC):
    for v1, v2_base, swap_others, fname in EXTREME_COMBOS:
        fig, axes = plt.subplots(1, 2, figsize=PUB_FIG_SIZE, sharey=True, layout="constrained")
        for ax, (tgt, suffix, panel) in zip(axes, [
                ("adherence_mask", "_mask", "Mask wearing"),
                ("adherence_dist", "_dist", "Physical distancing")]):
            v2 = (v2_base + suffix) if swap_others else v2_base
            grid, sizes = extreme_pooled_grid(df, v1, v2, tgt)
            im = ax.imshow(grid, origin="lower", cmap="RdYlGn", vmin=0, vmax=1,
                           aspect="auto", interpolation="nearest")
            ax.set_xticks([0, 1], extreme_ticklabels(v2))
            ax.set_yticks([0, 1], extreme_ticklabels(v1))
            if panel == "Mask wearing":
                ax.set_ylabel(label(v1), fontsize=8)

            ax.set_title(panel)
            ax.tick_params(length=2)
            for r in range(2):
                for c in range(2):
                    v, n = grid[r, c], sizes[r, c]
                    if not np.isnan(v):
                        ax.text(c, r, f"{v:.2f}\n$n$={int(n)}", ha="center", va="center",
                                fontsize=8, color="white" if (v < 0.30 or v > 0.85) else "black")
        fig.text(0.6, 0.25, label(v2_base),
                 ha="center", va="center", fontsize=8)

        cbar = fig.colorbar(im, ax=axes, location="bottom", fraction=0.07, pad=0.2, aspect=40)
        cbar.set_label("Mean adherence", fontsize=8, labelpad=0)
        cbar.ax.tick_params(labelsize=7, length=2)
        fig.savefig(OUT_DIR / f"{fname}.eps", format="eps")
        plt.close(fig)
        print(f"Saved {fname}.eps")

# 7. Normalise predictors to [0, 1] and save
for c in predictors:
    df[c] = minmax(df[c])

df.to_csv(DATA_DIR / "prep_survey_data.csv", index=False)
print(f"Saved {len(df)} rows × {len(df.columns)} cols → {DATA_DIR / 'prep_survey_data.csv'}")