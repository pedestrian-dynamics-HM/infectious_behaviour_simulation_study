import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

sns.set_theme(style="whitegrid", context="paper")
logging.getLogger("matplotlib.backends.backend_ps").setLevel(logging.ERROR)

BASE_DIR = os.path.abspath(os.path.join("..", "02_experiments", "output"))
outdir = os.path.abspath("comparison_mc_convergence")
os.makedirs(outdir, exist_ok=True)

FIG_WIDTH_IN = 7.0
FIG_HEIGHT_IN = 9.2
PNG_DPI = 400
RASTER_DPI = 300

# histogram appearance
X_MAX = 35
BIN_WIDTH = 2
XTICKS = [0, 10, 20, 30]
BINS = np.arange(-0.5, X_MAX + BIN_WIDTH, BIN_WIDTH)
HIST_ALPHA = 0.5
COLOR_100 = "#757575"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
})

high_risk_threshold = 178.8
param_option_count = 4
XLABEL = "Number of highly exposed agents in imitating group"
LABEL_100, LABEL_1000 = r"$n=10^{2}$", r"$n=10^{3}$"

GROUPS = [
    {
        "header": "Communication effectiveness and shared social identity with stewards",
        "xlabel": "Number of highly exposed agents",
        "color": "#249150",
        "param_order": [0, 2, 1, 3],
        "column_titles": [
            "Weak SSI with stewards\nineffective communication",
            "Weak SSI with stewards\neffective communication",
            "Strong SSI with stewards\nineffective communication",
            "Strong SSI with stewards\neffective communication",
        ],
        "rows": [
            ("Mask wearing (infectious agent does not wear a mask)",
             "unstructuredQueue_mask_communication_100", "unstructuredQueue_mask_communication_1000"),
            ("Physical distancing (infectious agent does not keep distance)",
             "unstructuredQueue_dist_communication_infnotadh_100", "unstructuredQueue_dist_communication_infnotadh_1000"),
            ("Physical distancing (infectious agent keeps distance)",
             "unstructuredQueue_dist_communication_infadh_100", "unstructuredQueue_dist_communication_infadh_1000"),
        ],
    },
    {
        "header": "Adherence of role models and shared social identity with role models",
        "xlabel": "Number of highly exposed agents in imitating group",
        "color": "#2b6cb0",
        "param_order": [2, 0, 3, 1],
        "column_titles": [
            "Weak SSI with role models\n0% adherence of role models",
            "Weak SSI with role models\n100% adherence of role models",
            "Strong SSI with role models\n0% adherence of role models",
            "Strong SSI with role models\n100% adherence of role models",
        ],
        "rows": [
            ("Mask wearing (infectious agent does not wear a mask)",
             "unstructuredQueue_mask_othersadhere_100", "unstructuredQueue_mask_othersadhere_1000"),
            ("Physical distancing (infectious agent does not keep distance)",
             "unstructuredQueue_dist_othersadhere_infnotadh_100", "unstructuredQueue_dist_othersadhere_infnotadh_1000"),
            ("Physical distancing (infectious agent keeps distance)",
             "unstructuredQueue_dist_othersadhere_infadh_100", "unstructuredQueue_dist_othersadhere_infadh_1000"),
        ],
    },
]

LEFT, RIGHT, WSPACE = 0.09, 0.985, 0.18
PAD_TOP, PAD_BOT = 0.02, 0.02
H_HEADER, H_COLS, H_SUBHDR = 0.32, 0.46, 0.24
GAP_ROW, H_TICK, H_XLABEL, GROUP_GAP = 0.05, 0.24, 0.30, 0.28

def _f(inch):
    return inch / FIG_HEIGHT_IN

_nonaxis = (PAD_TOP + PAD_BOT + GROUP_GAP
            + 2 * (H_HEADER + H_COLS + 3 * H_SUBHDR + 2 * GAP_ROW + H_TICK + H_XLABEL))
AXIS_H = (FIG_HEIGHT_IN - _nonaxis) / 6.0


def load_high_risk_counts(sim_dir):
    """param_id -> array of high-risk counts (one entry per repetition)."""
    df = pd.read_csv(os.path.join(sim_dir, "qoi_results.csv"), index_col=False)
    df = df.groupby(["id", "run_id", "pedestrianId"]).tail(1)

    reps = df["id"].nunique() / param_option_count
    df["param_id"] = np.floor(df["id"].div(reps)).astype(int)

    filtered = (
        df.sort_values(["id", "run_id", "param_id"])
        .groupby(["id", "run_id", "param_id"], group_keys=False)
        .apply(lambda group: group.iloc[20:])  # skip first 20 rows of each group
    )

    all_combinations = (
        df.groupby(["id", "run_id", "param_id"]).size().reset_index(name="total_count")
    )
    high_risk = (
        filtered.loc[filtered["degreeOfExposure-PID1"] > high_risk_threshold]
        .groupby(["id", "run_id", "param_id"]).size().reset_index(name="high_risk_count")
    )
    high_risk = all_combinations.merge(high_risk, on=["id", "run_id", "param_id"], how="left")
    high_risk["high_risk_count"] = high_risk["high_risk_count"].fillna(0).astype(int)

    return {
        pid: high_risk.loc[high_risk["param_id"] == pid, "high_risk_count"].to_numpy()
        for pid in high_risk["param_id"].unique()
    }


def draw_panel(ax, c_1000, c_100, color):
    for data, col in ((c_1000, color), (c_100, COLOR_100)):
        ax.hist(data, bins=BINS, density=True, color=col, alpha=HIST_ALPHA, rasterized=True)
        ax.hist(data, bins=BINS, density=True, histtype="step", color=col, linewidth=0.8)
    ax.set_xlim(-0.5, X_MAX)
    ax.set_xticks(XTICKS)


_y = 1.0 - _f(PAD_TOP)
layout = []
for gi, group in enumerate(GROUPS):
    header_cy = _y - _f(H_HEADER) / 2
    _y -= _f(H_HEADER)
    cols_cy = _y - _f(H_COLS) / 2
    _y -= _f(H_COLS)
    bands, subs = [], []
    for ri in range(3):
        if ri > 0:
            _y -= _f(GAP_ROW)
        subs.append(_y - _f(H_SUBHDR) / 2)
        _y -= _f(H_SUBHDR)
        bands.append((_y - _f(AXIS_H), _y))
        _y -= _f(AXIS_H)
    _y -= _f(H_TICK)
    xlabel_cy = _y - _f(H_XLABEL) / 2
    _y -= _f(H_XLABEL)
    if gi == 0:
        _y -= _f(GROUP_GAP)
    layout.append(dict(header_cy=header_cy, cols_cy=cols_cy, subs=subs, bands=bands, xlabel_cy=xlabel_cy))

fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
xmid = (LEFT + RIGHT) / 2

for group, lay in zip(GROUPS, layout):
    color = group["color"]
    fig.text(xmid, lay["header_cy"], group["header"],
             ha="center", va="center", fontsize=11.5, fontweight="bold")
    top_axes = None
    for ri, (subheader, dir_100, dir_1000) in enumerate(group["rows"]):
        b, t = lay["bands"][ri]
        gs = fig.add_gridspec(1, 4, left=LEFT, right=RIGHT, bottom=b, top=t, wspace=WSPACE)
        axes = [fig.add_subplot(gs[0, 0])]
        for ci in range(1, 4):
            axes.append(fig.add_subplot(gs[0, ci], sharey=axes[0]))
        if ri == 0:
            top_axes = axes

        counts_100 = load_high_risk_counts(os.path.join(BASE_DIR, dir_100))
        counts_1000 = load_high_risk_counts(os.path.join(BASE_DIR, dir_1000))
        for ci, (ax, pid) in enumerate(zip(axes, group["param_order"])):
            draw_panel(ax, counts_1000.get(pid, np.array([])),
                       counts_100.get(pid, np.array([])), color)
            if ci == 0:
                ax.set_ylabel("Density")
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
            if ri != 2:
                ax.tick_params(labelbottom=False)

        fig.text(xmid, lay["subs"][ri], subheader, ha="center", va="center", fontsize=9.5)
        if ri == 0:
            axes[0].legend(
                handles=[Patch(facecolor=color, alpha=HIST_ALPHA, label=LABEL_1000),
                         Patch(facecolor=COLOR_100, alpha=HIST_ALPHA, label=LABEL_100)],
                loc="upper right", frameon=False, handlelength=1.2,
            )

    for ci, ax in enumerate(top_axes):
        pos = ax.get_position()
        fig.text((pos.x0 + pos.x1) / 2, lay["cols_cy"], group["column_titles"][ci],
                 ha="center", va="center", fontsize=8.5)
    fig.text(xmid, lay["xlabel_cy"], group["xlabel"], ha="center", va="center", fontsize=9.5)

fig.savefig(os.path.join(outdir, "convergence_high_risk.png"), dpi=PNG_DPI)
fig.savefig(os.path.join(outdir, "convergence_high_risk.eps"), dpi=RASTER_DPI)
plt.close(fig)