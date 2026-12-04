import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper")

# Three cases, stacked below each other
BASE_DIR = os.path.abspath(os.path.join("..", "02_experiments", "output"))
PANELS = [
    ("unstructuredQueue_mask_othersadhere_1000",
     "Mask wearing\n(infectious agent does not wear a mask)"),
    ("unstructuredQueue_dist_othersadhere_infnotadh_1000",
     "Physical distancing\n(infectious agent does not keep distance)"),
    ("unstructuredQueue_dist_othersadhere_infadh_1000",
     "Physical distancing\n(infectious agent keeps distance)"),
]

outdir = os.path.abspath("results_othersadhere_3plots")
os.makedirs(outdir, exist_ok=True)

# othersadhere sweeps the adherence of the role model group (0% -> 100%),
# not communication effectiveness.
xlabel = "Adherence of role models"
BAR_COLORS = ["#757575", "#1F56C4"]  # grey, blue {31, 86, 196}

# Shared y-limit for comparability. None -> each panel autoscales.
YLIM = 28

COLUMN_WIDTH_IN = 3
FIG_WIDTH_IN = COLUMN_WIDTH_IN
FIG_HEIGHT_IN = 5.4
PNG_DPI = 400
OUTPUT_FORMATS = ("eps", "png")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "figure.figsize": (FIG_WIDTH_IN, FIG_HEIGHT_IN),
    "savefig.dpi": PNG_DPI,
})

TITLE_SIZE = 8.0  # same as axes.labelsize (the y-label size)

# param_id -> (SSI level, adherence). Kept from your communication template
# ([0, 2] / [1, 3]). Your original othersadhere script used [2, 0] / [3, 1];
# if the 0% / 100% bars come out swapped, switch to that ordering.
IDENTITY_COLUMNS = {
    "Weak SSI with\nrole models": [2, 0],
    "Strong SSI with\nrole models": [3, 1],
}
ADHERENCE_TICKS = ["0%", "100%"]

high_risk_threshold = 178.8
param_option_count = 4


def summarize_by_identity(df, value_col):
    """Return (mean_df, std_df) laid out per IDENTITY_COLUMNS."""
    def stat_table(stat):
        return pd.DataFrame({
            label: [df.loc[df["param_id"] == pid, value_col].agg(stat) for pid in pids]
            for label, pids in IDENTITY_COLUMNS.items()
        })
    return stat_table("mean"), stat_table("std")


def high_risk_by_identity(sim_dir):
    """(mean_df, std_df) of the number of highly exposed agents per identity."""
    path2qoi = os.path.join(sim_dir, "qoi_results.csv")
    data_df = pd.read_csv(path2qoi, index_col=False)
    data_df = data_df.groupby(["id", "run_id", "pedestrianId"]).tail(1)

    reps = data_df["id"].nunique() / param_option_count
    data_df["param_id"] = np.floor(data_df["id"].div(reps)).astype(int)

    filtered_df = (
        data_df
        .sort_values(["id", "run_id", "param_id"])
        .groupby(["id", "run_id", "param_id"], group_keys=False)
        .apply(lambda group: group)
    )
    all_combinations = (
        data_df.groupby(["id", "run_id", "param_id"]).size().reset_index(name="total_count")
    )

    high_risk_df = (
        filtered_df.loc[filtered_df["degreeOfExposure-PID1"] > high_risk_threshold]
        .groupby(["id", "run_id", "param_id"]).size()
        .reset_index(name="high_risk_count")
    )
    high_risk_df = all_combinations.merge(
        high_risk_df, on=["id", "run_id", "param_id"], how="left"
    )
    high_risk_df["high_risk_count"] = high_risk_df["high_risk_count"].fillna(0).astype(int)

    return summarize_by_identity(high_risk_df, "high_risk_count")


fig, axes = plt.subplots(
    len(PANELS), 1, sharex=False, figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN)
)

for ax, (folder, title) in zip(axes, PANELS):
    mean_df, std_df = high_risk_by_identity(os.path.join(BASE_DIR, folder))
    print(title.replace("\n", " "))
    print(mean_df)
    print(std_df)

    mean_df.plot.bar(
        ax=ax, rot=0, yerr=std_df, color=BAR_COLORS, width=0.8,
        error_kw={"elinewidth": 0.8, "capsize": 2}, legend=False,
    )
    ax.set_ylabel("Highly exposed agents", rotation=90, va="center")
    ax.set_title(title, fontsize=TITLE_SIZE, fontfamily="cmb10", pad=3)
    if YLIM is not None:
        ax.set_ylim(0, YLIM)

# Legend on every panel.
for ax in axes:
    ax.legend(loc="upper right", frameon=False, handlelength=1.2, borderaxespad=0.3)

# x tick labels on every panel; x-label only on the lowest panel.
for ax in axes:
    ax.set_xticks(range(len(ADHERENCE_TICKS)))
    ax.set_xticklabels(ADHERENCE_TICKS, rotation=0)
    ax.tick_params(axis="x", pad=1.5, length=2)
    ax.set_xlabel(xlabel, labelpad=1)

#axes[-1].set_xlabel(xlabel)

fig.align_ylabels(axes)
fig.tight_layout(h_pad=0.8)

for ext in OUTPUT_FORMATS:
    fig.savefig(os.path.join(outdir, f"high_risk_mean_othersadhere_3plots.{ext}"))
plt.close(fig)