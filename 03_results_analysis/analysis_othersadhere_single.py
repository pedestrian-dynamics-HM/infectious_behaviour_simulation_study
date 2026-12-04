import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper")

SIM_DIR = os.path.abspath(os.path.join(
    "..", "02_experiments", "output",
    "unstructuredQueue_mask_othersadhere_1000",
))
path2sample = os.path.join(SIM_DIR, "sample_data.csv")
path2qoi = os.path.join(SIM_DIR, "qoi_results.csv")
outdir = os.path.abspath("results_unstructuredQueue_mask_othersadhere_1000")
os.makedirs(outdir, exist_ok=True)
fig_title = "Mask wearing\n(infectious agent does not wear a mask)"
#fig_title = "Physical distancing\n(infectious agent keeps distance)"
#fig_title = "Physical distancing\n(infectious agent does not keep distance)"

COLUMN_WIDTH_IN = 3.5
FIG_WIDTH_IN = COLUMN_WIDTH_IN
FIG_HEIGHT_IN = 2.5
PNG_DPI = 400
OUTPUT_FORMATS = ("eps", "png")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "figure.figsize": (FIG_WIDTH_IN, FIG_HEIGHT_IN),
    "savefig.dpi": PNG_DPI,
})

IDENTITY_COLUMNS = {
    "Low SSI": [2, 0],
    "High SSI": [3, 1],
}
ADHERENCE_TICKS = ["0%", "100%"]


def summarize_by_identity(df, value_col):
    """Return (mean_df, std_df) laid out per IDENTITY_COLUMNS."""
    def stat_table(stat):
        return pd.DataFrame({
            label: [df.loc[df["param_id"] == pid, value_col].agg(stat) for pid in pids]
            for label, pids in IDENTITY_COLUMNS.items()
        })
    return stat_table("mean"), stat_table("std")


def _save_all_formats(fig, outpath_noext):
    for ext in OUTPUT_FORMATS:
        fig.savefig(f"{outpath_noext}.{ext}")


def bar_plot(mean_df, std_df, ylabel, ylim, outpath_noext, xticklabels=None):
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    mean_df.plot.bar(
        ax=ax, rot=0, yerr=std_df, color=["#757575", "#1F56C4"],
        width=0.8, error_kw={"elinewidth": 0.8, "capsize": 2},
    )
    ax.set_ylabel(ylabel, rotation=90, va="center")
    ax.set_xlabel("Adherence of role model group")
    ax.set_xticks(range(len(ADHERENCE_TICKS)))
    ax.set_xticklabels(ADHERENCE_TICKS if xticklabels is None else xticklabels, rotation=0)
    ax.set_ylim(0, ylim)
    ax.set_title(fig_title, fontsize=8.5)
    ax.legend(loc="upper right", frameon=False, handlelength=1.2, borderaxespad=0.3)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.94, bottom=0.20)
    plt.tight_layout()
    _save_all_formats(fig, outpath_noext)
    plt.close(fig)


high_risk_threshold = 178.8
param_option_count = 4

data_df = pd.read_csv(path2qoi, index_col=False)
data_df = data_df.groupby(["id", "run_id", "pedestrianId"]).tail(1)
reps = data_df["id"].nunique() / param_option_count
data_df["param_id"] = np.floor(data_df["id"].div(reps)).astype(int)

filtered_df = (
    data_df
    .sort_values(["id", "run_id", "param_id"])
    .groupby(["id", "run_id", "param_id"], group_keys=False)
    .apply(lambda group: group.iloc[20:])  # skip first 20 rows of each group
)

all_combinations = data_df.groupby(["id", "run_id", "param_id"]).size().reset_index(name="total_count")

# mean exposure in imitating group
mean_exposure_df = (
    filtered_df
    .groupby(["id", "run_id", "param_id"])["degreeOfExposure-PID1"]
    .mean()
    .reset_index(name="mean_exposure")
)
mean_exposure_df = all_combinations.merge(mean_exposure_df, on=["id", "run_id", "param_id"], how="left")
mean_exposure_df["mean_exposure"] = mean_exposure_df["mean_exposure"].fillna(0).astype(int)

exposure_mean_df, exposure_std_df = summarize_by_identity(mean_exposure_df, "mean_exposure")
print(exposure_mean_df)
bar_plot(
    exposure_mean_df, exposure_std_df,
    ylabel="Mean exposure in\nimitating group",
    ylim=150,
    outpath_noext=os.path.join(outdir, "mean_exposure"),
)

# number of highly exposed agents in imitating group
high_risk_df = (filtered_df.loc[filtered_df["degreeOfExposure-PID1"] > high_risk_threshold]
                .groupby(["id", "run_id", "param_id"]).size().reset_index(name="high_risk_count"))
high_risk_df = all_combinations.merge(high_risk_df, on=["id", "run_id", "param_id"], how="left")
high_risk_df["high_risk_count"] = high_risk_df["high_risk_count"].fillna(0).astype(int)

high_risk_mean_df, high_risk_std_df = summarize_by_identity(high_risk_df, "high_risk_count")
print(high_risk_mean_df)
print(high_risk_std_df)
bar_plot(
    high_risk_mean_df, high_risk_std_df,
    ylabel="Highly exposed agents\nin imitating group",
    ylim=19,
    outpath_noext=os.path.join(outdir, "high_risk_mean"),
)