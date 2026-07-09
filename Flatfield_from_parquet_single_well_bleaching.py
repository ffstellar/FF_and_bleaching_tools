import os
import glob
import math
import numpy as np
import pandas as pd

from pathlib import Path


import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
from matplotlib.cm import ScalarMappable as _ScalarMappable
from matplotlib.colors import Normalize as _Normalize, TwoSlopeNorm as _TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable as _make_axes_locatable

# ------------------------------------------------------------------------------------------
# -- user input --
# -------------------------------------------------------------------------------------------

# -- INPUT:: contains all the output files of Flatfield_from_parquet_process_experiment_list.py
ff_folder = r"C:\Users\FrancoisFinet\OneDrive - Stellaromics\Documents\V4_IPA_performance evaluation\Flatfielding_report_from_parquet\Alpha2_FF_bleaching_analysis"


# ------------------------------------------------------------------------------------------
# -- DO NOT EDIT AFTER THIS --
# -------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------
# -- list all bleaching related files --
# ----------------------------------------------------------------------------------------------
# -- list files for all channels using bleach-map pattern
file_pattern = "_bleaching_profile_fit.csv"


df_files = pd.DataFrame(
    {"file_path": sorted(glob.glob(os.path.join(ff_folder, f"*{file_pattern}")))}
)
df_files["file_name"] = df_files["file_path"].apply(os.path.basename)
df_files["date"] = df_files["file_name"].str.extract(r"(\d{8})").astype(int)
df_files["well_name"] = df_files["file_name"].str.extract(r"__(Well[^_]+)__")
df_files["channel_index"] = (
    df_files["file_name"]
    .str.extract(r"_r0c(\d+)_bleaching_profile_fit\.csv")
    .astype(int)
)


# -- keep only the first well and first date listed in df_files (current ordering)

# experiment key = file name without the channel-specific suffix
df_files["experiment_key"] = df_files["file_name"].str.replace(
    r"_r0c\d+_bleaching_profile_fit\.csv$", "", regex=True
)

if not df_files.empty:
    first_well_name = df_files["well_name"].iloc[0]
    first_experiment_key = df_files["experiment_key"].iloc[0]
    df_files = df_files[
        (df_files["well_name"] == first_well_name)
        & (df_files["experiment_key"] == first_experiment_key)
    ].copy()


# -------------------------------------------------------------------------
# -- FIGURE :: plot x_profile_mean overlaid by channel for each experiment
# -------------------------------------------------------------------------
FOV_X_SIZE = 3104
FOV_X_OVERLAP = 327


channel_colors = {
    0: "blue",
    1: "green",
    2: "red",
    3: "purple",
}


for _exp_key, _df_exp in df_files.groupby("experiment_key"):
    plt.figure(figsize=(10, 6))

    for _ch in sorted(_df_exp["channel_index"].dropna().unique().astype(int)):
        _row = _df_exp[_df_exp["channel_index"] == _ch].iloc[0]
        _df_profile = pd.read_csv(_row["file_path"])
        _x_col = "x_center_px" if "x_center_px" in _df_profile.columns else None
        _x_vals = _df_profile[_x_col] if _x_col is not None else _df_profile.index

        plt.plot(
            _x_vals,
            _df_profile["x_profile_mean"],
            color=channel_colors.get(_ch, "black"),
            label=f"ch {_ch}",
            linewidth=2,
        )
        plt.plot(
            _x_vals,
            _df_profile["x_profile_fit"],
            color=channel_colors.get(_ch, "black"),
            linestyle=":",
            linewidth=1,
            label=f"ch {_ch} fit",
        )

    plt.axvspan(
        FOV_X_SIZE - FOV_X_OVERLAP,
        FOV_X_SIZE,
        color="grey",
        alpha=0.18,
        label="FOV overlap region",
    )

    plt.title(f"x_profile_mean by channel: {_exp_key}")
    plt.xlabel("x_center_px")
    plt.ylabel("x_profile_mean")
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend(title="channel index")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------------
# -- FIGURE:: compare fitted sigmoid parameters across channels for each experiment
# ---------------------------------------------------------------------------------
param_cols = ["sigmoid_A", "sigmoid_k", "sigmoid_x0"]
param_rows = []

for _exp_key, _df_exp in df_files.groupby("experiment_key"):
    for _ch in sorted(_df_exp["channel_index"].dropna().unique().astype(int)):
        _row = _df_exp[_df_exp["channel_index"] == _ch].iloc[0]
        _df_profile = pd.read_csv(_row["file_path"])

        _row_out = {
            "experiment_key": _exp_key,
            "channel_index": int(_ch),
        }
        for _param in param_cols:
            if _param in _df_profile.columns:
                _vals = pd.to_numeric(_df_profile[_param], errors="coerce").dropna()
                _row_out[_param] = float(_vals.iloc[0]) if len(_vals) > 0 else np.nan
            else:
                _row_out[_param] = np.nan
        param_rows.append(_row_out)

df_param_compare = pd.DataFrame(param_rows).sort_values(
    ["experiment_key", "channel_index"]
)

print("\nSigmoid fit parameter comparison by experiment and channel:")
print(df_param_compare.to_string(index=False))

for _exp_key, _df_exp in df_param_compare.groupby("experiment_key"):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
    _df_exp = _df_exp.sort_values("channel_index")
    _x = _df_exp["channel_index"].to_numpy(dtype=int)
    _colors = [channel_colors.get(int(_ch), "black") for _ch in _x]

    for _ax, _param in zip(axes, param_cols):
        _y = _df_exp[_param].to_numpy(dtype=float)
        _ax.bar(_x, _y, color=_colors, alpha=0.8)
        _ax.set_title(_param)
        _ax.set_xlabel("channel index")
        _ax.grid(True, axis="y", alpha=0.3)

        if _param == "sigmoid_A":
            _ax.set_ylim(0, 1)
            _ymax = np.nanmax(_y) if np.isfinite(_y).any() else 0.0
            _offset = max(0.005, 0.03 * abs(_ymax))
            for _xi, _yi, _ci in zip(_x, _y, _colors):
                if np.isfinite(_yi):
                    _ax.text(
                        _xi,
                        _yi + _offset,
                        f"{_yi:.4f}",
                        ha="center",
                        va="bottom",
                        color=_ci,
                        fontsize=9,
                        fontweight="bold",
                    )

    axes[0].set_ylabel("parameter value")
    fig.suptitle(f"Sigmoid parameter comparison by channel: {_exp_key}")
    fig.tight_layout()
    plt.show()
