import os
import re
import numpy as np
import pandas as pd

from pathlib import Path


import matplotlib.pyplot as plt

# -------------------------------------------------------------------------------------------
# -- user input --
# -------------------------------------------------------------------------------------------

# -------------------------------------------------------------------------------------------
# INPUT:: contains all experiment level folders, each of which contains all well-level folders
# for that experiment. Each well-level folder contains all round-level folders,
# and each round-level folder contains all output files from Flatfield_from_parquet_process_experiment_list.py.
# -------------------------------------------------------------------------------------------
OUTPUT_ROOT_FOLDER = r"Z:\Kayla_Troutman\Photobleaching_Quant_20260731"

# Optional: process only selected experiment folders under OUTPUT_ROOT_FOLDER.
# This must be in list format.
# Example: ["20260715_2.5mMTX", "20260720_1mMTX"]
# None means process all detected experiment folders under OUTPUT_ROOT_FOLDER.
EXPERIMENT_FOLDER_FILTER = None

# ------------------------------------------------------------------------------------------
# -- DO NOT EDIT AFTER THIS --
# -------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------
# -- parse folder to find all round-level folders --
# ----------------------------------------------------------------------------------------------

def _find_round_folder(file_path):
    path = Path(file_path)
    for parent in path.parents:
        if re.match(r"^Round_?\d+$", parent.name, flags=re.IGNORECASE):
            return parent
    return None


def _parse_round_folder_number(round_folder):
    if round_folder is None:
        return None
    match = re.match(r"^Round_?(\d+)$", Path(round_folder).name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def _parse_row_col_from_filename(file_name):
    """Extract row/column indices from trailing _r<row>c<col> token."""
    match = re.search(
        r"_r(\d+)c(\d+)_bleaching_profile_fit\.csv$",
        str(file_name),
        flags=re.IGNORECASE,
    )
    if not match:
        return (np.nan, np.nan)
    return (int(match.group(1)), int(match.group(2)))


def _normalize_name(name):
    """Normalize names for robust user-provided filter matching."""
    return re.sub(r"\s+", "", str(name).strip().lower())


def _parse_structure_from_file(file_path, root_folder):
    """Return structure metadata for files under root/experiment/well/Round_<n>"""
    root_path = Path(root_folder)
    file_path = Path(file_path)
    round_folder = _find_round_folder(file_path)
    if round_folder is None:
        return None

    try:
        rel_round = round_folder.relative_to(root_path)
    except ValueError:
        # Fallback for mapped/network paths where one side may resolve to UNC.
        try:
            rel_round = round_folder.resolve().relative_to(root_path.resolve())
        except Exception:
            return None

    parts = rel_round.parts
    
    if len(parts) != 3:
        return None
    
    experiment_folder_name, well_folder_name, round_folder_name = parts

    if not re.match(r"^Round_?\d+$", round_folder_name, flags=re.IGNORECASE):
        return None

    return {
        "file_path": str(file_path),
        "file_name": file_path.name,
        "round_folder_path": str(round_folder),
        "round_folder_name": round_folder_name,
        "well_folder_name": well_folder_name,
        "experiment_folder_name": experiment_folder_name,
    }


round_folders = sorted(
    path for path in Path(OUTPUT_ROOT_FOLDER).rglob("Round*") if path.is_dir()
)
if not round_folders:
    raise ValueError(f"No round folders found under {OUTPUT_ROOT_FOLDER}")


#print(round_folders)

# ----------------------------------------------------------------------------------------------
# -- list all bleaching related files --
# ----------------------------------------------------------------------------------------------
# -- list files for all channels using bleach-map pattern
file_pattern = "_bleaching_profile_fit.csv"

profile_files = sorted(
    path
    for path in Path(OUTPUT_ROOT_FOLDER).rglob(f"*{file_pattern}")
    if path.is_file()
)
if not profile_files:
    raise ValueError(f"No bleaching profile files found under {OUTPUT_ROOT_FOLDER}")

structure_rows = []
skipped_structure_count = 0
for _file in profile_files:
    _parsed = _parse_structure_from_file(_file, OUTPUT_ROOT_FOLDER)
    if _parsed is not None:
        structure_rows.append(_parsed)
    else:
        skipped_structure_count += 1

if not structure_rows:
    raise ValueError(
        "No bleaching profile files matched root/experiment/well/round structure."
    )

if skipped_structure_count > 0:
    print(
        f"[INFO] Skipped {skipped_structure_count} file(s) outside root/experiment/well/round structure."
    )

df_files = pd.DataFrame(structure_rows)

if EXPERIMENT_FOLDER_FILTER is not None:
    detected_experiments = sorted(df_files["experiment_folder_name"].unique().tolist())
    detected_norm_map = {
        _normalize_name(name): name for name in detected_experiments
    }

    requested_experiments = [str(name) for name in EXPERIMENT_FOLDER_FILTER]
    selected_experiments = set()

    for requested_name in requested_experiments:
        requested_norm = _normalize_name(requested_name)
        if requested_norm in detected_norm_map:
            selected_experiments.add(detected_norm_map[requested_norm])
            continue

        # Fallback: allow unique substring matches if exact normalized match is absent.
        substring_matches = [
            name
            for name in detected_experiments
            if requested_norm in _normalize_name(name)
        ]
        if len(substring_matches) == 1:
            selected_experiments.add(substring_matches[0])
            print(
                f"[INFO] Filter '{requested_name}' matched by substring to '{substring_matches[0]}'."
            )
        elif len(substring_matches) > 1:
            print(
                f"[WARN] Filter '{requested_name}' matched multiple experiments and was skipped: {substring_matches}"
            )
        else:
            print(
                f"[WARN] Filter '{requested_name}' did not match any detected experiment folders."
            )

    experiment_filter_set = selected_experiments
    print(f"[INFO] Requested experiment filters: {requested_experiments}")
    print(f"[INFO] Matched experiment folders: {sorted(experiment_filter_set)}")

    df_files = df_files[
        df_files["experiment_folder_name"].isin(experiment_filter_set)
    ].copy()

if df_files.empty:
    raise ValueError(
        "No bleaching profile files matched the selected experiment folders. "
        f"Available experiments include: {sorted(pd.DataFrame(structure_rows)['experiment_folder_name'].unique().tolist())}"
    )

df_files["target_round_name"] = df_files["round_folder_path"].apply(
    _parse_round_folder_number
)
df_files[["parsed_row_index", "parsed_col_index"]] = df_files["file_name"].apply(
    lambda name: pd.Series(_parse_row_col_from_filename(name), dtype="float")
)

df_files["round_row_diff"] = df_files["target_round_name"] - df_files["parsed_row_index"]

offset_group_cols = ["experiment_folder_name", "well_folder_name"]

df_offset_map = (
    df_files.dropna(subset=["round_row_diff"])
    .groupby(offset_group_cols, as_index=False)["round_row_diff"]
    .agg(lambda s: int(s.mode().iloc[0]))
    .rename(columns={"round_row_diff": "inferred_round_offset"})
)

df_files = df_files.merge(df_offset_map, on=offset_group_cols, how="left")

global_round_row_diffs = df_files["round_row_diff"].dropna()
global_inferred_offset = (
    int(global_round_row_diffs.mode().iloc[0])
    if not global_round_row_diffs.empty
    else 1
)

df_files["inferred_round_offset"] = df_files["inferred_round_offset"].fillna(
    global_inferred_offset
)

df_files["target_round"] = (
    df_files["target_round_name"] - df_files["inferred_round_offset"]
)

df_files["channel_index"] = np.where(
    df_files["parsed_row_index"] == df_files["target_round"],
    df_files["parsed_col_index"],
    np.nan,
)

print(
    "[INFO] Global fallback round-to-row offset: "
    f"{global_inferred_offset}"
)

offset_summary = (
    df_offset_map.sort_values(offset_group_cols)
    .to_string(index=False)
    if not df_offset_map.empty
    else "<none>"
)
print("[INFO] Inferred round-to-row offset by experiment/well:")
print(offset_summary)

if df_files["channel_index"].isna().all():
    sample_names = df_files["file_name"].head(5).tolist()
    raise ValueError(
        "Could not parse channel index from filenames. "
        "Expected suffix like _r0c0_bleaching_profile_fit.csv. "
        f"Sample file names: {sample_names}"
    )

# Adds additional experiment/well/round metadata than the
# These labels allow summaries to be grouped by a specific round and well while 
# keeping the output files organized and reproducible.

df_files["analysis_label"] = df_files.apply(
    lambda row: "__".join(
        [
            row["experiment_folder_name"],
            row["well_folder_name"],
            row["round_folder_name"]
        ]
    ),
    axis=1,
)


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

param_cols = ["sigmoid_A", "sigmoid_k", "sigmoid_x0"]
param_rows = []

_grouped = list(df_files.groupby(["round_folder_path", "analysis_label"]))
print(f"[INFO] Processing {len(_grouped)} round/analysis group(s).")

for _group_index, ((_round_folder, _label), _df_exp) in enumerate(_grouped, start=1):
    _first_row = _df_exp.iloc[0]
    print(
        "[INFO] "
        f"Group {_group_index}/{len(_grouped)}: "
        f"experiment={_first_row['experiment_folder_name']}, "
        f"well={_first_row['well_folder_name']}, "
        f"round={_first_row['round_folder_name']}"
    )

    _safe_exp_key = str(_label).replace(os.sep, "_")
    _channel_profiles = {}
    _group_param_rows = []

    for _ch in sorted(_df_exp["channel_index"].dropna().unique().astype(int)):
        _row = _df_exp[_df_exp["channel_index"] == _ch].iloc[0]
        print(
            f"[INFO]   Loading channel {_ch} from file: {_row['file_name']}"
        )
        _df_profile = pd.read_csv(_row["file_path"])
        _channel_profiles[int(_ch)] = _df_profile

        _row_out = {
            "round_folder_path": _round_folder,
            "analysis_label": _label,
            "channel_index": int(_ch),
        }
        for _param in param_cols:
            if _param in _df_profile.columns:
                _vals = pd.to_numeric(_df_profile[_param], errors="coerce").dropna()
                _row_out[_param] = float(_vals.iloc[0]) if len(_vals) > 0 else np.nan
            else:
                _row_out[_param] = np.nan
        _group_param_rows.append(_row_out)
        param_rows.append(_row_out)

    if not _channel_profiles:
        continue

    # -------------------------------------------------------------------------
    # -- FIGURE :: plot x_profile_mean overlaid by channel for each experiment
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    for _ch in sorted(_channel_profiles):
        _df_profile = _channel_profiles[_ch]
        _x_col = "x_center_px" if "x_center_px" in _df_profile.columns else None
        _x_vals = _df_profile[_x_col] if _x_col is not None else _df_profile.index

        ax.plot(
            _x_vals,
            _df_profile["x_profile_mean"],
            color=channel_colors.get(_ch, "black"),
            label=f"ch {_ch}",
            linewidth=2,
        )
        ax.plot(
            _x_vals,
            _df_profile["x_profile_fit"],
            color=channel_colors.get(_ch, "black"),
            linestyle=":",
            linewidth=1,
            label=f"ch {_ch} fit",
        )

    ax.axvspan(
        FOV_X_SIZE - FOV_X_OVERLAP,
        FOV_X_SIZE,
        color="grey",
        alpha=0.18,
        label="FOV overlap region",
    )

    ax.set_title(f"x_profile_mean by channel: {_label}")
    ax.set_xlabel("x_center_px")
    ax.set_ylabel("x_profile_mean")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(title="channel index")
    fig.tight_layout()
    _fig_path = os.path.join(
        _round_folder, f"{_safe_exp_key}_x_profile_by_channel.png"
    )
    fig.savefig(_fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {_fig_path}")

    # ---------------------------------------------------------------------------------
    # -- FIGURE:: compare fitted sigmoid parameters across channels for each experiment
    # ---------------------------------------------------------------------------------
    _df_param_group = pd.DataFrame(_group_param_rows).sort_values("channel_index")
    _x = _df_param_group["channel_index"].to_numpy(dtype=int)
    _colors = [channel_colors.get(int(_ch), "black") for _ch in _x]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
    for _ax, _param in zip(axes, param_cols):
        _y = _df_param_group[_param].to_numpy(dtype=float)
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
    fig.suptitle(f"Sigmoid parameter comparison by channel: {_label}")
    fig.tight_layout()
    _fig_path = os.path.join(
        _round_folder, f"{_safe_exp_key}_sigmoidParam_by_channel.png"
    )
    fig.savefig(_fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {_fig_path}")

    # plot Sigmoid_A only with values annotated on top of the bars
    fig, ax = plt.subplots(figsize=(10, 6))
    _param = "sigmoid_A"
    _y = _df_param_group[_param].to_numpy(dtype=float)
    ax.bar(_x, _y, color=_colors, alpha=0.8)
    ax.set_title(_param)
    ax.set_xlabel("channel index")
    ax.grid(True, axis="y", alpha=0.3)

    ax.set_ylim(0, 1)
    _ymax = np.nanmax(_y) if np.isfinite(_y).any() else 0.0
    _offset = max(0.005, 0.03 * abs(_ymax))
    for _xi, _yi, _ci in zip(_x, _y, _colors):
        if np.isfinite(_yi):
            ax.text(
                _xi,
                _yi + _offset,
                f"{_yi:.4f}",
                ha="center",
                va="bottom",
                color=_ci,
                fontsize=9,
                fontweight="bold",
            )

    ax.set_ylabel("parameter value")
    fig.suptitle(f"Sigmoid parameter comparison by channel: {_label}")
    fig.tight_layout()
    _fig_path = os.path.join(_round_folder, f"{_safe_exp_key}_sigmoid-A_by_channel.png")
    fig.savefig(_fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {_fig_path}")

df_param_compare = pd.DataFrame(param_rows).sort_values(
    ["round_folder_path", "analysis_label", "channel_index"]
)

df_param_unique_labels = (
    df_param_compare.sort_values(["analysis_label", "channel_index"])
    .drop_duplicates(subset=["analysis_label"], keep="first")
    .loc[:, ["analysis_label"]]
    .reset_index(drop=True)
)

# creates a summary file in the OUTPUT_ROOT_FOLDER with all the sigmoid parameters for each round and channel
# if the files already exists, it will append the new data to the existing file

print("\nSigmoid fit parameter comparison by round folder and channel:")
print(df_param_compare.to_string(index=False))
_csv_path = os.path.join(OUTPUT_ROOT_FOLDER, "sigmoid_param_comparison_by_channel.csv")
if os.path.exists(_csv_path):
    df_existing_compare = pd.read_csv(_csv_path)
    df_param_compare = (
        pd.concat([df_existing_compare, df_param_compare], ignore_index=True)
        .drop_duplicates(subset=["analysis_label", "channel_index"], keep="last")
        .sort_values(["round_folder_path", "analysis_label", "channel_index"])
        .reset_index(drop=True)
    )
    df_param_compare.to_csv(_csv_path, index=False)
else:
    df_param_compare.to_csv(_csv_path, index=False)

_unique_csv_path = os.path.join(
    OUTPUT_ROOT_FOLDER, "sigmoid_param_comparison_unique_analysis_labels.csv"
)
if os.path.exists(_unique_csv_path):
    df_existing_unique = pd.read_csv(_unique_csv_path)
    df_param_unique_labels = (
        pd.concat([df_existing_unique, df_param_unique_labels], ignore_index=True)
        .drop_duplicates(subset=["analysis_label"], keep="first")
        .reset_index(drop=True)
    )
df_param_unique_labels.to_csv(_unique_csv_path, index=False)
print(f"Saved unique analysis label summary: {_unique_csv_path}")
