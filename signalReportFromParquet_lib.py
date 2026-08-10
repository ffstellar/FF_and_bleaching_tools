from time import time
from pathlib import Path
import pandas as pd
from ParquetWrapper import ParquetWrapper

import re
import matplotlib.pyplot as plt
import numpy as np


import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.cm as cm


# --------------------------------------------------------------------------------------------------
# -- IPA IO interface for file paths.
# --------------------------------------------------------------------------------------------------


# -- parquet, vmf and dapi files for each fov
def _parse_cr(stem, c_idx=1, r_idx=2):
    """Extract (c_str, r_str) from a filename stem like FOV001_C024_R043.
    Returns None if the stem doesn't match the expected pattern."""
    try:
        parts = stem.split("_")
        c_str = parts[c_idx][1:]  # "C024" -> "024"
        r_str = parts[r_idx][1:]  # "R043" -> "043"
        if not c_str.isdigit() or not r_str.isdigit():
            return None
        return c_str, r_str
    except (IndexError, ValueError):
        return None


def _parse_fov_index(stem):
    """Extract the numeric FOV index from a filename stem like FOV001, CAT200, VM200.
    Strips any leading non-digit prefix from the first underscore-delimited token.
    Returns None if no numeric index can be parsed."""
    try:
        token = stem.split("_")[0]  # "CAT200" from "CAT200_C024_R043"
        num_str = re.sub(r"^\D+", "", token)  # "200"
        return int(num_str) if num_str.isdigit() else None
    except (IndexError, ValueError):
        return None


def create_fov_files_df(well_folder):
    # -- listing all the vmf files in the well folder
    vmf_files = list(Path(well_folder).rglob("*.vmf"))

    # -- listing all CAT parquet files in the well folder (may be absent)
    parquet_files = list(Path(well_folder).rglob("CAT*.parquet"))

    # -- list all the DAPI tiff files whose names end with _405_Nuc (may be absent)
    dapi_files = list(Path(well_folder).rglob("FOV*_405_Nuc.tif"))

    # -- build lookup dicts by FOV index, skipping files with unparseable names
    parquet_by_idx = {}
    for f in parquet_files:
        idx = _parse_fov_index(f.stem)
        if idx is not None:
            parquet_by_idx[idx] = f

    dapi_by_idx = {}
    for f in dapi_files:
        idx = _parse_fov_index(f.stem)
        if idx is not None:
            dapi_by_idx[idx] = f

    # -- deduplicate vmf files: keep one per FOV index, preferring the shallowest path
    vmf_by_idx = {}
    for f in sorted(vmf_files):
        idx = _parse_fov_index(f.stem)
        if idx is None:
            continue
        if idx not in vmf_by_idx or len(f.parts) < len(vmf_by_idx[idx].parts):
            vmf_by_idx[idx] = f

    # -- build FOV DataFrame, skipping vmf files with unparseable names
    fov_records = []
    for fov_index, vmf_file in sorted(vmf_by_idx.items()):
        cr = _parse_cr(vmf_file.stem)
        if cr is None:
            print(f"Warning: skipping vmf with unexpected name: {vmf_file.name}")
            continue
        fov_c_str, fov_r_str = cr
        fov_records.append(
            {
                "FOV": fov_index,
                "FOV_C": int(fov_c_str),
                "FOV_R": int(fov_r_str),
                "vmf_path": vmf_file,
                "parquet_path": parquet_by_idx.get(fov_index),
                "dapi_path": dapi_by_idx.get(fov_index),
            }
        )

    return pd.DataFrame(fov_records)


# -- file all well folders --
def find_well_folders(root_folder):
    """
    Find well folder(s) relative to root_folder using three strategies in order:

    1. **root_folder is itself a well folder** — if root_folder matches [A-C][1-4]
       and contains a "Pipeline" or "RoundXX" subdirectory, return it as a
       single-row DataFrame with ``well_folder = root_folder``.
    2. **root_folder contains well folders** — recursively scan root_folder for
       subdirectories matching [A-C][1-4] with a "Pipeline" or "RoundXX" child.
       All matches are collected and returned together. Once a valid well folder
       is found its subdirectories are not explored further.
    3. **a parent of root_folder is a well folder** — walk up the parent chain and
       return the first ancestor that matches [A-C][1-4] with a "Pipeline" or
       "RoundXX" child. In this case the ``well`` name is taken from the matching
       ancestor, but ``well_folder`` is set to ``root_folder`` so that downstream
       loading is scoped to the exact path provided by the user.

    A well folder is identified by:
    - A name matching [A-C][1-4] (e.g. "A1", "B3")
    - At least one child subdirectory named "Pipeline" or "RoundXX" (XX = two digits)

    If none of the three strategies finds a valid well folder, an empty DataFrame
    is returned.

    Parameters
    ----------
    root_folder : str or Path
        Directory to start from. Can be a well folder itself, an experiment
        folder containing multiple well folders, or a subfolder inside a well
        (e.g. ``…/B1/Pipeline/Analysis Group``).

    Returns
    -------
    pd.DataFrame
        Columns: "well" (str, e.g. "A2"), "well_folder" (Path).
        - Strategies 1 & 2: ``well_folder`` is the well root directory.
        - Strategy 3: ``well_folder`` is ``root_folder`` (the path provided).
    """
    root = Path(root_folder)
    well_pattern = re.compile(r"^[A-C][1-4]$")
    sub_pattern = re.compile(r"^(Pipeline|Round\d{2})$")

    def _is_well_folder(path):
        """Return True if path matches the well folder criteria."""
        if not well_pattern.match(path.name):
            return False
        try:
            children = [c.name for c in path.iterdir() if c.is_dir()]
        except PermissionError:
            return False
        return any(sub_pattern.match(c) for c in children)

    # -- Strategy 1: root_folder itself is a well folder --
    if _is_well_folder(root):
        return pd.DataFrame(
            [{"well": root.name, "well_folder": root}],
            columns=["well", "well_folder"],
        )

    # -- Strategy 2: scan root_folder for well subfolders --
    records = []
    queue = [root]
    while queue:
        current = queue.pop()
        try:
            children_dirs = [c for c in current.iterdir() if c.is_dir()]
        except PermissionError:
            continue
        for candidate in children_dirs:
            if _is_well_folder(candidate):
                records.append({"well": candidate.name, "well_folder": candidate})
                # do not recurse into well folders
            else:
                queue.append(candidate)

    if records:
        return pd.DataFrame(records, columns=["well", "well_folder"])

    # -- Strategy 3: walk up the parent chain --
    for parent in root.parents:
        if _is_well_folder(parent):
            return pd.DataFrame(
                [{"well": parent.name, "well_folder": root}],
                columns=["well", "well_folder"],
            )

    # Nothing found
    return pd.DataFrame(columns=["well", "well_folder"])


# ---------------------------------------------------------------------------------------
# -- Load signal and background dataframes from parquet files in a well folder --
# ---------------------------------------------------------------------------------------
def load_S_and_bg_df_from_parquet(
    wellfolder_path,
    max_file_to_process=None,
    CONVERT_TO_PHOTOE=True,
    offset1=48,  # camera offset RGB channels, in DN
    gain1=1.9,  # photo e-/DN, RGB channels
    offset2=100,  # camera offset 750 channel, in DN
    gain2=0.33,  # photo e-/DN, 750 channel
):
    """
    Scan a well folder for all CAT parquet files and extract per-FOV signal and
    background statistics for each channel and round.

    For each CAT parquet file the function:
      - loads the amplicon table via ParquetWrapper
      - computes the 99th percentile intensity per channel/round (signal)
      - computes the median background intensity per channel/round (background)
      - extracts spatial metadata (well, group, region, FOV, FOV_C, FOV_R) from
        the file path and filename

    If CONVERT_TO_PHOTOE is True, values are converted from camera DN to
    photo-electrons:
      - signal:     DN × gain
      - background: (DN − offset).clip(0) × gain

    RGB channels (488 / 555 / 640 nm) use gain1 / offset1.
    NIR channel  (750 nm)             uses gain2 / offset2.

    Parameters
    ----------
    wellfolder_path : str or Path
        Root folder of the well; searched recursively for CAT*.parquet files.
    max_file_to_process : int or None
        Maximum number of CAT parquet files to process. None = process all.
    CONVERT_TO_PHOTOE : bool
        If True, convert DN values to photo-electrons before returning.
    offset1 : float
        Camera offset (DN) for 488 / 555 / 640 nm channels.
    gain1 : float
        Conversion gain (e⁻/DN) for 488 / 555 / 640 nm channels.
    offset2 : float
        Camera offset (DN) for the 750 nm channel.
    gain2 : float
        Conversion gain (e⁻/DN) for the 750 nm channel.

    Returns
    -------
    df_S : pd.DataFrame
        One row per (FOV, channel). Columns: wavelength, FOV, round 0 … round N,
        FOV_C, FOV_R, Well, Group, Region, Date, filepath.
        Values are 99th-percentile intensities (in e⁻ if CONVERT_TO_PHOTOE).
    df_bg : pd.DataFrame
        Same structure as df_S. Values are median background intensities
        (in e⁻ if CONVERT_TO_PHOTOE).
    """

    channel_dict = {0: 488, 1: 555, 2: 640, 3: 750}

    # -- find all parquet files starting with CAT in the wellfolder_path
    parquet_files = list(Path(wellfolder_path).rglob("CAT*.parquet"))

    # -- read metadata from the first file to get max_round
    first_wrapper = ParquetWrapper(str(parquet_files[0]))
    max_round = first_wrapper.metadata["Rounds"] - 1

    # -- initialize the output dataframes
    round_columns = [f"round {i}" for i in range(max_round + 1)]
    columns = (
        ["wavelength", "FOV"]
        + round_columns
        + ["FOV_C", "FOV_R", "Well", "Group", "Region", "Date", "filepath"]
    )
    df_S = pd.DataFrame(columns=columns)
    df_bg = pd.DataFrame(columns=columns)

    # -- process each parquet file and append results to the dataframes --
    rows_S = []
    rows_bg = []
    for file_idx, file_path in enumerate(parquet_files[:max_file_to_process]):
        t_start = time()
        total_files = (
            len(parquet_files)
            if max_file_to_process is None
            else min(len(parquet_files), max_file_to_process)
        )
        print(f"Processing file ({file_idx + 1}/{total_files}): {Path(file_path).name}")

        try:
            wrapper = ParquetWrapper(file_path)
            df = wrapper.GetAmpliconTable()
        except FileNotFoundError as e:
            print(f"  WARNING: Skipping file — {e}")
            continue
        except Exception as e:
            print(f"  WARNING: Skipping file due to unexpected error — {e}")
            continue

        df.columns = [
            f.replace("_AvgInt", "").replace("R", "r").replace("CH", "c")
            for f in df.columns
        ]
        print(f"  Parquet load time : {time() - t_start:.2f}s")

        # -- extract metadata from file path --
        parts = Path(file_path).parts
        well = parts[parts.index("Pipeline") - 1]
        group = parts[parts.index("Pipeline") + 1]
        region = parts[parts.index("Pipeline") + 2]
        date = "YYYYMMDD"  # Placeholder for date, as it's not in the path

        # -- extract fov c and fov r from file name: digits after _C and _R segments --
        stem_parts = Path(file_path).stem.split("_")
        fov_c = int(
            next(p[1:] for p in stem_parts if p.startswith("C") and p[1:].isdigit())
        )
        fov_r = int(
            next(p[1:] for p in stem_parts if p.startswith("R") and p[1:].isdigit())
        )

        # -- extract fov from file name: number after CAT --
        fov_index = Path(file_path).stem.split("_")[0].replace("CAT", "")
        fov = f"FOV{int(fov_index):04d}"

        meta = {
            "FOV": fov,
            "FOV_C": fov_c,
            "FOV_R": fov_r,
            "Well": well,
            "Group": group,
            "Region": region,
            "Date": date,
            "filepath": file_path,
            "N_feature": len(df),
        }

        # -- background median and net signal (q99) per channel/round --
        # WARNING :: the following assumes that what is contained in the parquet files is :
        # - Signal is expressed in counts and background subtracted
        # - background is expressed in counts and INCLUDES THE BIAS
        for channel, wavelength in channel_dict.items():
            sig_cols = [f"r{i}c{channel}" for i in range(max_round + 1)]
            bkg_cols = [f"r{i}c{channel}_Bkg" for i in range(max_round + 1)]
            if not all(c in df.columns for c in sig_cols + bkg_cols):
                continue
            med = df[bkg_cols].median()
            rows_bg.append(
                {
                    "wavelength": wavelength,
                    **{f"round {i}": med[bkg_cols[i]] for i in range(max_round + 1)},
                    **meta,
                }
            )
            q99 = df[sig_cols].quantile(0.99)
            rows_S.append(
                {
                    "wavelength": wavelength,
                    **{f"round {i}": q99[sig_cols[i]] for i in range(max_round + 1)},
                    **meta,
                }
            )

        print(f"  Done in {time() - t_start:.2f}s")

    # -- single concat at the end --
    if rows_S:
        df_S = pd.DataFrame(rows_S)
    if rows_bg:
        df_bg = pd.DataFrame(rows_bg)

    # -- convert to photo electrons --
    if CONVERT_TO_PHOTOE:
        round_cols = [
            c
            for c in df_S.columns
            if str(c).startswith("round ") and str(c).split()[-1].isdigit()
        ]

        # signal: multiply by gain
        gain_vec = df_S["wavelength"].map(
            {488: gain1, 555: gain1, 640: gain1, 750: gain2}
        )
        df_S[round_cols] = df_S[round_cols].multiply(gain_vec.values, axis=0)

        # background: subtract offset, clip to 0, then multiply by gain
        offset_vec = df_bg["wavelength"].map(
            {488: offset1, 555: offset1, 640: offset1, 750: offset2}
        )
        gain_vec_bg = df_bg["wavelength"].map(
            {488: gain1, 555: gain1, 640: gain1, 750: gain2}
        )
        df_bg[round_cols] = df_bg[round_cols].subtract(offset_vec.values, axis=0)
        df_bg[round_cols] = df_bg[round_cols].clip(lower=0)
        df_bg[round_cols] = df_bg[round_cols].multiply(gain_vec_bg.values, axis=0)

    return df_S, df_bg


# ---------------------------------------------------------------------------------------
# -- Compute S2N dataframe --
# ---------------------------------------------------------------------------------------
def calculate_S2N_from_dfS_and_dfbg(df_S, df_bg):
    """
    Calculate Signal-to-Noise ratio (S2N) dataframe from signal and background dataframes.

    This function computes S2N using the formula:
    S2N = Signal / sqrt(Signal + Background + rn_photoe^2)

    Where rn_photoe (read noise in photoelectrons) is:
    - 2.3 for wavelengths 488, 555, 640 nm
    - 2.75 for wavelength 750 nm

    Args:
        df_S (pd.DataFrame): Signal dataframe with 'wavelength' column and signal values
        df_bg (pd.DataFrame): Background dataframe with matching structure to df_S
    Returns:
        pd.DataFrame: S2N dataframe with same structure as input dataframes, containing S2N
        values for 'mean' column and all columns starting with 'round '
    Example:
        df_S2N = calculate_S2N_dfS_and_dfbg(df_S, df_bg)
    """

    # Create copy of signal dataframe to store S2N values
    df_S2N = df_S.copy()

    # - initiailize S2N output data frame & create rn column -
    # Set default read noise value
    df_S2N["rn_photoe"] = 2.3

    # Set specific read noise value for 750 nm channel
    for index, row in df_S2N.iterrows():
        wavelength = row["wavelength"]
        if wavelength == 750:
            df_S2N.at[index, "rn_photoe"] = 2.75

    # Calculate S2N for all relevant columns ('mean' and columns starting with 'round ')
    for col in df_S2N.columns:
        if col == "mean" or col.startswith("round "):
            # NaN → 0 and clip to 0 so missing data doesn't propagate
            sig = df_S[col].fillna(0).clip(lower=0)
            bg = df_bg[col].fillna(0).clip(lower=0)
            # S2N = Signal / sqrt(Signal + Background + rn_photoe^2)
            df_S2N[col] = sig / (sig + bg + df_S2N["rn_photoe"] ** 2) ** 0.5

    return df_S2N


# ---------------------------------------------------------------------------------------
# -- Compute per-well background statistics --
# ---------------------------------------------------------------------------------------
def calculate_bg_mean_per_well(df_bg):
    """
    Aggregate per-FOV background values (df_bg) into per-well medians (df_bg_mean).

    For each combination of (Well, Group, Region, Date, wavelength) the
    function computes the median of every 'round X' column across all FOVs in
    that well, then adds a 'mean' column containing the mean of those round
    medians.

    Parameters
    ----------
    df_bg : pd.DataFrame
        Per-FOV background DataFrame as returned by load_S_and_bg_df_from_parquet.
        Must contain columns: wavelength, round 0 … round N, Well, Group,
        Region, Date.

    Returns
    -------
    df_bg_mean : pd.DataFrame
        One row per (Well, Group, Region, Date, wavelength). Columns:
        wavelength, mean, round 0 … round N, Well, Group, Region, Date.
    """
    round_cols = [
        c
        for c in df_bg.columns
        if str(c).startswith("round ") and str(c).split()[-1].isdigit()
    ]
    group_keys = ["wavelength", "Well", "Group", "Region", "Date"]

    # median of each round column across all FOVs in the same well/wavelength group
    # clip negative background values to 0 before aggregation
    _df_bg = df_bg[group_keys + round_cols].copy()
    _df_bg[round_cols] = _df_bg[round_cols].clip(lower=0)
    df_bg_mean = (
        _df_bg.groupby(group_keys, sort=False)[round_cols].median().reset_index()
    )

    # mean across rounds for each row
    df_bg_mean.insert(1, "mean", df_bg_mean[round_cols].mean(axis=1))

    return df_bg_mean


# ---------------------------------------------------------------------------------------
# -- Compute per-well signal statistics --
# ---------------------------------------------------------------------------------------
def calculate_S_mean_per_well(df_S):
    """
    Aggregate per-FOV signal values (df_S) into per-well medians (df_S_mean).

    For each combination of (Well, Group, Region, Date, wavelength) the
    function computes the median of every 'round X' column across all FOVs in
    that well, then adds a 'mean' column containing the mean of those round
    medians.

    Parameters
    ----------
    df_S : pd.DataFrame
        Per-FOV signal DataFrame as returned by load_S_and_bg_df_from_parquet.
        Must contain columns: wavelength, round 0 … round N, Well, Group,
        Region, Date.

    Returns
    -------
    df_S_mean : pd.DataFrame
        One row per (Well, Group, Region, Date, wavelength). Columns:
        wavelength, mean, round 0 … round N, Well, Group, Region, Date.
    """
    round_cols = [
        c
        for c in df_S.columns
        if str(c).startswith("round ") and str(c).split()[-1].isdigit()
    ]
    group_keys = ["wavelength", "Well", "Group", "Region", "Date"]

    # median of each round column across all FOVs in the same well/wavelength group
    # clip negative signal values to 0 before aggregation
    _df_S = df_S[group_keys + round_cols].copy()
    _df_S[round_cols] = _df_S[round_cols].clip(lower=0)
    df_S_mean = _df_S.groupby(group_keys, sort=False)[round_cols].median().reset_index()

    # mean across rounds for each row
    df_S_mean.insert(1, "mean", df_S_mean[round_cols].mean(axis=1))

    return df_S_mean


# ---------------------------------------------------------------------------------------
# -- Compute per-well signal statistics --
# ---------------------------------------------------------------------------------------
def calculate_S2N_mean_from_dfS_and_dfbg(
    df_S_mean: pd.DataFrame, df_bg_mean: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate Signal-to-Noise ratio (S2N) dataframe from signal and background dataframes.

    This function computes S2N using the formula:
    S2N = (Signal - Background) / sqrt((Signal - Background) + Background + rn_photoe^2)

    Where rn_photoe (read noise in photoelectrons) is:
    - 2.3 for wavelengths 488, 555, 640 nm
    - 2.75 for wavelength 750 nm

    Args:
        df_S_mean (pd.DataFrame): Signal dataframe with 'wavelength' column and signal values
        df_bg_mean (pd.DataFrame): Background dataframe with matching structure to df_S_mean

    Returns:
        pd.DataFrame: S2N dataframe with same structure as input dataframes, containing S2N values
                     for 'mean' column and all columns starting with 'round '

    Example:
        df_S2N_mean = calculate_S2N_mean_dfS_and_dfbg(df_S_mean, df_bg_mean)
    """

    # Create copy of signal dataframe to store S2N values
    df_S2N_mean = df_S_mean.copy()

    # Set default read noise value
    df_S2N_mean["rn_photoe"] = 2.3

    # Set specific read noise value for 750 nm channel
    for index, row in df_S2N_mean.iterrows():
        wavelength = row["wavelength"]
        if wavelength == 750:
            df_S2N_mean.at[index, "rn_photoe"] = 2.75

    # Calculate S2N for all relevant columns ('mean' and columns starting with 'round ')
    for col in df_S2N_mean.columns:
        if col == "mean" or col.startswith("round "):
            # NaN → 0 and clip to 0 so missing data doesn't propagate
            sig = df_S_mean[col].fillna(0).clip(lower=0)
            bg = df_bg_mean[col].fillna(0).clip(lower=0)
            # S2N = Signal / sqrt(Signal + Background + rn_photoe^2)
            df_S2N_mean[col] = sig / (sig + bg + df_S2N_mean["rn_photoe"] ** 2) ** 0.5

    return df_S2N_mean


# ---------------------------------------------------------------------------------------
# -- Helper functions for figure manipulation in pdf generation  --
# ---------------------------------------------------------------------------------------


def fig_to_array(fig):
    """Convert matplotlib figure to numpy array."""
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()

    # Use buffer_rgba() for newer matplotlib versions, fall back to tostring_rgb()
    try:
        buf = fig.canvas.buffer_rgba()
        buf = np.asarray(buf)
        # Convert RGBA to RGB by dropping the alpha channel
        buf = buf[:, :, :3]
    except AttributeError:
        # Fallback for older matplotlib versions
        try:
            buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape(h, w, 3)
        except AttributeError:
            # Try tostring_argb as another fallback
            buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
            buf = buf.reshape(h, w, 4)
            # Convert ARGB to RGB by reordering and dropping alpha
            buf = buf[:, :, 1:4]  # Drop alpha channel and reorder

    return buf


def save_figures_side_by_side(
    pdf,
    figures_data,
    round_num,
    well,
    fig_width=12,
    aspect_ratio=0.8,
    title=None,
    description=None,
):
    """Save multiple figures from the same round side by side in PDF."""
    n_figs = len(figures_data)
    if n_figs == 0:
        return

    # Convert figures to arrays
    images = []
    channel_info = []

    for fig_title, fig_description, fig in figures_data:
        images.append(fig_to_array(fig))
        # Extract channel info from title
        if "Channel" in fig_title:
            channel_part = fig_title.split("Channel")[1].split("(")[0].strip()
            wavelength_part = fig_title.split("(")[1].split(")")[0]
            channel_info.append(f"C{channel_part} ({wavelength_part})")
        else:
            channel_info.append("")

    # Create combined figure with subplots
    combined_fig, axes = plt.subplots(
        1,
        n_figs,
        figsize=(
            fig_width * n_figs,
            fig_width * aspect_ratio,
        ),
    )

    # Handle single figure case
    if n_figs == 1:
        axes = [axes]

    # Display each image
    for idx, (img, ch_info) in enumerate(zip(images, channel_info)):
        axes[idx].imshow(img)
        axes[idx].axis("off")
        if ch_info:
            axes[idx].set_title(ch_info, fontsize=12, fontweight="bold")

    # Set overall title and optional description
    _suptitle = (
        title
        if title is not None
        else f"FOV S2N - Well {well} - Round {round_num} (All Channels)"
    )
    combined_fig.suptitle(
        _suptitle,
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    if description:
        combined_fig.text(
            0.5,
            0.01,
            description,
            ha="center",
            va="bottom",
            fontsize=9,
            style="italic",
            wrap=True,
        )

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    pdf.savefig(combined_fig, bbox_inches="tight")
    plt.close(combined_fig)

    # Close original figures
    for _, _, fig in figures_data:
        plt.close(fig)


# --------------------------------------------------------------------------
# -- Visualize FOV layout with option to display a scalar field and highlight FOVs
# --------------------------------------------------------------------------
def visualize_FOV_field_layout(
    vmf_df,
    HIGHLIGHT_FOVS=None,  # e.g., ["FOV001", "FOV010"]
    COLOR_FIELD=None,  # eg: "FOV_C"
    COLOR_MAP="viridis",  # e.g., viridis, plasma, coolwarm
    well_name=None,
    px_size_um=0.225,
    FOV_x_size_um=None,
    FOV_y_size_um=None,
    min_value_range=None,  # Optional: minimum value for color scale
    max_value_range=None,  # Optional: maximum value for color scale
):
    """
    Visualize FOV field layout as rectangles with optional color coding and highlighting.

    Parameters:
        vmf_df (pd.DataFrame): DataFrame with FOV data, must contain 'FOV_C', 'FOV_R', 'FOV' columns
        HIGHLIGHT_FOVS (list, optional): List of FOV names to highlight with green thick borders
        COLOR_FIELD (str, optional): Column name to use for color mapping
        COLOR_MAP (str, optional): Matplotlib colormap name
        well_name (str, optional): Explicit well name to use in the figure title
        px_size_um (float, optional): Pixel size in micrometers
        FOV_x_size_um (float, optional): FOV width in micrometers
        FOV_y_size_um (float, optional): FOV height in micrometers
        min_value_range (float, optional): Minimum value for color scale
        max_value_range (float, optional): Maximum value for color scale

    Returns:
        matplotlib.figure.Figure: Figure handle (call .show() to display)
    """

    # Check required columns
    required_cols = ["FOV_C", "FOV_R", "FOV"]
    missing_cols = [col for col in required_cols if col not in vmf_df.columns]
    if missing_cols:
        raise ValueError(f"DataFrame missing required columns: {missing_cols}")

    # Set default FOV sizes if not provided
    if FOV_x_size_um is None:
        FOV_x_size_um = 1504 * px_size_um
    if FOV_y_size_um is None:
        FOV_y_size_um = 1052 * px_size_um

    # Check COLOR_FIELD exists if specified
    if COLOR_FIELD is not None and COLOR_FIELD not in vmf_df.columns:
        raise ValueError(f"COLOR_FIELD '{COLOR_FIELD}' not found in DataFrame columns")

    # Calculate figure dimensions based on FOV layout
    fov_c_values = pd.to_numeric(vmf_df["FOV_C"], errors="coerce")
    fov_r_values = pd.to_numeric(vmf_df["FOV_R"], errors="coerce")

    layout_width = (fov_c_values.max() - fov_c_values.min() + 1) * FOV_x_size_um
    layout_height = (fov_r_values.max() - fov_r_values.min() + 1) * FOV_y_size_um

    # Calculate figure size with minimum size constraints and aspect ratio preservation
    base_width = max(
        8, layout_width / 50000
    )  # Scale factor to get reasonable figure size
    base_height = max(6, layout_height / 50000)

    # Ensure minimum size for readability and add extra space for region labels
    fig_width = max(base_width, 10)
    fig_height = max(base_height + 2, 8)  # Add 2 inches for region labels

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # Setup colormap if COLOR_FIELD is specified
    if COLOR_FIELD is not None and COLOR_FIELD in vmf_df.columns:
        # Convert color field values to numeric
        color_values = pd.to_numeric(vmf_df[COLOR_FIELD], errors="coerce")
        # Create colormap — accepts either a string name or a Colormap object
        import matplotlib.colors as mcolors

        if isinstance(COLOR_MAP, mcolors.Colormap):
            cmap = COLOR_MAP
        else:
            cmap = plt.get_cmap(COLOR_MAP)

        # Set up normalization with optional min/max constraints
        vmin = min_value_range if min_value_range is not None else color_values.min()
        vmax = max_value_range if max_value_range is not None else color_values.max()
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        use_colormap = True
    else:
        use_colormap = False

    # Add rectangle for each FOV
    for _, row in vmf_df.iterrows():
        x_pos = float(row["FOV_C"]) * FOV_x_size_um
        y_pos = float(row["FOV_R"]) * FOV_y_size_um

        # Determine face color
        if use_colormap:
            color_val = pd.to_numeric(row[COLOR_FIELD], errors="coerce")
            facecolor = cmap(norm(color_val))
            alpha = 0.7
        else:
            facecolor = "none"
            alpha = 1.0

        # Determine edge color and line width for highlighting
        if HIGHLIGHT_FOVS is not None and row["FOV"] in HIGHLIGHT_FOVS:
            edgecolor = "green"
            linewidth = 4
            # Ensure highlighted FOVs are visible even with colormap
            if use_colormap:
                alpha = 0.9  # Make highlighted FOVs more opaque
        else:
            edgecolor = "lightgray"
            linewidth = 1

        rect = Rectangle(
            (x_pos, y_pos),
            FOV_x_size_um,
            FOV_y_size_um,
            linewidth=linewidth,
            edgecolor=edgecolor,
            facecolor=facecolor,
            alpha=alpha,
        )
        ax.add_patch(rect)

        # Add FOV name text in the center of the rectangle
        text_x = x_pos + FOV_x_size_um / 2
        text_y = y_pos + FOV_y_size_um / 2

        # Build display label only: remove round prefix like 'R1_' and simplify FOV digits.
        fov_display = row["FOV"]
        if isinstance(fov_display, str):
            # Remove round identifier prefix for cleaner labels (e.g., 'R2_FOV001' -> 'FOV001').
            fov_display = re.sub(r"^R\d+_", "", fov_display)
            if fov_display.startswith("FOV"):
                # Extract digits after 'FOV' and convert to int-like display by trimming leading zeros.
                fov_match = re.search(r"FOV0*(\d+)", fov_display)
                if fov_match:
                    fov_display = fov_match.group(1)

        # Calculate adaptive font size based on figure size and FOV dimensions
        min_fov_dim = min(FOV_x_size_um, FOV_y_size_um)
        adaptive_fontsize = max(8, min(16, min_fov_dim / 15000))  # Scale with FOV size

        ax.text(
            text_x,
            text_y,
            fov_display,
            ha="center",
            va="center",
            fontsize=adaptive_fontsize,
            fontweight="light",
            color="lightgray",
        )

    # Add colorbar if using colormap
    if use_colormap:
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label(COLOR_FIELD)

    # Add region labels if multiple regions exist
    if "Region" in vmf_df.columns:
        unique_regions = vmf_df["Region"].unique()
        if len(unique_regions) > 1:
            for region in unique_regions:
                region_fovs = vmf_df[vmf_df["Region"] == region]
                if len(region_fovs) > 0:
                    # Calculate center position of this region's FOVs
                    region_fov_c_values = pd.to_numeric(
                        region_fovs["FOV_C"], errors="coerce"
                    )
                    region_fov_r_values = pd.to_numeric(
                        region_fovs["FOV_R"], errors="coerce"
                    )

                    center_x = (
                        region_fov_c_values.mean() * FOV_x_size_um + FOV_x_size_um / 2
                    )
                    # Position label below the bottommost FOV with increased spacing
                    label_spacing = max(FOV_y_size_um * 0.3, 50)  # Adaptive spacing
                    bottom_y = (
                        region_fov_r_values.max() * FOV_y_size_um
                        + FOV_y_size_um
                        + label_spacing
                    )

                    # Calculate adaptive font size for region labels
                    region_fontsize = max(10, min(14, fig_width))

                    ax.text(
                        center_x,
                        bottom_y,
                        f"Region: {region}",
                        ha="center",
                        va="top",
                        fontsize=region_fontsize,
                        fontweight="bold",
                    )

    ax.set_xlabel("X (in microns)")
    ax.set_ylabel("Y (in microns)")

    # Create dynamic title
    well_info = well_name
    if well_info is None:
        well_info = vmf_df["Well"].iloc[0] if "Well" in vmf_df.columns else "Unknown"
    if COLOR_FIELD is not None:
        title = f"FOV distribution - Displayed: {COLOR_FIELD} - Well: {well_info}"
    else:
        title = f"FOV distribution - Well: {well_info}"
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.autoscale()

    return fig


def visualize_Nfeature_distribution(
    df_S, column_name="N_feature", fig_width=5, fig_height=7
):
    """
    Visualize the distribution of N_feature values across FOVs.

    The figure combines a violin plot, a box-and-whisker plot, and
    individual jittered data points.

    Parameters
    ----------
    df_S : pd.DataFrame
        Per-FOV signal DataFrame containing the column to plot.
    column_name : str
        Column to plot. Default is "N_feature".
    fig_width : float
        Figure width in inches. Default is 5.
    fig_height : float
        Figure height in inches. Default is 7.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure handle (call .show() to display).
    """
    _dark_purple = "#4A148C"
    _light_purple = "#CE93D8"

    data = df_S[column_name].dropna().values

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # Violin plot
    parts = ax.violinplot(data, positions=[0], showmedians=False, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_facecolor(_light_purple)
        pc.set_edgecolor(_dark_purple)
        pc.set_alpha(0.5)

    # Box-and-whisker overlay
    ax.boxplot(
        data,
        positions=[0],
        widths=0.25,
        patch_artist=True,
        boxprops=dict(facecolor="white", color=_dark_purple),
        medianprops=dict(color="#E65100", linewidth=2),
        whiskerprops=dict(color=_dark_purple),
        capprops=dict(color=_dark_purple),
        flierprops=dict(marker="", linestyle="none"),
    )

    # Jittered individual points
    rng = np.random.default_rng(seed=0)
    x_jitter = rng.uniform(-0.05, 0.05, size=len(data))
    ax.scatter(x_jitter, data, alpha=0.4, s=15, color=_dark_purple, zorder=3)

    ax.set_xticks([0])
    ax.set_xticklabels([column_name])
    ax.set_ylabel("Count")
    ax.set_title(f"Distribution of {column_name} across FOVs")

    # Overlay median and std annotation
    median_val = np.median(data)
    std_val = np.std(data)
    ax.text(
        0.97,
        0.97,
        f"Median: {median_val:.1f}\nStd: {std_val:.1f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color=_dark_purple,
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            edgecolor=_dark_purple,
            alpha=0.8,
        ),
    )

    plt.tight_layout()
    return fig
