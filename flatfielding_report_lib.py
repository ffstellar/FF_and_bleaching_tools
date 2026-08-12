import re

import pandas as pd
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# -------------------------------------------------------------------
# -- single FOV comparison --


# -- function : analyze FOV overlap & scan direction at FOV --
def analyze_fov_overlap(fov, df_S2N_allFOV, well=None, group=None, region=None):
    """
    Analyze overlap conditions for a given FOV compared to previous FOVs

    Parameters:
    fov: str - current FOV identifier (e.g., "FOV0014")
    df_S2N_allFOV: DataFrame - contains FOV, FOV_C, FOV_R, Well, Group, Region columns
    well: str, optional - if provided, only consider FOVs with this well value
    group: str, optional - if provided, only consider FOVs with this group value
    region: str, optional - if provided, only consider FOVs with this region value

    Returns:
    tuple: (right_edge_overlap, left_edge_overlap, top_edge_overlap, bottom_edge_overlap)
           All boolean values indicating overlap conditions
    """

    def _fov_to_num(fov_val):
        """Convert a FOV value (string like 'FOV0014' or integer 14) to an integer."""
        if isinstance(fov_val, (int, float)):
            return int(fov_val)
        return int(str(fov_val).replace("FOV", "").lstrip("0") or "0")

    has_well = "Well" in df_S2N_allFOV.columns
    has_group = "Group" in df_S2N_allFOV.columns
    has_region = "Region" in df_S2N_allFOV.columns

    # Find current FOV information in the S2N dataframe
    current_fov_row = df_S2N_allFOV[df_S2N_allFOV["FOV"] == fov]

    if len(current_fov_row) == 0:
        print(f"FOV {fov} not found in df_S2N_allFOV")
        return False, False, False, False

    current_fov_c = current_fov_row["FOV_C"].iloc[0]
    current_fov_r = current_fov_row["FOV_R"].iloc[0]
    current_well = current_fov_row["Well"].iloc[0] if has_well else None
    current_group = current_fov_row["Group"].iloc[0] if has_group else None
    current_region = current_fov_row["Region"].iloc[0] if has_region else None

    # Use provided values or fall back to current FOV's values
    target_well = well if well is not None else current_well
    target_group = group if group is not None else current_group
    target_region = region if region is not None else current_region

    # Extract FOV number for comparison
    current_fov_num = _fov_to_num(fov)

    # Get all previous FOVs (with smaller FOV numbers), filtering by Well/Group/Region only if present
    previous_fovs = []
    for _, row in df_S2N_allFOV.iterrows():
        fov_num = _fov_to_num(row["FOV"])

        if fov_num >= current_fov_num:
            continue
        if has_well and target_well is not None and row["Well"] != target_well:
            continue
        if has_group and target_group is not None and row["Group"] != target_group:
            continue
        if has_region and target_region is not None and row["Region"] != target_region:
            continue
        previous_fovs.append(row)

    print(
        f"Current FOV {fov}: FOV_C={current_fov_c}, FOV_R={current_fov_r}"
        + (f", Well={current_well}" if has_well else "")
        + (f", Group={current_group}" if has_group else "")
        + (f", Region={current_region}" if has_region else "")
    )
    print(f"Found {len(previous_fovs)} previous FOVs matching criteria")

    # Initialize overlap flags
    right_edge_overlap = False
    left_edge_overlap = False
    top_edge_overlap = False
    bottom_edge_overlap = False

    # Check RIGHT/LEFT overlap: only look at immediately previous FOV (current_fov_num - 1)
    immediate_previous_fov_num = current_fov_num - 1
    immediate_previous_fov = None

    for prev_fov in previous_fovs:
        prev_fov_num = _fov_to_num(prev_fov["FOV"])

        if prev_fov_num == immediate_previous_fov_num:
            immediate_previous_fov = prev_fov
            break

    if immediate_previous_fov is not None:
        prev_fov_c = immediate_previous_fov["FOV_C"]

        # Right edge overlap: immediately previous FOV has greater column index
        if prev_fov_c > current_fov_c:
            right_edge_overlap = True

        # Left edge overlap: immediately previous FOV has smaller column index
        if prev_fov_c < current_fov_c:
            left_edge_overlap = True

    # Check TOP/BOTTOM overlap: look at ALL previous FOVs for spatial relationships
    for prev_fov in previous_fovs:
        prev_fov_c = prev_fov["FOV_C"]
        prev_fov_r = prev_fov["FOV_R"]

        # Top edge overlap: same column, row index one smaller
        if prev_fov_c == current_fov_c and prev_fov_r == (current_fov_r - 1):
            top_edge_overlap = True

        # Bottom edge overlap: same column, row index one larger
        if prev_fov_c == current_fov_c and prev_fov_r == (current_fov_r + 1):
            bottom_edge_overlap = True

    return right_edge_overlap, left_edge_overlap, top_edge_overlap, bottom_edge_overlap


def determine_motion_direction(FOV_index, df_S2N_allFOV):
    """
    Determine the scan motion direction for a given FOV based on its overlap neighborhood.

    Parameters:
    FOV_index: int - FOV number (e.g., 700 for FOV0700)
    df_S2N_allFOV: DataFrame - contains FOV layout with FOV_C, FOV_R, Well, Group, Region columns

    Returns:
    str or None: "left", "right", or None if the FOV is a row-start (no horizontal predecessor)
    """
    formatted_fov = f"FOV{FOV_index:04d}"
    if formatted_fov in df_S2N_allFOV["FOV"].values:
        fov_neighborhood = analyze_fov_overlap(formatted_fov, df_S2N_allFOV)
    else:
        fov_neighborhood = analyze_fov_overlap(FOV_index, df_S2N_allFOV)

    if fov_neighborhood[0]:
        return "left"
    elif fov_neighborhood[1]:
        return "right"
    else:
        return None


# find all fov ranges in df_allFOV that have same FOV_R:
def find_fov_ranges_by_row(df_allFOV, motion_direction=None, edge_buffer=3):
    """
    Find all groups of consecutive FOVs sharing the same FOV_R (scan row) and return
    them as a list of (FOV_index_start, FOV_index_end) tuples (end is exclusive).

    FOV numbers are extracted from the 'FOV' column (e.g. 'FOV0014' -> 14).
    Within each FOV_R group, FOVs are sorted by FOV number; the range is
    [first_fov_num, last_fov_num + 1).

    Parameters:
    df_allFOV: DataFrame - must contain 'FOV' and 'FOV_R' columns
    motion_direction: str or None - if 'left' or 'right', only rows whose scan direction
        (determined from the second FOV in the row) matches are returned.
    edge_buffer: int - number of FOVs to remove from each end of every range (default 3),
        and number of FOV_R rows to skip from the top and bottom of the full row range.
        Ranges that become empty after trimming are discarded entirely.

    Returns:
    list of tuples: [(start, end), ...] sorted by start FOV index
    """

    def _fov_to_num(v):
        if isinstance(v, (int, float)):
            return int(v)
        return int(str(v).replace("FOV", "").lstrip("0") or "0")

    df = df_allFOV.copy()
    df["_fov_num"] = df["FOV"].apply(_fov_to_num)

    # Determine which FOV_R values are interior (not edge rows)
    all_fov_r = sorted(df["FOV_R"].unique().tolist())
    if edge_buffer > 0 and len(all_fov_r) > 2 * edge_buffer:
        valid_fov_r = set(all_fov_r[edge_buffer:-edge_buffer])
    else:
        valid_fov_r = set()  # all rows are edge rows — return nothing

    fov_ranges = []
    for _fov_r, group in df.groupby("FOV_R"):
        if _fov_r not in valid_fov_r:
            continue
        fov_nums = sorted(group["_fov_num"].tolist())
        fov_set = set(fov_nums)
        if motion_direction is not None:
            # Use the second FOV in the row (index 1) to determine direction;
            # the very first FOV of a row has no horizontal predecessor so
            # determine_motion_direction returns None for it.
            probe_fov = fov_nums[1] if len(fov_nums) > 1 else fov_nums[0]
            row_direction = determine_motion_direction(probe_fov, df_allFOV)
            if row_direction != motion_direction:
                continue
        # Only keep FOVs where all edge_buffer neighbors exist
        valid_fovs = []
        for fov in fov_nums:
            has_all_left = all((fov - k) in fov_set for k in range(1, edge_buffer + 1))
            has_all_right = all((fov + k) in fov_set for k in range(1, edge_buffer + 1))
            if has_all_left and has_all_right:
                valid_fovs.append(fov)
        if valid_fovs:
            start = min(valid_fovs)
            end = max(valid_fovs) + 1
            if start < end:
                fov_ranges.append((start, end))
    fov_ranges.sort(key=lambda x: x[0])
    return fov_ranges


# -- filter ON sources based on intensity comparison across channels for a given round --
def filter_ON_sources(df, channel, round_num, all_channels=None):
    """
    Filter a DataFrame to keep only rows where the given channel is brighter
    than all other channels in the same round.

    Parameters:
    df: DataFrame - intensity features, must contain columns of the form
        'intensity_{channel}_{round_num}'
    channel: str - the channel to select ON sources for (e.g. '750')
    round_num: str or int - round number (e.g. '0' or 0)
    all_channels: list or None - all channel labels to compare against;
        defaults to ['488', '555', '640', '750']

    Returns:
    DataFrame: filtered to rows where intensity_{channel}_round{round_num}
               exceeds all other channels in the same round
    """
    if all_channels is None:
        all_channels = ["488", "555", "640", "750"]
    other_channels = [c for c in all_channels if c != channel]
    col_target = f"intensity_{channel}_round{round_num}"
    mask = pd.concat(
        [
            df[col_target] > df[f"intensity_{c}_round{round_num}"]
            for c in other_channels
        ],
        axis=1,
    ).all(axis=1)
    return df[mask]


# ------------------------------------------------------------------------
# -- calculate illumination flatness grid from a set of target FOVs --


def calculate_target_fov_illumination_grid(
    df_target_fovs,
    x_width,
    y_width,
    # NOTE: This is a significant change from the archived version, which assumed
    # a fixed round-0 analysis. The current implementation supports a selected round
    # so the same pipeline can be run against different experimental rounds.
    target_round=0,
    bin_step=50,
    signal_percentile=97,
    convert_to_photoe=True,
    bias1=48,
    gain1=1.9,
    bias2=100,
    gain2=0.35,
):
    """
    Estimate a per-channel illumination flatness matrix from a set of target FOVs.

    For each FOV:
      1. Load df_box_info from its parquet file.
        2. Identify ON sources in the selected round: a spot is ON for channel i
            when its r<target_round>ci value is strictly the maximum across all
            r<target_round>c* channels.
      3. Bin those ON-source positions onto a (x_width x y_width) / bin_step grid
         and compute the signal_percentile-th percentile per bin  →  fov_matrix.
      4. Normalise fov_matrix by its sum (removes absolute brightness differences).
    Finally, take the pixel-wise median of the normalised matrices across all valid FOVs.

    Parameters
    ----------
    df_target_fovs : DataFrame
        Must contain columns 'FOV' and 'parquet_path'.
    x_width, y_width : int
        FOV dimensions in pixels.
    target_round : int
        Round index to analyze (default 0).
    bin_step : int
        Spatial bin size in pixels (default 50).
    signal_percentile : float
        Percentile used as the representative bin intensity (default 97).
    convert_to_photoe : bool
        Passed through to create_box_info_df_from_parquet (default True).
    bias1, gain1, bias2, gain2 : float
        Photo-electron conversion parameters passed through to
        create_box_info_df_from_parquet.

    Returns
    -------
    dict  {channel_col: np.ndarray shape (n_x_bins, n_y_bins)}
        Median normalised flatness matrix per selected-round channel.
    """
    from ipa_io_interface_lib import create_box_info_df_from_parquet

    # -- build bin edges once --
    x_bin_edges = np.arange(0, x_width + 1, bin_step)
    y_bin_edges = np.arange(0, y_width + 1, bin_step)
    n_x = len(x_bin_edges) - 1
    n_y = len(y_bin_edges) - 1

    target_round = int(target_round)
    target_cols = None  # detected on first valid FOV
    n_channels = None
    all_matrices = (
        []
    )  # list of per-FOV normalised matrices, shape (n_channels, n_x, n_y)
    fov_count = 0
    n_total = len(df_target_fovs)

    for _, fov_row in df_target_fovs.iterrows():
        parquet_path = fov_row["parquet_path"]
        if parquet_path is None:
            continue

        # -- load one FOV at a time --
        try:
            df = create_box_info_df_from_parquet(
                parquet_path,
                convert_to_photoe=convert_to_photoe,
                bias1=bias1,
                gain1=gain1,
                bias2=bias2,
                gain2=gain2,
                target_round_indices=[target_round],
            )
        except Exception as exc:
            print(f"  [Warning] Could not load {parquet_path}: {exc}")
            continue

        if df.empty:
            continue

        # -- detect selected-round channel columns once --
        # This replaces the archived r0c* assumption with a generalized round-based
        # pattern, allowing the same flatfielding logic to work for alternate rounds.
        if target_cols is None:
            target_cols = sorted(
                [c for c in df.columns if re.match(rf"^r{target_round}c\d+$", c)],
                key=lambda c: int(re.search(r"c(\d+)$", c).group(1)),
            )
            n_channels = len(target_cols)
            if n_channels == 0:
                print(
                    f"  [Warning] No r{target_round}c* columns found — aborting."
                )
                return {}

        # -- keep only needed columns, cast intensities to float32 --
        needed = ["x", "y"] + target_cols
        df = df[[c for c in needed if c in df.columns]]
        target_vals = df[target_cols].to_numpy(dtype=np.float32)  # (N, n_ch)

        # -- ON-source mask: channel with max signal (vectorized) --
        max_ch = target_vals.argmax(axis=1)  # (N,)

        # -- bin positions vectorially --
        xi = np.digitize(df["x"].to_numpy(), x_bin_edges) - 1
        yi = np.digitize(df["y"].to_numpy(), y_bin_edges) - 1
        valid_pos = (xi >= 0) & (xi < n_x) & (yi >= 0) & (yi < n_y)
        flat_bin = xi * n_y + yi  # flat bin index

        fov_matrix = np.full((n_channels, n_x, n_y), np.nan, dtype=np.float64)

        for ch_idx in range(n_channels):
            on_mask = (max_ch == ch_idx) & valid_pos
            n_on = on_mask.sum()
            if n_on == 0:
                continue

            # -- per-bin percentile via pandas groupby --
            pct = (
                pd.Series(target_vals[on_mask, ch_idx], index=flat_bin[on_mask])
                .groupby(level=0)
                .quantile(signal_percentile / 100.0)
            )
            xb, yb = np.divmod(pct.index.to_numpy(), n_y)
            fov_matrix[ch_idx, xb, yb] = pct.to_numpy()

        # -- step 2: normalise each channel by its bin sum, then collect --
        norm_matrix = np.full((n_channels, n_x, n_y), np.nan, dtype=np.float64)
        for ch_idx in range(n_channels):
            ch_mat = fov_matrix[ch_idx]
            ch_sum = np.nansum(ch_mat)
            if ch_sum > 0:
                norm_matrix[ch_idx] = ch_mat / ch_sum
        all_matrices.append(norm_matrix)

        fov_count += 1
        print(
            f"  [illumination grid] FOV {fov_row['FOV']} done  "
            f"({fov_count}/{n_total})"
        )

    if fov_count == 0:
        print("  [Warning] No valid FOVs processed — returning empty dict.")
        return {}

    # -- median across FOVs --
    x_bin_centers = (x_bin_edges[:-1] + x_bin_edges[1:]) / 2
    y_bin_centers = (y_bin_edges[:-1] + y_bin_edges[1:]) / 2

    stacked = np.stack(all_matrices, axis=0)  # shape (n_fovs, n_channels, n_x, n_y)
    result = {
        col: np.nanmedian(stacked[:, ch_idx, :, :], axis=0)
        for ch_idx, col in enumerate(target_cols)
    }
    result["x_bin_centers"] = x_bin_centers
    result["y_bin_centers"] = y_bin_centers

    print(
        f"  [illumination grid] Done — median over {fov_count} FOVs, "
        f"{n_channels} channels: {target_cols}"
    )
    return result


def get_illumination_center_value(channel_matrix):
    """
    Compute the mean illumination value over the quarter-center region of a
    flatness matrix, to be used as a normalisation factor.

    The quarter-center is defined as the central half of the matrix along each
    axis (rows [n//4 : 3n//4], cols [m//4 : 3m//4]), covering 25% of the bins.

    Parameters
    ----------
    channel_matrix : np.ndarray, shape (n_x_bins, n_y_bins)
        Single-channel illumination grid from calculate_target_fov_illumination_grid.

    Returns
    -------
    float
        Mean (ignoring NaN) of the quarter-center bins.
    """
    nx, ny = channel_matrix.shape
    x0, x1 = nx // 4, 3 * nx // 4
    y0, y1 = ny // 4, 3 * ny // 4
    return float(np.nanmedian(channel_matrix[x0:x1, y0:y1]))


# ------------------------------------------------------------------------
# -- Bleaching maps helper functions  --


def fit_bleach_profile(
    x_profile_mean,
    bleach_width=None,
    deg=3,
    fit_type="sigmoid",
    return_fit_info=False,
):
    """Fit the tail of x_profile_mean with a constrained curve.

    Parameters
    ----------
    x_profile_mean : 1-D array
    bleach_width   : int, number of points in the fitting region (default: len/4)
    deg            : polynomial degree — used only when fit_type='poly' (default: 3)
    fit_type       : 'sigmoid' (default) | 'poly'
        'poly'    — polynomial p(x) = 1 + c2·x² + … with p(0)=1 and p'(0)=0
        'sigmoid' — 1 - A·sigmoid(k·(x−x0)) with free parameters A, k, x0

    Returns
    -------
    x_profile_fit : 1-D array, same length as x_profile_mean.
        Values outside the fitting region are 1.0; values inside are the fitted curve.
    fit_info : dict, optional when return_fit_info=True.
        Contains keys: fit_type, bleach_width, converged, A, k, x0.
    """
    n = len(x_profile_mean)
    if bleach_width is None:
        bleach_width = n // 3

    # local coords: 0 = left edge of fitting region
    x_local = np.arange(bleach_width, dtype=float)
    y_data = x_profile_mean[-bleach_width:]

    x_profile_fit = np.ones(n)
    fit_info = {
        "fit_type": fit_type,
        "bleach_width": int(bleach_width),
        "converged": False,
        "A": np.nan,
        "k": np.nan,
        "x0": np.nan,
    }

    if fit_type == "poly":
        # p(x) = 1 + q(x), q(0) = 0, q'(0) = 0  →  no constant or linear term
        y_residual = y_data - 1.0
        V = np.column_stack([x_local**k for k in range(2, deg + 1)])
        coeffs, _, _, _ = np.linalg.lstsq(V, y_residual, rcond=None)
        x_profile_fit[-bleach_width:] = 1.0 + V @ coeffs

    elif fit_type == "sigmoid":
        from scipy.optimize import curve_fit

        def _model(x, A, k, x0):
            # 1 - A * sigmoid(k*(x - x0));  sigmoid(z) = 1 / (1 + exp(-z))
            # starts near 1 for x << x0, falls to 1-A for x >> x0
            return 1.0 - A / (1.0 + np.exp(-k * (x - x0)))

        A0 = max(1.0 - float(np.nanmin(y_data)), 1e-3)
        k0 = 6.0 / bleach_width
        x0_0 = bleach_width / 2.0
        try:
            popt, _ = curve_fit(
                _model,
                x_local,
                y_data,
                p0=[A0, k0, x0_0],
                bounds=([0.0, 0.0, 0.0], [1.0, np.inf, float(bleach_width)]),
                maxfev=10000,
            )
            x_profile_fit[-bleach_width:] = _model(x_local, *popt)
            fit_info["converged"] = True
            fit_info["A"] = float(popt[0])
            fit_info["k"] = float(popt[1])
            fit_info["x0"] = float(popt[2])
        except RuntimeError:
            pass  # fit did not converge — leave as ones

    if return_fit_info:
        return x_profile_fit, fit_info
    return x_profile_fit


def return_full_res_bleach_profile(
    x_profile_mean,
    x_locations,
    n_x,
    bleach_width=None,
    deg=3,
    fit_type="sigmoid",
    return_fit_info=False,
):
    """Fit a bleach profile using measured X locations and evaluate at full resolution.

    Parameters
    ----------
    x_profile_mean : 1-D array
        Measured bleach profile values.
    x_locations : 1-D array
        X location (in pixels) for each value in x_profile_mean.
    n_x : int
        Full-resolution X size in pixels. Output is evaluated on 1..n_x.
    bleach_width : int, optional
        Number of trailing points used for fitting (default: len(x_profile_mean)//4).
    deg : int
        Polynomial degree used only when fit_type='poly'.
    fit_type : str
        'sigmoid' (default) or 'poly'.
    return_fit_info : bool
        If True, also return fit diagnostics.

    Returns
    -------
    x_fullres_profile_fit : np.ndarray, shape (n_x,)
        Fitted profile evaluated on integer X positions 1..n_x.
    fit_info : dict, optional
        Returned only when return_fit_info=True.
    """
    x_profile_mean = np.asarray(x_profile_mean, dtype=float)
    x_locations = np.asarray(x_locations, dtype=float)

    if x_profile_mean.ndim != 1 or x_locations.ndim != 1:
        raise ValueError("x_profile_mean and x_locations must be 1-D arrays.")
    if len(x_profile_mean) != len(x_locations):
        raise ValueError("x_profile_mean and x_locations must have the same length.")
    if len(x_profile_mean) == 0:
        raise ValueError("x_profile_mean cannot be empty.")
    if n_x <= 0:
        raise ValueError("n_x must be a positive integer.")

    n = len(x_profile_mean)
    if bleach_width is None:
        bleach_width = n // 3
    bleach_width = int(bleach_width)
    if bleach_width <= 0 or bleach_width > n:
        raise ValueError("bleach_width must be in [1, len(x_profile_mean)].")

    # Use the last bleach_width samples as fitting region.
    y_data = x_profile_mean[-bleach_width:]
    x_fit_abs = x_locations[-bleach_width:]
    fit_start_x = float(np.nanmin(x_fit_abs))
    fit_end_x = float(np.nanmax(x_fit_abs))
    x_fit_local = x_fit_abs - fit_start_x

    x_fullres = np.arange(1, int(n_x) + 1, dtype=float)
    x_fullres_profile_fit = np.ones(int(n_x), dtype=float)

    fit_info = {
        "fit_type": fit_type,
        "bleach_width": int(bleach_width),
        "fit_start_x": fit_start_x,
        "fit_end_x": fit_end_x,
        "converged": False,
        "A": np.nan,
        "k": np.nan,
        "x0": np.nan,
    }

    fit_window_mask = (x_fullres >= fit_start_x) & (x_fullres <= fit_end_x)
    right_extrap_mask = x_fullres > fit_end_x
    x_eval_local_fit = x_fullres[fit_window_mask] - fit_start_x
    x_eval_local_extrap = x_fullres[right_extrap_mask] - fit_start_x

    if fit_type == "poly":
        # p(x) = 1 + q(x), q(0) = 0, q'(0) = 0 -> no constant or linear term
        y_residual = y_data - 1.0
        V = np.column_stack([x_fit_local**k_pow for k_pow in range(2, deg + 1)])
        coeffs, _, _, _ = np.linalg.lstsq(V, y_residual, rcond=None)
        V_eval_fit = np.column_stack(
            [x_eval_local_fit**k_pow for k_pow in range(2, deg + 1)]
        )
        x_fullres_profile_fit[fit_window_mask] = 1.0 + V_eval_fit @ coeffs
        if np.any(right_extrap_mask):
            V_eval_extrap = np.column_stack(
                [x_eval_local_extrap**k_pow for k_pow in range(2, deg + 1)]
            )
            x_fullres_profile_fit[right_extrap_mask] = 1.0 + V_eval_extrap @ coeffs
        fit_info["converged"] = True

    elif fit_type == "sigmoid":
        from scipy.optimize import curve_fit

        def _model(x, A, k, x0):
            return 1.0 - A / (1.0 + np.exp(-k * (x - x0)))

        A0 = max(1.0 - float(np.nanmin(y_data)), 1e-3)
        local_span = max(float(np.nanmax(x_fit_local)), 1.0)
        k0 = 6.0 / local_span
        x0_0 = local_span / 2.0
        try:
            popt, _ = curve_fit(
                _model,
                x_fit_local,
                y_data,
                p0=[A0, k0, x0_0],
                bounds=([0.0, 0.0, 0.0], [1.0, np.inf, local_span]),
                maxfev=10000,
            )
            x_fullres_profile_fit[fit_window_mask] = _model(x_eval_local_fit, *popt)
            if np.any(right_extrap_mask):
                x_fullres_profile_fit[right_extrap_mask] = _model(
                    x_eval_local_extrap, *popt
                )
            fit_info["converged"] = True
            fit_info["A"] = float(popt[0])
            fit_info["k"] = float(popt[1])
            fit_info["x0"] = float(popt[2])
        except RuntimeError:
            pass  # fit did not converge — keep defaults
    else:
        raise ValueError("fit_type must be either 'sigmoid' or 'poly'.")

    if return_fit_info:
        return x_fullres_profile_fit, fit_info
    return x_fullres_profile_fit


def _make_side_bleach_map(x_profile, n_x, n_y, side="left"):
    """Bleaching map from side (X-axis) illumination falloff.
    side='right' flips the profile to mirror the right-to-left entry direction.
    """
    bmap = np.ones((n_x, n_y))
    prof = x_profile[::-1] if side == "right" else x_profile
    bmap *= prof[:, np.newaxis]
    return bmap


def _make_top_bleach_map(y_profile, n_x, n_y):
    """Bleaching map from top (Y-axis) illumination falloff. Y-axis is reversed."""
    bmap = np.ones((n_x, n_y))
    bmap *= y_profile[np.newaxis, :]
    return bmap[:, ::-1]


def _make_corner_bleach_map(x_profile, n_x, n_y, side="right"):
    """Corner bleaching map with one corner submatrix symmetrised.

    side='right' : compute side map with side='right', then symmetrize the
                   LEFT  n_y×n_y submatrix (rows 0..n_y-1), keeping the lower
                   triangle (x_idx > y_idx) and filling the upper from it.
    side='left'  : compute side map with side='left', then symmetrize the
                   RIGHT n_y×n_y submatrix (rows n_x-n_y..n_x-1), same rule.
    side='both'  : multiply the 'right' and 'left' corner maps.
    """
    if side == "left":
        return _make_corner_bleach_map(x_profile, n_x, n_y, side="right")[::-1, :]
    if side == "both":
        return _make_corner_bleach_map(
            x_profile, n_x, n_y, side="right"
        ) * _make_corner_bleach_map(x_profile, n_x, n_y, side="left")

    # side == "right"
    bmap = _make_side_bleach_map(x_profile, n_x, n_y, side="right")
    rows, cols = np.triu_indices(n_y, k=1)  # upper triangle: row < col
    sub = bmap[:n_y, :].copy()
    sub[rows, cols] = sub[cols, rows]  # copy lower triangle → upper
    bmap[:n_y, :] = sub
    return bmap


def _make_bleaching_map(
    x_profile,
    y_profile,
    n_x,
    n_y,
    apply_side=None,
    apply_top=False,
    apply_corner="both",
):
    """Combined bleaching map.
    apply_side   : None | 'left' | 'right'         — side (X) bleaching
    apply_top    : bool                             — top (Y) bleaching (requires y_profile)
    apply_corner : None | 'left' | 'right' | 'both'— corner bleaching
    """
    bmap = np.ones((n_x, n_y))
    if apply_side is not None:
        bmap *= _make_side_bleach_map(x_profile, n_x, n_y, side=apply_side)
    if apply_top:
        bmap *= _make_top_bleach_map(y_profile, n_x, n_y)
    if apply_corner is not None:
        bmap *= _make_corner_bleach_map(x_profile, n_x, n_y, side=apply_corner)
    return bmap


# ------------------------------------------------------------------------
# -- process flatfield for a single well experiment folder (saving csv matrices)  --


def process_experiment_flatfield(
    illumination_grid_left,
    illumination_grid_right,
    output_folder,
    experiment_name_header,
    target_round=0,
    save_maps=True,
    overlap_bins=5,
    poly_degree=4,
):
    """Compute and save flatfield maps for shared channels in the selected round."""
    from numpy.polynomial.polynomial import polyvander2d, polyval2d

    target_round = int(target_round)

    x_centers = illumination_grid_left["x_bin_centers"]
    y_centers = illumination_grid_left["y_bin_centers"]

    channel_pattern = re.compile(rf"^r{target_round}c\d+$")
    channel_keys = sorted(
        channel
        for channel in illumination_grid_left
        if (
            channel in illumination_grid_right
            and channel_pattern.match(channel)
        )
    )

    if not channel_keys:
        raise ValueError(
            f"No shared channels matching the r{target_round}c<index> pattern were found."
        )

    # Grid of bin centres in original pixel coordinates
    X_grid, Y_grid = np.meshgrid(x_centers, y_centers, indexing="ij")

    # Normalise coordinates to [-1, 1] to avoid Vandermonde ill-conditioning
    x_sc_min, x_sc_max = x_centers[0], x_centers[-1]
    y_sc_min, y_sc_max = y_centers[0], y_centers[-1]
    X_grid_norm = 2 * (X_grid - x_sc_min) / (x_sc_max - x_sc_min) - 1
    Y_grid_norm = 2 * (Y_grid - y_sc_min) / (y_sc_max - y_sc_min) - 1
    X_flat_norm = X_grid_norm.ravel()
    Y_flat_norm = Y_grid_norm.ravel()

    if save_maps:
        map_save_dir = Path(output_folder)
        map_save_dir.mkdir(parents=True, exist_ok=True)

        def _save_map_csv(map_array, file_name):
            # Rows follow x-bin centres, columns follow y-bin centres.
            map_df = pd.DataFrame(map_array, index=x_centers, columns=y_centers)
            map_df.index.name = "x_center_px"
            map_df.columns.name = "y_center_px"
            map_df.to_csv(map_save_dir / file_name)

        def _save_profile_fit_csv(profile_df, fit_info, file_name):
            profile_out = profile_df.copy()
            profile_out["fit_type"] = fit_info.get("fit_type")
            profile_out["bleach_width"] = fit_info.get("bleach_width")
            profile_out["fit_converged"] = fit_info.get("converged")
            profile_out["sigmoid_A"] = fit_info.get("A")
            profile_out["sigmoid_k"] = fit_info.get("k")
            profile_out["sigmoid_x0"] = fit_info.get("x0")
            profile_out.to_csv(map_save_dir / file_name, index=False)

        for plot_channel in channel_keys:
            z_matrix_left = illumination_grid_left[plot_channel]
            z_matrix_right = illumination_grid_right[plot_channel]

            # Element-wise max and ratio-to-max maps.
            z_max = np.fmax(z_matrix_left, z_matrix_right)
            with np.errstate(invalid="ignore", divide="ignore"):
                z_left_ratio = np.where(z_max > 0, z_matrix_left / z_max, np.nan)
                z_right_ratio = np.where(z_max > 0, z_matrix_right / z_max, np.nan)

            # Build 1D bleaching profile from left/right ratio maps.
            n_x_bins, n_y_bins = z_left_ratio.shape
            if overlap_bins > 0 and n_y_bins > overlap_bins:
                z_left_ratio_for_profile = z_left_ratio[:, :-overlap_bins]
                z_right_ratio_for_profile = z_right_ratio[:, :-overlap_bins]
            else:
                z_left_ratio_for_profile = z_left_ratio
                z_right_ratio_for_profile = z_right_ratio

            x_profile_left = np.nanmedian(z_left_ratio_for_profile, axis=1)
            x_profile_right = np.nanmedian(z_right_ratio_for_profile, axis=1)
            x_profile_right_rev = x_profile_right[::-1]
            x_profile_mean = np.nanmedian(
                np.vstack([x_profile_left, x_profile_right_rev]), axis=0
            )
            x_profile_fit, profile_fit_info = fit_bleach_profile(
                x_profile_mean,
                bleach_width=None,
                deg=3,
                fit_type="sigmoid",
                return_fit_info=True,
            )
            y_profile_fit = x_profile_fit[-n_y_bins:]

            bleach_map_left = _make_bleaching_map(
                x_profile_fit,
                y_profile_fit,
                n_x_bins,
                n_y_bins,
                apply_side="left",
                apply_top=True,
                apply_corner="both",
            )
            bleach_map_right = _make_bleaching_map(
                x_profile_fit,
                y_profile_fit,
                n_x_bins,
                n_y_bins,
                apply_side="right",
                apply_top=True,
                apply_corner="both",
            )

            z_left_norm = z_matrix_left / get_illumination_center_value(z_matrix_left)
            z_right_norm = z_matrix_right / get_illumination_center_value(
                z_matrix_right
            )

            with np.errstate(invalid="ignore", divide="ignore"):
                z_left_corrected = np.where(
                    bleach_map_left > 0, z_left_norm / bleach_map_left, np.nan
                )
                z_right_corrected = np.where(
                    bleach_map_right > 0, z_right_norm / bleach_map_right, np.nan
                )

            z_corr_mean = np.nanmean(
                np.stack([z_left_corrected, z_right_corrected], axis=0), axis=0
            )

            # 2D polynomial fit of the corrected mean map.
            Z_flat = z_corr_mean.ravel()
            mask = ~np.isnan(Z_flat)
            if not np.any(mask):
                print(
                    f"[Save maps] {plot_channel}: all values are NaN, skipping channel."
                )
                continue

            X_fit = X_flat_norm[mask]
            Y_fit = Y_flat_norm[mask]
            Z_fit = Z_flat[mask]

            mean_Z = np.mean(Z_fit)
            std_Z = np.std(Z_fit)
            if std_Z > 0:
                inlier_mask = (Z_fit > mean_Z - 3 * std_Z) & (
                    Z_fit < mean_Z + 3 * std_Z
                )
                X_fit = X_fit[inlier_mask]
                Y_fit = Y_fit[inlier_mask]
                Z_fit = Z_fit[inlier_mask]

            V = polyvander2d(X_fit, Y_fit, [poly_degree, poly_degree]).reshape(
                -1, (poly_degree + 1) ** 2
            )
            coeffs, *_ = np.linalg.lstsq(V, Z_fit, rcond=None)
            z_corr_mean_fit = polyval2d(
                X_grid_norm,
                Y_grid_norm,
                coeffs.reshape((poly_degree + 1, poly_degree + 1)),
            )

            file_prefix = f"{experiment_name_header}_{plot_channel}"
            profile_fit_df = pd.DataFrame(
                {
                    "x_center_px": x_centers,
                    "x_profile_left": x_profile_left,
                    "x_profile_right": x_profile_right,
                    "x_profile_mean": x_profile_mean,
                    "x_profile_fit": x_profile_fit,
                }
            )

            _save_map_csv(bleach_map_left, f"{file_prefix}_bleach_map_left.csv")
            _save_map_csv(bleach_map_right, f"{file_prefix}_bleach_map_right.csv")
            _save_map_csv(z_corr_mean, f"{file_prefix}_z_corr_mean.csv")
            _save_map_csv(z_corr_mean_fit, f"{file_prefix}_z_corr_mean_fit.csv")
            _save_profile_fit_csv(
                profile_fit_df,
                profile_fit_info,
                f"{file_prefix}_bleaching_profile_fit.csv",
            )

            print(f"[Save maps] Saved maps for {plot_channel} to: {map_save_dir}")

    return channel_keys
