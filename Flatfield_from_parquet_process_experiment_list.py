from pathlib import Path
from collections import defaultdict
import os
import re
import pandas as pd
import pyarrow.parquet as pq

from signalReportFromParquet_lib import (
    visualize_FOV_field_layout,
)

from ipa_io_interface_lib import (
    find_well_folders,
    create_fov_files_df,
)

from flatfielding_report_lib import (
    find_fov_ranges_by_row,
    calculate_target_fov_illumination_grid,
    get_illumination_center_value,
    process_experiment_flatfield,
)

# ------------------------------------------------------------------------------------------
# -- user input --
# -------------------------------------------------------------------------------------------

# -- INPUT:: output folder for flatfield & Bleaching output files.  --
OUTPUT_FOLDER = r"Z:\Kayla_Troutman\Photobleaching_Quant_20260731"

# -- INPUT::  experiment list -- list of experiment folders to process.
experiment_list = [
    # -- multi-run example : Alpha 2 mixing impact --
    # r"Y:\V4_Data\Alpha2\P121003131809_noAntifade\Run01\A1",
    # r"Y:\V4_Data\Alpha2\P121003131809_FTantifade_Fresh\Run01\A1",
    # -----------------------------------------------
    r"W:\V4\061826_1K-500_1NT\P126069011918_Run01_1k_Coronal_7Rounds",
]

# -- INPUT:: experiment_header is added as file name header for all the files saved.
experiment_name_header_list = [
    # -- multi-run example : Alpha 2 mixing impact --
    # f"PYXA_Alpha2_20260608_Bleaching_P121003131809_noAntifade_",
    # f"PYXA_Alpha2_20260610_Bleaching_P121003131809_FTantifade_Fresh_",
    # ------------------------------------------------
    f"P126069011918_Run01_1k_Coronal_7Rounds_",
]

# -- optional INPUT:: set to None to process all detected rounds, or provide
# -- a list of round numbers to process only selected rounds.
# -- example: [1, 3, 5]
SELECT_ROUNDS = None

# -- Minimum number of usable FOVs required in a well (combined across regions)
# -- to run flatfield processing. Wells below this threshold will be skipped.
# -- Recommended to set this to at least 200 for reliable flatfield generation.
MIN_USEABLE_FOVS_PER_WELL = 200

# -- conversion to photo-e:
# -- WARNING :: the following assumes that what is contained in the parquet files is :
# - Signal is expressed in counts and background & bias subtracted
# - background is expressed in counts and INCLUDES THE BIAS
# if parquet files are changed to photo-e or if background is bias subtracted, the following
# need to be adapted accordingly by changing the bias/gain values given as arguments
CONVERT_TO_PHOTOE = True

OFFSET1 = 48.0  # camera offset , in DN .Offset Value used by Kyle in BG estimation algorithm
GAIN1 = 1.9  # photo e-/DN, 488/555/640
OFFSET2 = 100.0  # camera offset 750 channel, in DN, Offset Value used by Kyle in BG estimation algorithm
GAIN2 = 0.33  # photo e-/DN, 750 channel

# ------------------------------------------------------------------------------------------
# -- DO NOT EDIT AFTER THIS --
# -------------------------------------------------------------------------------------------



def _experiment_output_folder_name(experiment_name_header):
    # Create a safe folder name by stripping whitespace and replacing invalid characters
    folder_name = str(experiment_name_header).strip().rstrip("_")
    if not folder_name:
        folder_name = "experiment"
    return re.sub(r'[<>:"/\\|?*]', "_", folder_name)


def _iter_output_region_roots(well_folder):
    # This function returns a list of tuples containing (analysis_group_name, region_name, region_dir).
    # The analysis_group_name is the name of the subfolder under "Pipeline" (if it exists),
    # and the region_name is the name of the subfolder under the analysis group (if it exists).
    # If there are no "Pipeline" folders, it returns a single tuple with (None, None, well_folder).


    pipeline_roots = []
    for child in well_folder.iterdir():
        if child.is_dir() and child.name.lower() == "pipeline":
            pipeline_roots.append(child)

    if pipeline_roots:
        region_specs = []
        for pipeline_root in sorted(set(pipeline_roots), key=lambda p: str(p)):
            for entry in sorted(pipeline_root.iterdir()):
                if not entry.is_dir():
                    continue
                child_regions = [p for p in entry.iterdir() if p.is_dir()]
                if child_regions:
                    for region_dir in sorted(child_regions, key=lambda p: p.name):
                        region_specs.append((entry.name, region_dir.name, region_dir))
                else:
                    region_specs.append((entry.name, None, entry))
        if region_specs:
            return region_specs

    return [(None, None, well_folder)]


def _cat_amp_round_alignment_report(df_fov_files):
    """Build a per-well CAT/AMP round consistency report.

    Returns
    -------
    tuple[bool, list[str], list[int], list[int], dict[int, int]]
        (is_valid, report_lines, detected_logical_rounds, detected_file_rounds,
         file_round_to_logical_round)
    """
    parquet_paths = sorted(
        {
            str(Path(p))
            for p in df_fov_files.get("parquet_path", pd.Series(dtype=object)).dropna().tolist()
            if str(p).strip()
        }
    )

    # Standard fast-path behavior: validate round pairing from one representative
    # CAT file per well instead of scanning every CAT file.
    if parquet_paths:
        parquet_paths = [parquet_paths[0]]

    detected_logical_rounds = sorted(
        {
            int(round_num)
            for rounds_list in df_fov_files.get("rounds_available", pd.Series(dtype=object)).dropna()
            for round_num in rounds_list
            if round_num is not None
        }
    )
    detected_file_rounds = []
    file_round_to_logical_round = {}

    report_lines = []
    issues = []

    if not parquet_paths:
        issues.append("No CAT parquet files detected for this well.")
        report_lines.append("Detected logical rounds (from FOV metadata): []")
        report_lines.append("Detected file/folder rounds: []")
        report_lines.append("File->logical round map: {}")
        report_lines.append("CAT round counts: []")
        report_lines.append("AMP filename rounds: []")
        report_lines.append("Round pairing check: FAILED")
        report_lines.extend([f"Issue: {msg}" for msg in issues])
        return False, report_lines, detected_logical_rounds, detected_file_rounds, file_round_to_logical_round

    cat_round_counts = set()
    amp_file_round_tokens_union = set()

    # Build a directory-level AMP index once so we avoid an expensive glob call
    # for every single CAT file in large wells.
    amp_index = defaultdict(set)
    amp_name_pattern = re.compile(
        r"^AMP(?P<id>[^_]+)_RND(?P<round>\d+)_(?P<suffix>.+)\.parquet$",
        flags=re.IGNORECASE,
    )
    cat_dirs = sorted({str(Path(p).parent) for p in parquet_paths})
    for cat_dir in cat_dirs:
        try:
            with os.scandir(cat_dir) as entries:
                for entry in entries:
                    if not entry.is_file():
                        continue
                    match = amp_name_pattern.match(entry.name)
                    if match is None:
                        continue
                    id_part = match.group("id")
                    round_token = int(match.group("round"))
                    suffix = match.group("suffix")
                    amp_index[(cat_dir, id_part, suffix)].add(round_token)
        except Exception as exc:
            issues.append(f"Could not scan AMP files in {cat_dir}: {exc}")

    for cat_path_str in parquet_paths:
        cat_path = Path(cat_path_str)
        try:
            meta = pq.read_metadata(cat_path).metadata or {}
            rounds_raw = meta.get(b"Rounds")
            cat_rounds = int(rounds_raw.decode()) if rounds_raw is not None else None
        except Exception as exc:
            issues.append(f"Could not read CAT metadata for {cat_path}: {exc}")
            continue

        if cat_rounds is None or cat_rounds <= 0:
            issues.append(f"Invalid CAT rounds metadata for {cat_path}: {cat_rounds}")
            continue

        cat_round_counts.add(cat_rounds)

        stem = cat_path.stem
        first_underscore = stem.find("_")
        if first_underscore == -1:
            issues.append(f"Unexpected CAT filename format: {cat_path.name}")
            continue

        id_part = (
            stem[3:first_underscore] if stem.startswith("CAT") else stem[:first_underscore]
        )
        suffix = stem[first_underscore + 1 :]
        amp_file_rounds = sorted(
            amp_index.get((str(cat_path.parent), id_part, suffix), set())
        )
        amp_file_round_tokens_union.update(amp_file_rounds)

        expected = cat_rounds
        expected_1_based = list(range(1, expected + 1))
        expected_0_based = list(range(0, expected))

        pairing_ok = False
        local_map = {}
        if amp_file_rounds == expected_1_based:
            pairing_ok = True
            local_map = {file_round: file_round for file_round in amp_file_rounds}
        elif amp_file_rounds == expected_0_based:
            pairing_ok = True
            local_map = {file_round: file_round + 1 for file_round in amp_file_rounds}
        elif (
            len(amp_file_rounds) == expected
            and amp_file_rounds[-1] - amp_file_rounds[0] + 1 == expected
        ):
            pairing_ok = True
            shift = amp_file_rounds[0] - 1
            local_map = {file_round: file_round - shift for file_round in amp_file_rounds}

        if not pairing_ok:
            issues.append(
                f"CAT/AMP round mismatch for {cat_path.name}: "
                f"CAT rounds={cat_rounds}, AMP rounds={amp_file_rounds}"
            )
        else:
            for file_round, logical_round in local_map.items():
                existing = file_round_to_logical_round.get(file_round)
                if existing is None:
                    file_round_to_logical_round[file_round] = logical_round
                elif existing != logical_round:
                    issues.append(
                        f"Conflicting file->logical round mapping for file round {file_round}: "
                        f"{existing} vs {logical_round}"
                    )

    cat_round_counts_sorted = sorted(cat_round_counts)
    amp_file_rounds_sorted = sorted(amp_file_round_tokens_union)
    detected_file_rounds = amp_file_rounds_sorted

    if len(cat_round_counts_sorted) > 1:
        issues.append(
            f"Inconsistent CAT round counts across FOVs: {cat_round_counts_sorted}"
        )

    report_lines.append(
        f"Round validation scope: single CAT sample ({Path(parquet_paths[0]).name})"
    )
    report_lines.append(
        f"Detected logical rounds (from FOV metadata): {detected_logical_rounds}"
    )
    report_lines.append(f"Detected file/folder rounds: {detected_file_rounds}")
    report_lines.append(
        "File->logical round map: "
        + str({k: file_round_to_logical_round[k] for k in sorted(file_round_to_logical_round)})
    )
    report_lines.append(f"CAT round counts: {cat_round_counts_sorted}")
    report_lines.append(f"AMP filename rounds: {amp_file_rounds_sorted}")

    is_valid = len(issues) == 0
    report_lines.append(
        "Round pairing check: PASSED" if is_valid else "Round pairing check: FAILED"
    )
    report_lines.extend([f"Issue: {msg}" for msg in issues])
    return is_valid, report_lines, detected_logical_rounds, detected_file_rounds, file_round_to_logical_round


# confirm that the experiment list and header list have the same length
if len(experiment_list) != len(experiment_name_header_list):
    raise ValueError(
        "experiment_list and experiment_name_header_list must have the same length."
    )


# ----------------------------------------------------------------------------------------------
# -- iterating over all well folders found --
# ----------------------------------------------------------------------------------------------

total_experiments = len(experiment_list)

for experiment_index in range(total_experiments):
    try:
        # -- single well folder and name header --
        experiment_folder = experiment_list[experiment_index]
        experiment_name_header = experiment_name_header_list[experiment_index]

        # -- print experiment info --
        print("\n" + "=" * 80)
        print(f" EXPERIMENT [{experiment_index + 1}/{total_experiments}]: {experiment_name_header}")
        print(f" Path: {experiment_folder}")
        print("=" * 80)

        # -- create output folder for this experiment --
        experiment_output_folder = (
            Path(OUTPUT_FOLDER)
            / _experiment_output_folder_name(experiment_name_header)
        )
        experiment_output_folder.mkdir(parents=True, exist_ok=True)

        # -- find all well folders in the experiment folder --
        all_well_folders = find_well_folders(experiment_folder)
        total_wells = len(all_well_folders)
        print(f"[INFO] Discovered {total_wells} well(s) in experiment folder.")

        for well_index in range(total_wells):
            well_folder = all_well_folders["well_folder"].iloc[well_index]
            well_name = well_folder.name

            # -- create output folder for this well --
            OUTPUT_FOLDER_WELL = experiment_output_folder / f"Well_{well_name}"
            OUTPUT_FOLDER_WELL.mkdir(parents=True, exist_ok=True)

            # -- print well info --
            print("\n" + "-" * 70)
            print(f" Processing Well [{well_index + 1}/{total_wells}]: {well_name}")
            print(f" Well Folder: {well_folder}")
            print("-" * 70)

            try:
                # 1. Discover sub-regions
                well_region_roots = _iter_output_region_roots(well_folder)
                total_regions = len(well_region_roots)
                print(f"  [INFO] Found {total_regions} region/analysis group folder(s).")

                all_region_fov_dfs = []
                all_target_left_dfs = []
                all_target_right_dfs = []

                # 2. Iterate each region independently to isolate FOV parsing
                for region_idx, (analysis_group_name, region_name, region_dir) in enumerate(well_region_roots, start=1):
                    region_label = f"{analysis_group_name or 'Root'}/{region_name or 'Default'}"
                    print(f"\n  --> Scanning Sub-region [{region_idx}/{total_regions}]: {region_label}")
                    print(f"      Path: {region_dir}")

                    df_region_fovs = create_fov_files_df(region_dir, check_for_vmf=True).copy()
                    print(f"      Parsed {len(df_region_fovs)} FOV records from directory.")

                    # Assign a unique FOV_LAYOUT_ID purely for layout visualizations
                    unique_prefix = f"R{region_idx}_"
                    df_region_fovs["FOV_LAYOUT_ID"] = unique_prefix + df_region_fovs["FOV"].astype(str)

                    # Parse left target FOVs for THIS region
                    fov_group_left = find_fov_ranges_by_row(
                        df_region_fovs, motion_direction="left", edge_buffer=2
                    )
                    target_nums_left = set(
                        fov_num for start, end in fov_group_left for fov_num in range(start, end + 1)
                    )
                    df_left = df_region_fovs[df_region_fovs["FOV"].isin(target_nums_left)].copy()

                    # Parse right target FOVs for THIS region
                    fov_group_right = find_fov_ranges_by_row(
                        df_region_fovs, motion_direction="right", edge_buffer=2
                    )
                    target_nums_right = set(
                        fov_num for start, end in fov_group_right for fov_num in range(start, end + 1)
                    )
                    df_right = df_region_fovs[df_region_fovs["FOV"].isin(target_nums_right)].copy()

                    all_region_fov_dfs.append(df_region_fovs)
                    all_target_left_dfs.append(df_left)
                    all_target_right_dfs.append(df_right)

                    print(f"      Selected FOVs -> Left Scan: {len(df_left)} | Right Scan: {len(df_right)}")

                # 3. Concatenate all regions into combined well-level DataFrames
                print("\n  [INFO] Merging target FOVs across all sub-regions...")
                df_fov_files = pd.concat(all_region_fov_dfs, ignore_index=True)
                df_target_fovs_left = pd.concat(all_target_left_dfs, ignore_index=True)
                df_target_fovs_right = pd.concat(all_target_right_dfs, ignore_index=True)

                total_useable_left = len(df_target_fovs_left)
                total_useable_right = len(df_target_fovs_right)
                total_useable_fovs = total_useable_left + total_useable_right
                print(f"  [SUMMARY] Combined Target FOVs -> Total Left: {total_useable_left} | Total Right: {total_useable_right}")

                readme_path = OUTPUT_FOLDER_WELL / "readme.txt"

                print(f"\n  [INFO] Validating round pairing and consistency across FOVs for {well_name}...")
                # Validate round pairing before any heavy per-round processing.
                (
                    rounds_ok,
                    round_report_lines,
                    detected_logical_rounds,
                    detected_file_rounds,
                    file_round_to_logical_round,
                ) = _cat_amp_round_alignment_report(df_fov_files)
                round_report_block = "Round validation summary:\n" + "\n".join(round_report_lines) + "\n"
                for line in round_report_lines:
                    print(f"  [ROUND CHECK] {line}")
                if not rounds_ok:
                    warning_msg = (
                        "Round pairing validation failed for this well. "
                        "Skipping flatfield generation."
                    )
                    print(f"  [WARNING] {warning_msg}")
                    readme_text = (
                        "Flatfield processing was skipped for this well.\n\n"
                        f"Well: {well_name}\n"
                        f"Reason: {warning_msg}\n\n"
                        + round_report_block
                    )
                    readme_path.write_text(readme_text, encoding="utf-8")
                    continue

                # Check minimum FOV threshold
                if total_useable_fovs < MIN_USEABLE_FOVS_PER_WELL:
                    warning_msg = (
                        f"Well {well_name} has fewer than minimum required useable FOVs "
                        f"({MIN_USEABLE_FOVS_PER_WELL}). "
                        f"Detected Left={total_useable_left}, Right={total_useable_right}, "
                        f"Total={total_useable_fovs}. "
                        "Skipping flatfield generation for this well."
                    )
                    print(f"  [WARNING] {warning_msg}")

                    readme_text = (
                        "Flatfield processing was skipped for this well.\n\n"
                        f"Well: {well_name}\n"
                        f"Minimum required usable FOVs: {MIN_USEABLE_FOVS_PER_WELL}\n"
                        f"Detected Left={total_useable_left}, Right={total_useable_right}, Total={total_useable_fovs}\n\n"
                        f"Reason: {warning_msg}\n\n"
                        + round_report_block
                    )
                    readme_path.write_text(readme_text, encoding="utf-8")
                    print(f"  [INFO] Wrote skip reason to: {readme_path}")
                    continue

                readme_text = (
                    "Flatfield processing threshold check passed for this well.\n\n"
                    f"Well: {well_name}\n"
                    f"Minimum required usable FOVs: {MIN_USEABLE_FOVS_PER_WELL}\n"
                    f"Detected Left={total_useable_left}, Right={total_useable_right}, Total={total_useable_fovs}\n\n"
                    + round_report_block
                )
                readme_path.write_text(readme_text, encoding="utf-8")
                print(f"  [INFO] Wrote threshold summary to: {readme_path}")

                # 4. Generate combined layout images showing ALL regions together (safely using FOV_LAYOUT_ID)
                SAVE_FOV_LAYOUT = True # set to False to skip this figure
                if SAVE_FOV_LAYOUT:
                    print(f"  [INFO] Generating unified well-level FOV layout figures for all regions in Well {well_name}...")
                    df_layout_all = df_fov_files.copy()
                    df_layout_all["FOV"] = df_layout_all["FOV_LAYOUT_ID"]

                    fig_layout_left = visualize_FOV_field_layout(
                        df_layout_all,
                        HIGHLIGHT_FOVS=df_target_fovs_left["FOV_LAYOUT_ID"].tolist(),
                        COLOR_FIELD=None,
                        COLOR_MAP="viridis",
                        well_name=well_name,
                        px_size_um=0.115,
                    )
                    fig_layout_right = visualize_FOV_field_layout(
                        df_layout_all,
                        HIGHLIGHT_FOVS=df_target_fovs_right["FOV_LAYOUT_ID"].tolist(),
                        COLOR_FIELD=None,
                        COLOR_MAP="viridis",
                        well_name=well_name,
                        px_size_um=0.115,
                    )

                    fig_layout_left.savefig(
                        OUTPUT_FOLDER_WELL / f"{experiment_name_header}_Well{well_name}_FOV_layout_left.png"
                    )
                    fig_layout_right.savefig(
                        OUTPUT_FOLDER_WELL / f"{experiment_name_header}_Well{well_name}_FOV_layout_right.png"
                    )
                    print("  [SUCCESS] Saved unified layout figures to well folder.")

                # 5. Detect available rounds across combined data
                if detected_file_rounds:
                    rounds_in_target_fovs = detected_file_rounds
                elif "round" in df_fov_files.columns:
                    rounds_in_target_fovs = sorted(df_fov_files["round"].dropna().astype(int).unique().tolist())
                else:
                    rounds_in_target_fovs = []

                print(f"  [INFO] Detected file/folder rounds in well: {rounds_in_target_fovs}")

                if SELECT_ROUNDS is None:
                    rounds_to_process = rounds_in_target_fovs
                else:
                    selected_rounds = sorted({int(r) for r in SELECT_ROUNDS})
                    rounds_to_process = [r for r in rounds_in_target_fovs if r in selected_rounds]
                    skipped = sorted(set(selected_rounds) - set(rounds_in_target_fovs))
                    if skipped:
                        print(f"  [WARNING] Selected rounds not found in dataset and skipped: {skipped}")

                if not rounds_to_process:
                    print("  [WARNING] No valid file/folder rounds selected for this well. Skipping.")
                    continue

                missing_mapping = [r for r in rounds_to_process if r not in file_round_to_logical_round]
                if missing_mapping:
                    print(
                        "  [WARNING] Missing file->logical mapping for selected rounds "
                        f"{missing_mapping}. Skipping these rounds."
                    )
                    rounds_to_process = [r for r in rounds_to_process if r in file_round_to_logical_round]

                if not rounds_to_process:
                    print("  [WARNING] Selected rounds had no valid file->logical mapping. Skipping well.")
                    continue

                print(f"  [INFO] Target file/folder rounds selected for processing: {rounds_to_process}")

                # 6. Process flatfields once per round using combined FOV tables (retaining raw numeric FOVs)
                FOV_X_WIDTH = 3103
                FOV_Y_WIDTH = 2083
                total_rounds = len(rounds_to_process)

                for rnd_idx, TARGET_ROUND_FILE in enumerate(rounds_to_process, start=1):
                    ROUND_FOLDER_NAME = TARGET_ROUND_FILE
                    TARGET_ROUND_LOGICAL = int(file_round_to_logical_round[TARGET_ROUND_FILE])
                    TARGET_ROUND_IDX = TARGET_ROUND_LOGICAL - 1

                    print(
                        f"\n  ---> Processing Round [{rnd_idx}/{total_rounds}]: "
                        f"Round_{ROUND_FOLDER_NAME} (logical round: {TARGET_ROUND_LOGICAL}, 0-index: {TARGET_ROUND_IDX})"
                    )

                    OUTPUT_FOLDER_ROUND = OUTPUT_FOLDER_WELL / f"Round_{ROUND_FOLDER_NAME}"
                    OUTPUT_FOLDER_ROUND.mkdir(parents=True, exist_ok=True)

                    print("       Calculating left-scan illumination grid...")
                    illumination_grid_left = calculate_target_fov_illumination_grid(
                        df_target_fovs_left,
                        x_width=FOV_X_WIDTH,
                        y_width=FOV_Y_WIDTH,
                        target_round=TARGET_ROUND_IDX,
                        bin_step=100,
                        signal_percentile=85,
                        convert_to_photoe=CONVERT_TO_PHOTOE,
                        bias1=OFFSET1, gain1=GAIN1, bias2=OFFSET2, gain2=GAIN2,
                    )

                    print("       Calculating right-scan illumination grid...")
                    illumination_grid_right = calculate_target_fov_illumination_grid(
                        df_target_fovs_right,
                        x_width=FOV_X_WIDTH,
                        y_width=FOV_Y_WIDTH,
                        target_round=TARGET_ROUND_IDX,
                        bin_step=100,
                        signal_percentile=85,
                        convert_to_photoe=CONVERT_TO_PHOTOE,
                        bias1=OFFSET1, gain1=GAIN1, bias2=OFFSET2, gain2=GAIN2,
                    )

                    # illumination_grid is a dict:
                    #   keys  : 'r0c0', 'r0c1', ... (one per channel) + 'x_bin_centers', 'y_bin_centers'
                    #   values: np.ndarray shape (n_x_bins, n_y_bins) — mean normalised flatness matrix

                    # -- normalize illumination to quarter-center mean for each channel --
                    print("       Normalizing grids to center intensity...")
                    for channel in illumination_grid_left:
                        if channel.startswith("r"):
                            illumination_grid_left[channel] /= get_illumination_center_value(illumination_grid_left[channel])

                    for channel in illumination_grid_right:
                        if channel.startswith("r"):
                            illumination_grid_right[channel] /= get_illumination_center_value(illumination_grid_right[channel])

                    print("       Fitting polynomial flatfield surfaces & saving output maps...")
                    process_experiment_flatfield(
                        illumination_grid_left=illumination_grid_left,
                        illumination_grid_right=illumination_grid_right,
                        output_folder=OUTPUT_FOLDER_ROUND,
                        experiment_name_header=f"{experiment_name_header}_Well{well_name}_",
                        target_round=TARGET_ROUND_IDX,
                        save_maps=True,
                        overlap_bins=5,
                        poly_degree=5,
                    )
                    print(f"  [SUCCESS] Completed Round_{ROUND_FOLDER_NAME} -> Saved to {OUTPUT_FOLDER_ROUND}")

            except Exception as exc:
                print(
                    f"\n[ERROR] Failed processing Well {well_name} (index {well_index}): {exc}"
                )
                continue

    except Exception as exc:
        print(
            f"\n[ERROR] Failed processing Experiment index {experiment_index} ({experiment_list[experiment_index]}): {exc}"
        )
        continue

print("\n" + "=" * 80)
print(" ALL EXPERIMENTS COMPLETED SUCCESSFULLY")
print("=" * 80)