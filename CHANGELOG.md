# Release notes: [V2.0.2]
# 2026-08-13 - edits by KT

## Highlights

- Round-label alignment fix: user round selection now matches folder/AMP round labels, with automatic CAT↔AMP mapping so shifted datasets (for example AMP `RND02..RND07` with CAT `Rounds=6`) load the correct logical rounds.
- Added per-well preflight validation of round pairing before processing, with validation summary written into each well `readme.txt`. Round validation uses a single representative CAT file per well and a directory-indexed AMP scan path.

## Changes by Module

# `ipa_io_interface_lib.py`
- Changed: `create_fov_files_df()` now normalizes detected AMP/fallback rounds for selection consistency and uses CAT metadata to resolve contiguous shifted schemes.
- Added: `ParquetWrapper` AMP round mapping (`logical round -> filename round`) so `GetAmpliconTable(round_indices=...)` loads the correct physical AMP files even when filenames are shifted.
- Changed: `GetAmpliconTable(round_indices=...)` now applies this round map while preserving logical output column naming (`R0`, `R1`, ...).

# `Flatfield_from_parquet_process_experiment_list.py`
- Changed: `SELECT_ROUNDS` is now interpreted as file/folder round labels (for example `[2,3,4,5,6,7]`) rather than logical CAT round numbers.
- Added: per-well CAT/AMP round-pairing precheck before heavy processing; invalid wells are skipped early.
- Added: round validation summary is appended to well `readme.txt` (both pass and skip paths).


## Bug Fixes & Improvements

- Fixed: Prevented later-round dropouts caused by CAT metadata round indexing not matching AMP/folder round labels.
- Fixed: Prevented off-by-one/shifted round loads that previously produced missing AMP-file errors or wrong-round channel extraction.
- Improved safety: invalid CAT/AMP round pairing is detected per well before flatfield computation begins.
- Improved runtime: reduced round-validation overhead substantially on large wells with many CAT files.

## Upgrade Notes

- `SELECT_ROUNDS` values should now be entered using observed folder/AMP round labels.
- Internally, processing maps selected file/folder rounds to logical CAT rounds automatically.

---

# Release notes: [V2.0.1]
# 2026-08-12 - edits by KT

## Highlights

- Target-round-only AMP loading: Flatfield round processing now loads only AMP files required for the selected target round, removing dependency on non-target AMP files.

## Changes by Module

# `ipa_io_interface_lib.py`
- Changed: `ParquetWrapper.GetAmpliconTable()` now supports optional `round_indices` (0-based) to load a subset of rounds.
- Changed: `create_box_info_df_from_parquet()` now accepts optional `target_round_indices` and forwards it to `GetAmpliconTable()`.
- Changed: `GetAmpliconTable()` now accepts both 0-based indices and unambiguous 1-based round numbers for round selection, then normalizes internally before bounds checks.

# `flatfielding_report_lib.py`
- Changed: `calculate_target_fov_illumination_grid()` now calls `create_box_info_df_from_parquet(..., target_round_indices=[target_round])` so only the requested round is loaded per FOV.

## Bug Fixes & Improvements

- Fixed: Missing non-target AMP files (for example AMP_RND01 when analyzing another round) no longer cause FOV load failures in flatfield processing.
- Fixed: Prevented false out-of-range errors from round-index base mismatches (for example `6` with a 6-round file).

---

# Release notes: [V2.0.0]
# 2026-08-10 - edits by KT

## Highlights

- Round-aware analysis pipeline: Transitioned from fixed Round0 assumptions to dynamic round selection and processing.
- Hierarchical output directory structure: Output CSVs and figures are now saved in structured experiment subdirectories (Root/Experiment/Well/Round), instead of a single flat folder.
- Multi-region support: Added independent scanning and processing for multi-region datasets per well.
- Data quality thresholding: Introduced a minimum usable FOV count requirement before attempting analyses.

## Changes by Module

# `Flatfield_from_parquet_process_experiment_list.py`
- Added: `SELECT_ROUNDS` user input to process all available rounds (None) or specific round indices (e.g., [1, 2]).
- Added: `MIN_USEABLE_FOVS_PER_WELL` threshold (default: 200). Datasets with fewer usable FOVs across left and right scans are skipped.
- Added: The pipeline now writes a `readme.txt` file in each well output folder summarizing the minimum FOV threshold check (pass/fail) with the FOV counts (Left/Right/Total); failing wells include the skip reason.
- Added: Multi-region discovery helper `_iter_output_region_roots()` to scan nested directory layouts (e.g. Pipeline/analysis_group/region).
- Added: `FOV_LAYOUT_ID` column to prevent FOV number overlap when visualizing layouts across multiple sub-regions.
- Changed: Structured file saving logic using `_experiment_output_folder_name()`. Layout plots are saved in the well root folder, and flatfield profiles are saved in their respective subdirectories.

# `signalReportFromParquet_lib.py`
- Changed: FOV layout labels strip round prefixes like `R1_`/`R2_` from displayed text (label-only) to keep multi-region layout images cleaner while preserving underlying FOV identifiers.

# `flatfielding_report_lib.py`
- Changed: `calculate_target_fov_illumination_grid()` now accepts a `target_round` parameter (default = 0).
- Changed: Replaced fixed regex 'r0c\d+$' with dynamic regex rf"^r{target_round}c\d+$" to support intensity extraction for any target round.
- Changed: `process_experiment_flatfield()` now accepts `target_round` and matches channels matching r<round>c<index>.

# `ipa_io_interface_lib.py`
- Added: `_parse_round_index()` helper function to extract numeric round indices from file names (_RND01_, Round01) or folder paths.
- Changed: `create_fov_files_df()` now scans AMP*.parquet files alongside CAT*.parquet, FOV*.tif, and .vmf files, returning round and rounds_available columns in the DataFrame.

# `Flatfield_from_parquet_single_well_bleaching.py`
- Changed: Replaced flat folder processing with recursive root folder traveral via `_parse_structure_from_file()`.
- Added: `EXPERIMENT_FOLDER_FILTER` option to limit post-processing analysis to targeted experiment folders.
- Added: Constructs an `analysis_label` (<experiment>__<well>__<round>) to aggregate and compare fit parameters across experiments and rounds simultaneously.
- Added: Automated plotting and saving of figures into each round folder.
- Added: Appends aggregated fit statistics to root-level summary CSVs (sigmoid_param_comparison_by_channel.csv and sigmoid_param_comparison_unique_analysis_labels.csv).

## Bug Fixes & Improvements

- Fault Isolation: Wrapped sub-region scanning, well iteration, and experiment loops in try...except blocks to prevent single dataset failures from halting the batch run.