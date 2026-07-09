from pathlib import Path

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
OUTPUT_FOLDER = r"C:\Users\FrancoisFinet\OneDrive - Stellaromics\Documents\V4_IPA_performance evaluation\Flatfielding_report_from_parquet\Alpha3_1kSingleBase_Coronal"


# -- INPUT::  experiemtn list need to be single well data provide the well folder if an experiment contains multiple wells.
experiment_list = [
    # -- multi-run example : Alpha 2 mixing impact --
    # r"Y:\V4_Data\Alpha2\P121003131809_noAntifade\Run01\A1",
    # r"Y:\V4_Data\Alpha2\P121003131809_FTantifade_Fresh\Run01\A1",
    # -- Single run example : Alpha 3 - 1k single base --
    r"W:\V4\061826_1K-500_1NT\P126069011918_Run01_1k_Coronal_7Rounds\P126069011918_Run01_1k_Coronal"
]

# -- INPUT:: experiment_header is added as file name header for all the files saved.
experiment_name_header_list = [
    # -- multi-run example : Alpha 2 mixing impact --
    # f"PYXA_Alpha2_20260608_Bleaching_P121003131809_noAntifade_",
    # f"PYXA_Alpha2_20260610_Bleaching_P121003131809_FTantifade_Fresh_",
    # -- Alpha 3 - 1k single base --
    f"PYXA_Alpha3_20240618_P126069011918_1kSingleBase_Coronal_",
]


# -- conversion to photo-e:
# -- WARNING :: the following assumes that what is contained in the parquet files is :
# - Signal is expressed in counts and background & bias subtracted
# - background is expressed in counts and INCLUDES THE BIAS
# if parquet files are changed to photo-e or if background is bias subtracted, the following
# need to be adapted accordingly by changing teh bias/gain values given as arguments
CONVERT_TO_PHOTOE = True

OFFSET1 = 48.0  # camera offset , in DN .Offset Value used by Kyle in BG estimation algorithm
GAIN1 = 1.9  # photo e-/DN, 488/555/640
OFFSET2 = 100.0  # camera offset 750 channel, in DN, Offset Value used by Kyle in BG estimation algorithm
GAIN2 = 0.33  # photo e-/DN, 750 channel

# ------------------------------------------------------------------------------------------
# -- DO NOT EDIT AFTER THIS --
# -------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------
# -- iterating over all well folders found --
# ----------------------------------------------------------------------------------------------

for experiment_index in range(len(experiment_list)):
    try:
        # -- single well folder and name header --
        experiment_folder = experiment_list[experiment_index]
        experiment_name_header = experiment_name_header_list[experiment_index]

        # -- find all well folders in experiment folder --
        all_well_folders = find_well_folders(experiment_folder)

        for well_index in range(len(all_well_folders)):
            try:
                well_name = all_well_folders["well_folder"].iloc[well_index].name

                df_fov_files = create_fov_files_df(
                    all_well_folders["well_folder"].iloc[well_index], check_for_vmf=True
                )

                # -- find target FOVs for report generation based on row direction and edge buffer --
                # -- left scan --
                fov_group_left = find_fov_ranges_by_row(
                    df_fov_files, motion_direction="left", edge_buffer=2
                )
                target_fov_nums_left = set(
                    fov_num
                    for start, end in fov_group_left
                    for fov_num in range(start, end + 1)
                )
                df_target_fovs_left = df_fov_files[
                    df_fov_files["FOV"].isin(target_fov_nums_left)
                ]

                # -- right scan --
                fov_group_right = find_fov_ranges_by_row(
                    df_fov_files, motion_direction="right", edge_buffer=2
                )
                target_fov_nums_right = set(
                    fov_num
                    for start, end in fov_group_right
                    for fov_num in range(start, end + 1)
                )
                df_target_fovs_right = df_fov_files[
                    df_fov_files["FOV"].isin(target_fov_nums_right)
                ]

                # -- visualize FOV layout for the target FOVs --
                SAVE_FOV_LAYOUT = True  # set to False to skip this figure
                if SAVE_FOV_LAYOUT:
                    fig_layout_left = visualize_FOV_field_layout(
                        df_fov_files,
                        HIGHLIGHT_FOVS=df_target_fovs_left["FOV"].tolist(),
                        COLOR_FIELD=None,
                        COLOR_MAP="viridis",
                        px_size_um=0.115,
                        FOV_x_size_um=None,
                        FOV_y_size_um=None,
                        min_value_range=None,
                        max_value_range=None,
                    )
                    fig_layout_right = visualize_FOV_field_layout(
                        df_fov_files,
                        HIGHLIGHT_FOVS=df_target_fovs_right["FOV"].tolist(),
                        COLOR_FIELD=None,
                        COLOR_MAP="viridis",
                        px_size_um=0.115,
                        FOV_x_size_um=None,
                        FOV_y_size_um=None,
                        min_value_range=None,
                        max_value_range=None,
                    )

                    output_dir = Path(OUTPUT_FOLDER)
                    output_dir.mkdir(parents=True, exist_ok=True)

                    fig_layout_left.savefig(
                        output_dir
                        / f"{experiment_name_header}_Well{well_name}_FOV_layout_left.png"
                    )
                    fig_layout_right.savefig(
                        output_dir
                        / f"{experiment_name_header}_Well{well_name}_FOV_layout_right.png"
                    )

                # ---------------------------------------------------------------
                # -- calculating illumination grid for target fovs --
                # ---------------------------------------------------------------
                # FOV dimensions in pixels (adjust to match your imaging system)
                FOV_X_WIDTH = 3103  # 1551
                FOV_Y_WIDTH = 2083  # 1041

                illumination_grid_left = calculate_target_fov_illumination_grid(
                    df_target_fovs_left,
                    x_width=FOV_X_WIDTH,
                    y_width=FOV_Y_WIDTH,
                    bin_step=100,
                    signal_percentile=85,
                    convert_to_photoe=CONVERT_TO_PHOTOE,
                    bias1=OFFSET1,
                    gain1=GAIN1,
                    bias2=OFFSET2,
                    gain2=GAIN2,
                )

                illumination_grid_right = calculate_target_fov_illumination_grid(
                    df_target_fovs_right,
                    x_width=FOV_X_WIDTH,
                    y_width=FOV_Y_WIDTH,
                    bin_step=100,
                    signal_percentile=85,
                    convert_to_photoe=CONVERT_TO_PHOTOE,
                    bias1=OFFSET1,
                    gain1=GAIN1,
                    bias2=OFFSET2,
                    gain2=GAIN2,
                )

                # illumination_grid is a dict:
                #   keys  : 'r0c0', 'r0c1', ... (one per channel) + 'x_bin_centers', 'y_bin_centers'
                #   values: np.ndarray shape (n_x_bins, n_y_bins) — mean normalised flatness matrix

                # -- normalize illumination to quarter-center mean for each channel --
                for channel in illumination_grid_left:
                    if channel.startswith("r"):
                        illumination_grid_left[
                            channel
                        ] /= get_illumination_center_value(
                            illumination_grid_left[channel]
                        )

                for channel in illumination_grid_right:
                    if channel.startswith("r"):
                        illumination_grid_right[
                            channel
                        ] /= get_illumination_center_value(
                            illumination_grid_right[channel]
                        )

                process_experiment_flatfield(
                    illumination_grid_left=illumination_grid_left,
                    illumination_grid_right=illumination_grid_right,
                    output_folder=OUTPUT_FOLDER,
                    experiment_name_header=experiment_name_header
                    + f"_Well{well_name}_",
                    save_maps=True,
                    overlap_bins=5,
                    poly_degree=5,
                )
            except Exception as exc:
                print(
                    f"[WARNING] Failed well index {well_index} in experiment index {experiment_index} ({experiment_folder}): {exc}"
                )
                continue
    except Exception as exc:
        print(
            f"[WARNING] Failed experiment index {experiment_index} ({experiment_list[experiment_index]}): {exc}"
        )
        continue
