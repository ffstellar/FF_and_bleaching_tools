import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from time import time
from pathlib import Path
from matplotlib.backends.backend_pdf import PdfPages

from signalReportFromParquet_lib import (
    load_S_and_bg_df_from_parquet,
    calculate_S2N_from_dfS_and_dfbg,
    calculate_bg_mean_per_well,
    calculate_S_mean_per_well,
    calculate_S2N_mean_from_dfS_and_dfbg,
    find_well_folders,
    fig_to_array,
    save_figures_side_by_side,
    visualize_FOV_field_layout,
    visualize_Nfeature_distribution,
)

from IPA_pct_signal_lib import (
    visualize_S2N_vs_laser_scaling,
    visualize_pct_signal_per_round,
    visualize_pct_mean_signal_per_channel,
    visualize_pct_S2N_per_channel,
    laser_scaling_to_match_channel,
)

# ------------------------------------------------------------------------------------------
# -- user input --
# -------------------------------------------------------------------------------------------
# -- input folder --
# single well :
experiment_folder = r"Y:\V4_Data\DVT Data\A5 Restest Old SPK\P121003121719"

# -- filename header for pdf report file (the well name is added to the name of each report if multiwell folder is given as input)
experiment_name_header = f"PYXA_Alpha5_RetestOldSpk_20260504_P121003121719"


# -- output folder for pdf report --
SAVE_PDF_REPORT = True
pdf_save_folder = r"C:\Users\FrancoisFinet\OneDrive - Stellaromics\Documents\V4_IPA_performance evaluation\Signals_report_from_parquet\dev_output_reports"


# -- laser balancing options --
# -- we can either aligth to a given channel S2N (488 is the most limiting) or match to a specifica S2N value. if the latter, Set
# CHANNEL_TO_MATCH = None
# VALUE_TO_MATCH = <desired value>

CHANNEL_TO_MATCH = 488
VALUE_TO_MATCH = None


# -- additional options --

# -- max FOVs to process (for testing, set to an integer. For full processing, set to None)
MAX_FILE_TO_PROCESS = None  # set to an integer to limit the number of CAT parquet files processed (for testing)

# -- conversion to photo-e::
# -- WARNING :: the following assumes that what is contained in the parquet files is :
# - Signal is expressed in counts and background & bias subtracted
# - background is expressed in counts and INCLUDES THE BIAS
# if parquet files are changed to photo-e or if background is bias subtracted, the following
# need to be adapted accordingly by changing teh bias/gain values given as arguments

CONVERT_TO_PHOTOE = True
OFFSET1 = (
    48  # camera offset , in DN .Offset Value used by Kyle in BG estimation algorithm
)
GAIN1 = 1.9  # photo e-/DN, 488/555/640
OFFSET2 = 100  # camera offset 750 channel, in DN, Offset Value used by Kyle in BG estimation algorithm
GAIN2 = 0.33  # photo e-/DN, 750 channel

# -- pdf report figure format options --
PAGE_WIDTH = 12
MULTIPANEL_FIG_WIDTH = 12
MULTIPANEL_ASPECT_RATIO = 0.8


# ----------------------------------------------------------------------------------------------
# -- iterating over all well folders found --
# ----------------------------------------------------------------------------------------------


# -- find all well folders in experiment folder --
all_well_folders = find_well_folders(experiment_folder)


for _, row in all_well_folders.iterrows():
    wellfolder_path = row["well_folder"]  # select first well folder for analysis
    well = row["well"]  # extract well name from DataFrame
    WELL_FOR_BALANCING = [well]
    FILTER_BY_WELL = WELL_FOR_BALANCING

    # -- file name for experiment and current well --
    Experiment_name = f"{experiment_name_header}_Well{well}"
    print(
        f"Processing well folder: {wellfolder_path} - Experiment name: {Experiment_name}"
    )

    # ------------------------------------------------------------------------------------------
    # -- Starting analysis for report --
    # -------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------
    # -- calculate df_S and df_bg data frames from all parquet files --
    # WARNING :: the following assumes that what is contained in the parquet files is :
    # - Signal is expressed in counts and background & bias subtracted
    # - background is expressed in counts and INCLUDES THE BIAS
    # if parquet files are changed to photo-e or if background is bias subtracted, the following
    # need to be adapted accordingly by changing teh bias/gain values given as arguments
    df_S, df_bg = load_S_and_bg_df_from_parquet(
        wellfolder_path,
        max_file_to_process=MAX_FILE_TO_PROCESS,
        CONVERT_TO_PHOTOE=CONVERT_TO_PHOTOE,
        offset1=OFFSET1,  # camera offset , in DN
        gain1=GAIN1,  # photo e-/DN, 488/555/640
        offset2=OFFSET2,  # camera offset 750 channel, in DN
        gain2=GAIN2,  # photo e-/DN, 750 channel
    )

    # -- df_S2N from df_S and df_bg--
    df_S2N = calculate_S2N_from_dfS_and_dfbg(df_S, df_bg)

    # -- df_S_mean --
    df_S_mean = calculate_S_mean_per_well(df_S)

    # -- df_bg_mean --
    df_bg_mean = calculate_bg_mean_per_well(df_bg)

    # -- df_S2N_mean --
    df_S2N_mean = calculate_S2N_mean_from_dfS_and_dfbg(df_S_mean, df_bg_mean)

    # ----------------------------------------------------------------------------------
    # -- inputs for report
    # ----------------------------------------------------------------------------------

    # -- Well to analyze (single well only)
    # FILTER_BY_WELL = [""]

    # --------------------------------------------------------------------------------
    # -- pdf report initialization
    # --------------------------------------------------------------------------------

    # Initialize PDF report if requested
    pdf_figures = []

    # create file name for PDf with date/time stamp
    pdf_file_name = (
        "Signals_Report_"
        + Experiment_name
        + "_"
        + pd.Timestamp.now().strftime("%Y%m%d")
        # add time to ensure unique file name
        + "_"
        + pd.Timestamp.now().strftime("%H%M%S")
        + ".pdf"
    )
    pdf_fileoutput = Path(pdf_save_folder) / pdf_file_name

    if SAVE_PDF_REPORT:
        print(f"PDF report will be saved to: {pdf_fileoutput}")

    # ---------------------------------------------------------------
    # -- plotting all FOVs per round - iterate over all wells
    # ---------------------------------------------------------------

    # When FILTER_BY_WELL is [""] (no specific well selected), iterate over all unique wells
    _wells_to_plot = df_S["Well"].unique() if FILTER_BY_WELL == [""] else FILTER_BY_WELL

    for well in _wells_to_plot:
        # Filter data for current well
        df_S_well = df_S[df_S["Well"] == well]
        df_bg_well = df_bg[df_bg["Well"] == well]
        df_S_mean_well = df_S_mean[df_S_mean["Well"] == well]
        df_bg_mean_well = df_bg_mean[df_bg_mean["Well"] == well]
        df_S2N_mean_well = df_S2N_mean[df_S2N_mean["Well"] == well]

        # ----------------------------------------------------------
        # -- mean S2N per channel
        # ----------------------------------------------------------

        fig_S2N = visualize_pct_S2N_per_channel(
            df_S2N_mean=df_S2N_mean_well,
            datafolder=Experiment_name,
            show_rounds=True,
            show_figure=True,
        )

        if SAVE_PDF_REPORT:
            title_text = f"Mean S2N per channel - Well {well}"
            description_text = (
                "Signal-to-Noise ratio calculated as S2N = Signal/√(Signal + Background + ReadNoise²), "
                "where Signal is the mean signal (in photo-e) across all FOVs of the 99th percentile of feature pixel signal. "
                "Read noise: 2.3 photo-e for RGB channels, 2.75 photo-e for 750nm."
            )
            pdf_figures.append(
                (
                    title_text,
                    description_text,
                    fig_S2N,
                )
            )

        # ----------------------------------------------------------
        # -- mean brightness level plot:
        # ----------------------------------------------------------

        fig_brightness = visualize_pct_mean_signal_per_channel(
            df_S_mean=df_S_mean_well,
            df_bg_mean=df_bg_mean_well,
            datafolder=Experiment_name,
            show_figure=True,
        )
        if SAVE_PDF_REPORT:
            pdf_figures.append(
                (f"Mean Brightness per Channel - Well {well}", fig_brightness)
            )

        # ----------------------------------------------------------
        # -- brightness per round/channel violin plots
        # ----------------------------------------------------------

        fig_intensity = visualize_pct_signal_per_round(
            df_S=df_S_well,
            df_bg=df_bg_well,
            datafolder=Experiment_name,
            show_figure=True,
        )

        if SAVE_PDF_REPORT:
            pdf_figures.append(
                (
                    f"Signal & Background Intensity per Round - Well {well}",
                    fig_intensity,
                )
            )

    # ----------------------------------------------------------
    # -- S2N Vs laser rescaling
    # ----------------------------------------------------------

    CHANNELS_AVAILABLE = sorted(df_S_mean["wavelength"].unique().tolist())
    # exclude channel to match from CHANNELS_TO_BALANCE
    CHANNEL_TO_BALANCE = [ch for ch in CHANNELS_AVAILABLE if ch != CHANNEL_TO_MATCH]

    # if well filter is [""], select first well from df_S_mean
    if WELL_FOR_BALANCING == [""]:
        WELL_FOR_BALANCING = [df_S_mean["Well"].unique()[0]]

    # figure using only WELL_FOR_BALANCING
    fig = visualize_S2N_vs_laser_scaling(
        df_S_mean[df_S_mean["Well"].isin(WELL_FOR_BALANCING)],
        df_bg_mean[df_bg_mean["Well"].isin(WELL_FOR_BALANCING)],
        channel=CHANNEL_TO_BALANCE,
        value_to_match=VALUE_TO_MATCH,
    )
    if SAVE_PDF_REPORT:
        title_text = f"S2N vs Laser Power Scaling - Channels {', '.join(map(str, CHANNEL_TO_BALANCE))}nm"
        description_text = (
            f"Signal-to-Noise ratio as a function of laser power scaling factor (α) for channels {', '.join(map(str, CHANNEL_TO_BALANCE))}nm. "
            f"The laser power scaling factor (α) represents how much the actual laser power used for imaging needs to be scaled to match S2N level. "
            f"Horizontal dashed lines show S2N levels of other channels at full power (α=1.0) for comparison. "
            f"Reference channel {CHANNEL_TO_MATCH}nm S2N is used as the target for laser power optimization."
        )
        pdf_figures.append(
            (
                title_text,
                description_text,
                fig,
            )
        )

    # Create laser scaling table - using only WELL_FOR_BALANCING
    fig_scaling, df_scaling_results = laser_scaling_to_match_channel(
        df_S_mean=df_S_mean[df_S_mean["Well"].isin(WELL_FOR_BALANCING)],
        df_bg_mean=df_bg_mean[df_bg_mean["Well"].isin(WELL_FOR_BALANCING)],
        channel_to_match=CHANNEL_TO_MATCH,
        channels_to_balance=CHANNEL_TO_BALANCE,
        value_to_match=VALUE_TO_MATCH,
        print_table=True,
        show_figure=True,
    )
    if SAVE_PDF_REPORT:
        title_text = f"Laser Scaling Factors to Match Channel {CHANNEL_TO_MATCH}nm S2N - Well {', '.join(WELL_FOR_BALANCING)}"
        description_text = (
            f"This table shows the laser power scaling factors (α) required for channels {', '.join(map(str, CHANNEL_TO_BALANCE))}nm "
            f"to match the S2N level of the reference channel {CHANNEL_TO_MATCH}nm. "
            "Green: Feasible (α≤2.0), Yellow: Exceeds 200% power, Red: No solution exists."
        )
        pdf_figures.append(
            (
                title_text,
                description_text,
                fig_scaling,
            )
        )

    # ----------------------------------------------------------
    # -- creating signals map
    # ----------------------------------------------------------

    # custom colormaps: grey → channel colour (avoids white-washed low end)
    from matplotlib.colors import LinearSegmentedColormap

    _grey = "#909090"
    _wl_colormap = {
        488: LinearSegmentedColormap.from_list("grey_blues", [_grey, "#1565C0"]),
        555: LinearSegmentedColormap.from_list("grey_greens", [_grey, "#2E7D32"]),
        640: LinearSegmentedColormap.from_list("grey_oranges", [_grey, "#E65100"]),
        750: LinearSegmentedColormap.from_list("grey_reds", [_grey, "#B71C1C"]),
    }

    # check if column "mean" exists in df_S2N, if not, create it as the mean across all rounds (columns with name starting with "round ")
    if "mean" not in df_S2N.columns:
        df_S2N["mean"] = df_S2N.filter(like="round ").mean(axis=1)

    # iterate over all wells and regions present in df_S2N
    for well in df_S2N["Well"].unique():
        df_S2N_well = df_S2N[df_S2N["Well"] == well]

        # iterate over all wavelengths present in df_S2N
        for wavelength in df_S2N_well["wavelength"].unique():

            # filter df_S2N for current wavelength
            df_S2N_wl = df_S2N_well[df_S2N_well["wavelength"] == wavelength]

            color_map = {488: "Blues", 555: "Greens", 640: "Oranges", 750: "Reds"}[
                wavelength
            ]

            # Example usage of the function with dynamic naming
            fig_name = f"fig_FOV_S2N_{well}_{wavelength}nm"
            fig_FOV_S2N = visualize_FOV_field_layout(
                df_S2N_wl,
                HIGHLIGHT_FOVS="None",  # e.g., None or ["FOV001", "FOV010"]
                COLOR_FIELD="mean",  # eg: None or "FOV_C"
                COLOR_MAP=color_map,  # e.g., viridis, plasma, coolwarm
                min_value_range=0,
            )

            # Store figure with dynamic name for reference
            locals()[fig_name] = fig_FOV_S2N

            if SAVE_PDF_REPORT:
                title_text = (
                    f"Mean FOV S2N across Rounds - Well {well} - {wavelength}nm"
                )
                description_text = (
                    f"Mean {wavelength} S2N across all rounds - Well {well}. "
                    f"Signal-to-Noise ratio calculated as S2N = Signal/√(Signal + Background + ReadNoise²), "
                    f"where Signal is the mean signal (in photo-e) across all FOVs of the 99th percentile of feature pixel signal. "
                    f"Read noise: 2.3 photo-e for RGB channels, 2.75 photo-e for 750nm."
                )

                pdf_figures.append(
                    (
                        title_text,
                        description_text,
                        locals()[fig_name],  # Use dynamically named figure
                    )
                )

    # ----------------------------------------------------------
    # -- creating background maps : mean over all rounds
    # ----------------------------------------------------------

    # check if column "mean" exists in df_bg, if not, create it as the mean across all rounds
    if "mean" not in df_bg.columns:
        df_bg["mean"] = df_bg.filter(like="round ").mean(axis=1)

    # iterate over all wells present in df_bg
    for well in df_bg["Well"].unique():
        df_bg_well = df_bg[df_bg["Well"] == well]

        # iterate over all wavelengths present in df_bg
        for wavelength in df_bg_well["wavelength"].unique():

            # filter df_bg for current wavelength
            df_bg_wl = df_bg_well[df_bg_well["wavelength"] == wavelength]

            color_map = _wl_colormap[wavelength]  # pass colormap object directly

            fig_name = f"fig_FOV_Background_{well}_{wavelength}nm"
            fig_FOV_Background = visualize_FOV_field_layout(
                df_bg_wl,
                HIGHLIGHT_FOVS="None",
                COLOR_FIELD="mean",
                COLOR_MAP=color_map,
                min_value_range=0,
            )

            locals()[fig_name] = fig_FOV_Background

            if SAVE_PDF_REPORT:
                title_text = (
                    f"Mean FOV Background across Rounds - Well {well} - {wavelength}nm"
                )
                description_text = (
                    f"Mean {wavelength} Background (feature px) across all rounds, "
                    f"derived as the median of background px intensity (converted to Photo-e, bias subtracted) - Well {well}."
                )
                pdf_figures.append(
                    (
                        title_text,
                        description_text,
                        locals()[fig_name],
                    )
                )

    # ----------------------------------------------------------
    # -- creating S2N maps per round.
    # ----------------------------------------------------------

    # Extract available rounds from 'round X' columns in df_S2N
    available_rounds = sorted(
        int(col.split()[-1])
        for col in df_S2N.columns
        if col.startswith("round ") and col.split()[-1].isdigit()
    )

    # -- Extract available channels (wavelengths) from the wavelength column
    available_channels = sorted(df_S2N["wavelength"].unique())

    # -- Calculate channel-specific max S2N values per well for per-round consistent scaling
    round_cols = [
        col
        for col in df_S2N.columns
        if col.startswith("round ") and col.split()[-1].isdigit()
    ]

    well_channel_max_s2n = {}
    for well in df_S2N["Well"].unique():
        df_S2N_well = df_S2N[df_S2N["Well"] == well]
        well_channel_max_s2n[well] = {}

        for wavelength in available_channels:
            df_wl = df_S2N_well[df_S2N_well["wavelength"] == wavelength]
            if not df_wl.empty:
                well_channel_max_s2n[well][wavelength] = df_wl[round_cols].max().max()
            else:
                well_channel_max_s2n[well][wavelength] = 10  # Default fallback value

    # iterate over all wells present in df_S2N
    for well in df_S2N["Well"].unique():
        df_S2N_well = df_S2N[df_S2N["Well"] == well]

        # iterate over all available rounds
        for round_num in available_rounds:
            round_col = f"round {round_num}"
            # Collect figures for this round (one per wavelength/channel)
            round_figures_data = []

            # iterate over all available wavelengths for this round
            for wavelength in available_channels:
                # filter rows for this wavelength
                df_S2N_wl = df_S2N_well[df_S2N_well["wavelength"] == wavelength]
                if df_S2N_wl.empty or round_col not in df_S2N_wl.columns:
                    continue

                color_map = {488: "Blues", 555: "Greens", 640: "Oranges", 750: "Reds"}[
                    wavelength
                ]

                # Create figure for this wavelength and round
                fig_FOV_S2N_round = visualize_FOV_field_layout(
                    df_S2N_wl,
                    HIGHLIGHT_FOVS="None",
                    COLOR_FIELD=round_col,
                    COLOR_MAP=color_map,
                    min_value_range=0,
                    max_value_range=well_channel_max_s2n[well][wavelength],
                )

                orig_fig_width, orig_fig_height = fig_FOV_S2N_round.get_size_inches()
                fig_aspect_ratio = orig_fig_height / orig_fig_width
                fig_FOV_S2N_round.set_size_inches(
                    MULTIPANEL_FIG_WIDTH, MULTIPANEL_FIG_WIDTH * fig_aspect_ratio
                )

                title_text = (
                    f"FOV S2N - Well {well} - Round {round_num} - {wavelength}nm"
                )
                description_text = (
                    f"S2N for Round {round_num}, {wavelength}nm - Well {well}."
                )
                round_figures_data.append(
                    (title_text, description_text, fig_FOV_S2N_round)
                )

            # Add the grouped round figures to PDF report
            if SAVE_PDF_REPORT and round_figures_data:
                pdf_figures.append(
                    (
                        f"FOV S2N per Round - Well {well} - Round {round_num}",
                        f"S2N maps for all channels, Round {round_num}, Well {well}",
                        round_figures_data,
                        well,
                        round_num,
                    )
                )

    # ----------------------------------------------------------
    # -- creating BG maps per round.
    # ----------------------------------------------------------

    well_channel_max_bg = {}
    for well in df_bg["Well"].unique():
        df_bg_well = df_bg[df_bg["Well"] == well]
        well_channel_max_bg[well] = {}

        for wavelength in available_channels:
            df_wl = df_bg_well[df_bg_well["wavelength"] == wavelength]
            if not df_wl.empty:
                well_channel_max_bg[well][wavelength] = df_wl[round_cols].max().max()
            else:
                well_channel_max_bg[well][wavelength] = 10  # Default fallback value

    # iterate over all wells present in df_bg
    for well in df_bg["Well"].unique():
        df_bg_well = df_bg[df_bg["Well"] == well]

        # iterate over all available rounds
        for round_num in available_rounds:
            round_col = f"round {round_num}"
            # Collect figures for this round (one per wavelength/channel)
            round_figures_data = []

            # iterate over all available wavelengths for this round
            for wavelength in available_channels:
                # filter rows for this wavelength
                df_bg_wl = df_bg_well[df_bg_well["wavelength"] == wavelength]
                if df_bg_wl.empty or round_col not in df_bg_wl.columns:
                    continue

                color_map = _wl_colormap[wavelength]  # grey → channel colour

                # Create figure for this wavelength and round
                fig_FOV_BG_round = visualize_FOV_field_layout(
                    df_bg_wl,
                    HIGHLIGHT_FOVS="None",
                    COLOR_FIELD=round_col,
                    COLOR_MAP=color_map,
                    min_value_range=0,
                    max_value_range=well_channel_max_bg[well][wavelength],
                )

                orig_fig_width, orig_fig_height = fig_FOV_BG_round.get_size_inches()
                fig_aspect_ratio = orig_fig_height / orig_fig_width
                fig_FOV_BG_round.set_size_inches(
                    MULTIPANEL_FIG_WIDTH, MULTIPANEL_FIG_WIDTH * fig_aspect_ratio
                )

                title_text = (
                    f"FOV Background - Well {well} - Round {round_num} - {wavelength}nm"
                )
                description_text = (
                    f"Background for Round {round_num}, {wavelength}nm - Well {well}."
                )
                round_figures_data.append(
                    (title_text, description_text, fig_FOV_BG_round)
                )

            # Add the grouped round figures to PDF report
            if SAVE_PDF_REPORT and round_figures_data:
                pdf_figures.append(
                    (
                        f"FOV Background per Round - Well {well} - Round {round_num}",
                        f"Background maps for all channels, Round {round_num}, Well {well}",
                        round_figures_data,
                        well,
                        round_num,
                    )
                )

    # ----------------------------------------------------------
    # -- Feature count map and distribution (side by side)
    # ----------------------------------------------------------

    color_map_nfeature = LinearSegmentedColormap.from_list(
        "dark_to_light_purple", ["#CE93D8", "#4A148C"]
    )

    fig_FOV_Ncount = visualize_FOV_field_layout(
        df_S,
        HIGHLIGHT_FOVS="None",
        COLOR_FIELD="N_feature",
        COLOR_MAP=color_map_nfeature,
        min_value_range=0,
    )

    fig_Nfeature_dist = visualize_Nfeature_distribution(
        df_S, column_name="N_feature", fig_width=PAGE_WIDTH / 2, fig_height=7
    )

    if SAVE_PDF_REPORT:
        n_feature_figures_data = [
            (f"Feature Count Map - Well {well}", "", fig_FOV_Ncount),
            (f"Feature Count Distribution - Well {well}", "", fig_Nfeature_dist),
        ]
        pdf_figures.append(
            (
                f"Feature Count per FOV: MAP and distribution - Well {well}",
                f"Round 0 feature count per FOV - Well {well}. Note: only a fraction of these will lead to decoded amplicons.",
                n_feature_figures_data,
                well,
                "N_feature",
            )
        )

    # ----------------------------------------------------------
    # -- creating pdf report.
    # ----------------------------------------------------------

    def _normalize_fig_width(fig, width):
        """Resize a figure to *width* inches while preserving its aspect ratio."""
        w, h = fig.get_size_inches()
        fig.set_size_inches(width, h * width / w)

    # Generate PDF report if requested
    if SAVE_PDF_REPORT:
        print(f"Generating PDF report with {len(pdf_figures)} items...")

        with PdfPages(pdf_fileoutput) as pdf:
            # Add main title page
            fig_title = plt.figure(figsize=(PAGE_WIDTH, 11))
            fig_title.text(
                0.5,
                0.6,
                f"Signal & S2N Report - {Experiment_name}",
                ha="center",
                va="center",
                fontsize=18,
                weight="bold",
            )
            fig_title.text(
                0.5,
                0.5,
                f"Well folder: {Path(wellfolder_path).name}",
                ha="center",
                va="center",
                fontsize=14,
            )
            fig_title.text(
                0.5,
                0.45,
                f"Well(s): {', '.join(FILTER_BY_WELL) if FILTER_BY_WELL != [''] else 'All'}",
                ha="center",
                va="center",
                fontsize=12,
            )
            fig_title.text(
                0.5,
                0.4,
                f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
                ha="center",
                va="center",
                fontsize=12,
            )

            pdf.savefig(fig_title, bbox_inches="tight")
            plt.close(fig_title)

            for idx, figure_data in enumerate(pdf_figures):
                # Check if this is a grouped round figure (5-tuple) or individual figure (2- or 3-tuple)
                if len(figure_data) == 5:
                    # This is a grouped round figure (per-round S2N maps, all channels side by side)
                    round_title, round_description, figures_data, well, round_num = (
                        figure_data
                    )
                    save_figures_side_by_side(
                        pdf,
                        figures_data,
                        round_num,
                        well,
                        fig_width=MULTIPANEL_FIG_WIDTH,
                        aspect_ratio=MULTIPANEL_ASPECT_RATIO,
                        title=round_title,
                        description=round_description,
                    )

                else:
                    # Individual figure - handle both 2-element and 3-element tuples
                    if len(figure_data) == 2:
                        title, figure = figure_data
                        description = None
                    else:  # len(figure_data) == 3
                        title, description, figure = figure_data

                    # Add title page for individual figures
                    fig_title = plt.figure(
                        figsize=(PAGE_WIDTH, 3 if description else 2)
                    )
                    fig_title.text(
                        0.5,
                        0.7 if description else 0.5,
                        title,
                        ha="center",
                        va="center",
                        fontsize=14,
                        weight="bold",
                    )

                    if description:
                        fig_title.text(
                            0.5,
                            0.3,
                            description,
                            ha="center",
                            va="center",
                            fontsize=10,
                            weight="normal",
                            wrap=True,
                        )

                    pdf.savefig(fig_title, bbox_inches="tight")
                    plt.close(fig_title)

                    _normalize_fig_width(figure, PAGE_WIDTH)
                    pdf.savefig(figure, bbox_inches="tight")
                    plt.close(figure)

        print(f"PDF report saved successfully to: {pdf_fileoutput}")
