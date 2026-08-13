import os
import sys
import glob
import re

import numpy as np
import polars as pl
import pandas as pd
import multiprocessing as mp
import pyarrow.parquet as pq

from pathlib import Path
from functools import partial

# from ParquetWrapper import ParquetWrapper
from PyVoxelMap import VoxelMap  # Needs PyVoxelMap.d

# --------------------------------------------------------------------------------------------------
# -- Blob Intensity Table Extraction functions (From Kyle) --
# --------------------------------------------------------------------------------------------------


def worker(round_idx, vmf_path, fg_map, scalars_at_round):
    vm = VoxelMap(str(vmf_path))
    n_channels = vm.GetNumChannels()
    s_int = vm.CreateIntensitySparse(round_idx)
    s_bkg = vm.CreateBackgroundSparse(round_idx)

    # Set up types
    df_int = pl.from_numpy(s_int, schema=["Z", "Y", "X", "ch", "val"]).cast(
        {"ch": pl.UInt16, "val": pl.Float32}
    )
    df_bkg = pl.from_numpy(s_bkg, schema=["Z", "Y", "X", "ch", "val"]).cast(
        {"ch": pl.UInt16, "val": pl.Float32}
    )

    # Join with BlobID and average
    df_int = df_int.join(fg_map, on=["Z", "Y", "X"])
    df_bkg = df_bkg.join(fg_map, on=["Z", "Y", "X"])
    int_avg = df_int.group_by(["BlobID", "ch"]).agg(
        pl.col("val").mean().alias("raw_int")
    )
    bkg_avg = df_bkg.group_by(["BlobID", "ch"]).agg(
        pl.col("val").mean().alias("raw_bkg")
    )

    # Scalars
    scalar_df = pl.DataFrame(
        {
            "ch": np.arange(n_channels, dtype=np.uint16),
            "offset": scalars_at_round[:, 0].astype(np.float32),
            "range": scalars_at_round[:, 1].astype(np.float32),
        }
    )

    # Join/apply scalars
    round_stats = int_avg.join(bkg_avg, on=["BlobID", "ch"]).join(scalar_df, on="ch")
    round_stats = round_stats.with_columns(
        [
            (pl.col("offset") + (pl.col("range") * (pl.col("raw_int") / 255.0))).alias(
                "intensity"
            ),
            pl.col("raw_bkg").alias("background"),
        ]
    )

    # Pivot from long to wide format (R#C#_Int, R#C#_Bkg)
    round_stats = round_stats.with_columns(
        pl.format("R{}C{}_Int", pl.lit(round_idx), pl.col("ch").cast(pl.UInt16)).alias(
            "col_int"
        ),
        pl.format("R{}C{}_Bkg", pl.lit(round_idx), pl.col("ch").cast(pl.UInt16)).alias(
            "col_bkg"
        ),
    )
    wide_int = round_stats.pivot(values="intensity", index="BlobID", on="col_int")
    wide_bkg = round_stats.pivot(values="background", index="BlobID", on="col_bkg")
    return wide_int.join(wide_bkg, on="BlobID")


def extract_blob_dataframe_optimized(vmf_path, num_cores=None):
    vm = VoxelMap(str(vmf_path))
    n_rounds = vm.GetPopulatedRounds()
    scalars = vm.CreateIntensityScalars().astype(np.float32)

    # Get coord to BlobID
    fg_map_np = vm.CreateBlobIDSparse()
    fg_map = pl.from_numpy(fg_map_np, schema=["Z", "Y", "X", "BlobID"]).cast(
        {"Z": pl.UInt16, "Y": pl.UInt16, "X": pl.UInt16, "BlobID": pl.UInt32}
    )

    # Calculate center and volume
    df_blob = (
        fg_map.group_by("BlobID")
        .agg(
            [
                pl.col("Z").mean().cast(pl.Float32).alias("Z"),
                pl.col("Y").mean().cast(pl.Float32).alias("Y"),
                pl.col("X").mean().cast(pl.Float32).alias("X"),
                pl.col("BlobID").count().alias("Volume_Vx"),
            ]
        )
        .sort("BlobID")
    )

    if num_cores is None:
        num_cores = min(n_rounds, mp.cpu_count())
    worker_func = partial(
        process_single_round_wrapper, vmf_path=vmf_path, fg_map=fg_map, scalars=scalars
    )
    with mp.Pool(num_cores) as pool:
        round_dfs = pool.map(worker_func, range(n_rounds))

    for rdf in round_dfs:
        df_blob = df_blob.join(rdf, on="BlobID", how="left")

    return df_blob.to_pandas()


def process_single_round_wrapper(round_idx, vmf_path, fg_map, scalars):
    return worker(round_idx, vmf_path, fg_map, scalars[round_idx])


def rename_blob_dataframe_columns(df):
    import re

    column_mapping = {
        "X": "x",
        "Y": "y",
        "Z": "z",
        "Volume_Vx": "size",
    }

    pattern = re.compile(r"^R(\d+)C(\d+)_(Int|Bkg)$")
    int_cols = []
    bg_cols = []

    for old_col in df.columns:
        match = pattern.match(old_col)
        if match:
            round_idx = int(match.group(1))
            channel_idx = int(match.group(2))
            suffix = match.group(3)

            if suffix == "Int":
                new_col = f"r{round_idx}c{channel_idx}"
                int_cols.append((round_idx, channel_idx, old_col, new_col))
            else:
                new_col = f"r{round_idx}c{channel_idx}_bg"
                bg_cols.append((round_idx, channel_idx, old_col, new_col))

            column_mapping[old_col] = new_col

    df.rename(columns=column_mapping, inplace=True)

    int_cols.sort(key=lambda x: (x[0], x[1]))
    bg_cols.sort(key=lambda x: (x[0], x[1]))

    preferred_leading_cols = ["BlobID", "x", "y", "z", "size"]
    leading_cols = [col for col in preferred_leading_cols if col in df.columns]

    ordered_int_cols = [
        col_info[3] for col_info in int_cols if col_info[3] in df.columns
    ]
    ordered_bg_cols = [col_info[3] for col_info in bg_cols if col_info[3] in df.columns]

    already_selected = set(leading_cols + ordered_int_cols + ordered_bg_cols)
    trailing_cols = [col for col in df.columns if col not in already_selected]

    final_column_order = (
        leading_cols + ordered_int_cols + ordered_bg_cols + trailing_cols
    )
    df = df.loc[:, final_column_order]
    return df


# --------------------------------------------------------------------------------------------------
# -- Voxel Intensity Table Extraction functions from vmf (From Kyle) --
# --------------------------------------------------------------------------------------------------


def process_round(round_idx, vmf_path_str, include_bkg, scalars_at_round, n_channels):
    vm = VoxelMap(str(vmf_path_str))

    # Helper to convert sparse [N, 5] numpy array to pivoted Polars DataFrame
    def get_pivoted_df(sparse_data):
        # schema: [z, y, x, ch, val]
        df = pl.DataFrame(sparse_data, schema=["z", "y", "x", "ch", "val"]).cast(
            {
                "x": pl.UInt16,
                "y": pl.UInt16,
                "z": pl.UInt16,
                "ch": pl.UInt16,
                "val": pl.UInt8,
            }
        )
        # Pivot: Channel indices become columns named "0", "1", "2", etc.
        return df.pivot(index=["x", "y", "z"], on="ch", values="val")

    # Load Intensity
    df_int = get_pivoted_df(vm.CreateIntensitySparse(round_idx))

    # Load Background (Optional)
    if include_bkg:
        df_bkg = get_pivoted_df(vm.CreateBackgroundSparse(round_idx))
        # Join using a suffix to distinguish between int/bkg values
        df_round = df_int.join(df_bkg, on=["x", "y", "z"], how="inner", suffix="_bkg")
    else:
        df_round = df_int

    available_cols = set(df_round.columns)
    exprs = []
    round_cols = ["x", "y", "z"]
    for c_idx in range(n_channels):
        # Intensity Column (e.g., column "0" created by pivot)
        pivot_col = str(c_idx)
        if pivot_col in available_cols:
            int_col = f"r{round_idx}c{c_idx}"
            offset = scalars_at_round[c_idx, 0]
            scale = scalars_at_round[c_idx, 1]
            exprs.append(
                (
                    pl.lit(offset)
                    + (pl.lit(scale) * (pl.col(pivot_col).cast(pl.Float32) / 255.0))
                ).alias(int_col)
            )
            round_cols.append(int_col)

        # Background Column (e.g., "0_bkg")
        bkg_pivot_col = f"{c_idx}_bkg" if include_bkg else pivot_col
        if include_bkg and bkg_pivot_col in available_cols:
            bkg_col = f"r{round_idx}c{c_idx}_bg"
            exprs.append(pl.col(bkg_pivot_col).cast(pl.Float32).alias(bkg_col))
            round_cols.append(bkg_col)

    return df_round.with_columns(exprs).select(round_cols)


def extract_voxel_data_parallel(
    vmf_path_str, include_bkg=True, save_parquet=True, num_cores=None
):
    vmf_path = Path(vmf_path_str)
    if not vmf_path.exists():
        print(f"Error: File not found - {vmf_path}")
        return

    vm = VoxelMap(str(vmf_path))
    n_rounds = vm.GetPopulatedRounds()
    n_channels = vm.GetNumChannels()
    scalars = vm.CreateIntensityScalars().astype(np.float32)

    # Coords and BlobID
    fg_map_np = vm.CreateBlobIDSparse()
    df_master = pl.from_numpy(fg_map_np, schema=["z", "y", "x", "BlobID"]).cast(
        {"x": pl.UInt16, "y": pl.UInt16, "z": pl.UInt16, "BlobID": pl.UInt32}
    )

    if num_cores is None:
        num_cores = min(n_rounds, mp.cpu_count())

    worker_tasks = [
        (r, str(vmf_path), include_bkg, scalars[r], n_channels) for r in range(n_rounds)
    ]

    with mp.Pool(num_cores) as pool:
        round_dfs = pool.starmap(process_round, worker_tasks)

    for rdf in round_dfs:
        df_master = df_master.join(rdf, on=["x", "y", "z"], how="left")

    data_columns = []
    for r in range(n_rounds):
        for c in range(n_channels):
            i_col = f"r{r}c{c}"
            b_col = f"r{r}c{c}_bg"

            # Intensity
            if i_col not in df_master.columns:
                df_master = df_master.with_columns(
                    pl.lit(None).cast(pl.Float32).alias(i_col)
                )
            data_columns.append(i_col)

            # Background
            if include_bkg:
                if b_col not in df_master.columns:
                    df_master = df_master.with_columns(
                        pl.lit(None).cast(pl.Float32).alias(b_col)
                    )
                data_columns.append(b_col)

    # Reorder columns
    final_order = ["x", "y", "z"] + data_columns + ["BlobID"]
    df_master = df_master.select(final_order)

    if save_parquet:
        out_file = vmf_path.with_name(f"{vmf_path.stem}_voxel_table.parquet")
        print(f"Saving Parquet (zstd): {out_file.name}")
        df_master.write_parquet(out_file, compression="zstd")
    # else:
    #     out_file = vmf_path.with_name(f"{vmf_path.stem}_voxel_table.csv")
    #     print(f"Saving CSV: {out_file.name}")
    #     df_master.write_csv(out_file, float_precision=3)

    return df_master.to_pandas()


# -- my wrapper to call the above function and convert to photoe --
# recreate this function if change of vmf/parquet format
def create_vxl_info_df_fastvmf(
    vmf_filepath,
    num_cores=1,
    convert_to_photoe=False,
    bias1=48,
    gain1=1.9,
    bias2=100,
    gain2=0.35,
):
    """
    Load a voxel intensity table from a VMF file and optionally convert
    digital-unit (DU) values to photoelectrons (e-).

    Parameters
    ----------
    vmf_filepath : str
        Path to the VMF file to read.
    num_cores : int, optional
        Number of CPU cores to use for parallel extraction (default: 1).
    convert_to_photoe : bool, optional
        If True, convert signal and background columns from DU to
        photoelectrons using the supplied gain and bias parameters
        (default: False).
    bias1 : float, optional
        ADC bias offset (DU) for channels 1 and 2 (default: 48).
    gain1 : float, optional
        Conversion gain (e-/DU) for channels 1 and 2 (default: 1.9).
    bias2 : float, optional
        ADC bias offset (DU) for channel 3 (default: 100).
    gain2 : float, optional
        Conversion gain (e-/DU) for channel 3 (default: 0.35).

    Returns
    -------
    pandas.DataFrame
        DataFrame with one row per voxel. Columns follow the compact format
        ``r<round>c<channel>`` (signal) and ``r<round>c<channel>_bg``
        (background), plus spatial coordinates. If ``convert_to_photoe`` is
        True, signal values are ``S_e = S_DU * gain`` and background values
        are ``bg_e = (bg_DU - bias) * gain``.
    """

    # -- the function to test --
    df = extract_voxel_data_parallel(
        vmf_filepath, include_bkg=True, save_parquet=False, num_cores=num_cores
    )

    # -- converting counts to photoelectrons --
    if convert_to_photoe:
        # convert signals columns: S_e = (S_DU - bias_DU) x gain
        for col in df.filter(regex="^r\d+c\d+$").columns:
            if "c3" in col:

                df[col] = (df[col] - bias2) * gain2
            else:
                df[col] = (df[col] - bias1) * gain1

        # convert bg columns: bg_e = (bg) x gain
        for col in df.filter(regex="^r\d+c\d+_bg").columns:
            if "c3" in col:
                df[col] = (df[col]) * gain2
            else:
                df[col] = (df[col]) * gain1

    return df


# --------------------------------------------------------------------------------------------------
# -- Feature intensity tables from Parquet files --
# --------------------------------------------------------------------------------------------------


class ParquetWrapper:
    def __init__(self, parquet_path: str):
        """
        :param parquet_path: Full path to the Catalog .parquet file
                             (e.g., 'D:/Data/CAT001_C039_R029.parquet')
        """
        self.parquet_path = parquet_path
        self.directory = os.path.dirname(parquet_path)
        self.peak_mask = 0xF0

        # Load metadata immediately to determine the number of rounds
        self.metadata = self.get_metadata()
        self.num_rounds = self.metadata.get("Rounds", 0)
        self.rounds = list(range(1, self.num_rounds + 1))
        self._amp_round_map = self._build_amp_round_map()

    @staticmethod
    def cat_to_amplicon(parquet_path: str, round_id: int) -> str:
        folder = os.path.dirname(parquet_path)
        stem = os.path.splitext(os.path.basename(parquet_path))[0]
        first_underscore = stem.find("_")
        id_part = (
            stem[3:first_underscore]
            if stem.startswith("CAT")
            else stem[:first_underscore]
        )
        suffix = stem[first_underscore + 1 :]
        return os.path.join(folder, f"AMP{id_part}_RND{round_id:02d}_{suffix}.parquet")

    @staticmethod
    def cat_to_voxel(parquet_path: str, round_id: int) -> str:
        folder = os.path.dirname(parquet_path)
        stem = os.path.splitext(os.path.basename(parquet_path))[0]
        first_underscore = stem.find("_")
        id_part = (
            stem[3:first_underscore]
            if stem.startswith("CAT")
            else stem[:first_underscore]
        )
        suffix = stem[first_underscore + 1 :]
        return os.path.join(folder, f"VOX{id_part}_RND{round_id:02d}_{suffix}.parquet")

    @staticmethod
    def _catalog_id_and_suffix(parquet_path: str):
        stem = os.path.splitext(os.path.basename(parquet_path))[0]
        first_underscore = stem.find("_")
        if first_underscore == -1:
            return None, None
        id_part = (
            stem[3:first_underscore]
            if stem.startswith("CAT")
            else stem[:first_underscore]
        )
        suffix = stem[first_underscore + 1 :]
        return id_part, suffix

    def _build_amp_round_map(self):
        """Map logical round number (1..N) to physical AMP filename round token.

        Logical rounds come from CAT metadata (Rounds). AMP files can be shifted
        (for example RND02..RND07 for six logical rounds), so we detect a
        contiguous shift and map accordingly.
        """
        if self.num_rounds <= 0:
            return {r: r for r in self.rounds}

        id_part, suffix = self._catalog_id_and_suffix(self.parquet_path)
        if id_part is None or suffix is None:
            return {r: r for r in self.rounds}

        pattern = os.path.join(
            self.directory, f"AMP{id_part}_RND*_{suffix}.parquet"
        )
        amp_paths = glob.glob(pattern)
        round_tokens = []
        for amp_path in amp_paths:
            match = re.search(r"_RND(\d+)_", os.path.basename(amp_path), flags=re.IGNORECASE)
            if match is not None:
                round_tokens.append(int(match.group(1)))

        available = sorted(set(round_tokens))
        expected = self.num_rounds
        logical_rounds = list(range(1, expected + 1))

        # Canonical naming: 1..N
        if available == logical_rounds:
            return {r: r for r in logical_rounds}

        # 0-based naming: 0..N-1
        if available == list(range(0, expected)):
            return {r: r - 1 for r in logical_rounds}

        # Shifted contiguous naming (for example 2..7 when N=6).
        if len(available) == expected and (available[-1] - available[0] + 1) == expected:
            shift = available[0] - 1
            if shift != 0:
                print(
                    "[INFO] Detected shifted AMP round naming. "
                    f"Logical rounds 1..{expected} map to file rounds {available[0]}..{available[-1]}."
                )
            return {r: r + shift for r in logical_rounds}

        # Fallback: identity mapping; missing files will still raise explicit errors.
        return {r: r for r in logical_rounds}

    def _index_to_coords(self, indices):
        """
        Helper to convert 1D index to 3D x, y, z coordinates.
        """
        W = self.metadata["Width"]
        H = self.metadata["Height"]
        z = indices // (W * H)
        rem = indices % (W * H)
        y = rem // W
        x = rem % W
        return x, y, z

    def get_metadata(self) -> dict:
        """Reads footer metadata from the associated Catalog file."""
        cat_path = self.parquet_path
        if not os.path.exists(cat_path):
            raise FileNotFoundError(f"Catalog file missing: {cat_path}")

        meta_obj = pq.read_metadata(cat_path).metadata
        metadata = {k.decode(): v.decode() for k, v in meta_obj.items()}
        for key in ["Width", "Height", "Depth", "Channels", "Rounds"]:
            if key in metadata:
                metadata[key] = int(metadata[key])
        return metadata

    def GetAmpliconTable(self, round_indices=None) -> pd.DataFrame:

        cat_path = self.parquet_path
        catalog = pq.read_table(cat_path, memory_map=False).to_pandas()
        peak_df = catalog[(catalog["Mask"] & self.peak_mask) != 0].copy()

        if peak_df.empty:
            print("Warning: No peak voxels found in catalog.")
            return pd.DataFrame()

        x, y, z = self._index_to_coords(peak_df["VoxelIndex"])
        # Insert columns at the beginning
        peak_df.insert(1, "x", x)
        peak_df.insert(2, "y", y)
        peak_df.insert(3, "z", z)

        # The number of rows in AMP files must match the number of peaks in CAT
        n_expected_peaks = len(peak_df)
        all_round_data = []

        # round_indices are 0-based (matching R0, R1, ... column naming).
        if round_indices is None:
            rounds_to_load = self.rounds
        else:
            unique_indices = sorted({int(r) for r in round_indices})

            rounds_to_load = []
            for idx in unique_indices:
                if idx < 0 or idx >= self.num_rounds:
                    raise ValueError(
                        f"Requested round index {idx} out of range for file with {self.num_rounds} rounds."
                    )
                round_number = idx + 1
                rounds_to_load.append(round_number)

        for r in rounds_to_load:
            file_round = self._amp_round_map.get(r, r)
            amp_path = self.cat_to_amplicon(self.parquet_path, file_round)
            if not os.path.exists(amp_path):
                raise FileNotFoundError(
                    f"Amplicon file missing for logical round {r} (file round {file_round}): {amp_path}"
                )

            amp_meta = pq.read_metadata(amp_path)
            if amp_meta.num_rows != n_expected_peaks:
                raise ValueError(
                    f"Row count mismatch in {amp_path}. "
                    f"Catalog has {n_expected_peaks} peaks, but AMP file has {amp_meta.num_rows} rows."
                )

            round_df = pd.read_parquet(amp_path)
            # Prefix columns with R0, R1, etc.
            round_df.columns = [f"R{r - 1}{col}" for col in round_df.columns]
            all_round_data.append(round_df.reset_index(drop=True))

        merged = pd.concat(all_round_data, axis=1)

        return pd.concat([peak_df.reset_index(drop=True), merged], axis=1)

    def GetVoxelTable(self) -> pd.DataFrame:

        cat_path = self.parquet_path
        catalog = pq.read_table(cat_path, memory_map=False).to_pandas()

        if catalog.empty:
            print("Warning: No peak voxels found in catalog.")
            return pd.DataFrame()

        x, y, z = self._index_to_coords(catalog["VoxelIndex"])
        # Insert columns at the beginning
        catalog.insert(1, "x", x)
        catalog.insert(2, "y", y)
        catalog.insert(3, "z", z)

        n_expected_vox = len(catalog)
        all_round_data = []

        for r in self.rounds:
            vox_path = self.cat_to_voxel(self.parquet_path, r)
            if not os.path.exists(vox_path):
                raise FileNotFoundError(f"Voxel file missing for round {r}: {vox_path}")

            vox_meta = pq.read_metadata(vox_path)
            if vox_meta.num_rows != n_expected_vox:
                raise ValueError(
                    f"Row count mismatch in {vox_path}. "
                    f"Catalog has {n_expected_vox} voxels, but VOX file has {vox_meta.num_rows} rows."
                )

            round_df = pd.read_parquet(vox_path)
            # Prefix columns with R0, R1, etc.
            round_df.columns = [f"R{r - 1}{col}" for col in round_df.columns]
            all_round_data.append(round_df.reset_index(drop=True))

        merged = pd.concat(all_round_data, axis=1)

        return pd.concat([catalog.reset_index(drop=True), merged], axis=1)


def create_box_info_df_from_parquet(
    parquet_filepath,
    convert_to_photoe=True,
    bias1=48,
    gain1=1.9,
    bias2=100,
    gain2=0.35,
    target_round_indices=None,
):
    """
    Load an amplicon intensity table from a parquet file and optionally convert
    digital-unit (DU) values to photoelectrons (e-).

    Parameters
    ----------
    parquet_filepath : str
        Path to the CAT*.parquet file to read.
    convert_to_photoe : bool, optional
        If True (default), convert signal and background columns from DU to
        photoelectrons using the supplied gain and bias parameters.
    bias1 : float, optional
        ADC bias offset (DU) for channels 1 and 2 (default: 48).
    gain1 : float, optional
        Conversion gain (e-/DU) for channels 1 and 2 (default: 1.9).
    bias2 : float, optional
        ADC bias offset (DU) for channel 3 (default: 100).
    gain2 : float, optional
        Conversion gain (e-/DU) for channel 3 (default: 0.35).
    target_round_indices : Iterable[int] | None, optional
        Optional 0-based round indices to load (e.g., [0] for R0 only).
        If None (default), all rounds are loaded.

    Returns
    -------
    pandas.DataFrame
        DataFrame with one row per amplicon spot. Columns are renamed to the
        compact format ``r<round>c<channel>`` (signal) and ``r<round>c<channel>_bg``
        (background). If ``convert_to_photoe`` is True, signal values are
        ``S_e = S_DU * gain`` and background values are
        ``bg_e = (bg_DU - bias) * gain``.
    """

    # -- read metadata from the first file to get max_round --
    wrapper = ParquetWrapper(parquet_filepath)
    df = wrapper.GetAmpliconTable(round_indices=target_round_indices)
    # max_round = first_wrapper.metadata["Rounds"] - 1

    df.columns = [
        f.replace("_AvgInt", "")
        .replace("R", "r")
        .replace("CH", "c")
        .replace("Bkg", "bg")
        for f in df.columns
    ]

    # -- converting counts to photoelectrons --
    if convert_to_photoe:
        # convert signals columns: S_e = (S_DU - bias__DU) x gain
        for col in df.filter(regex="^r\d+c\d+$").columns:
            if "c3" in col:
                df[col] = (df[col]) * gain2
            else:
                df[col] = (df[col]) * gain1

        # convert bg columns: bg_e = (bg) x gain
        for col in df.filter(regex="^r\d+c\d+_bg").columns:
            if "c3" in col:
                df[col] = (df[col] - bias2) * gain2
            else:
                df[col] = (df[col] - bias1) * gain1

    return df


def calculate_S2N_from_box_info_df(
    df_box_info,
    S2N_type="vxl",
    box_size=27,
    S_col_pattern=r"^r\d+c\d+$",
    bg_col_pattern=r"^r\d+c\d+_bg",
    rn_photoe=(2.3, 2.75),
):
    """
    Replace signal columns in *df_box_info* with per-voxel or per-box-feature
    signal-to-noise ratios (S2N) using a Poisson shot-noise + read-noise model.

    Assumes df_box_info is expressed in photoelectrons.
    If not, S and B should be converted to photoelectrons before calling this function.

    Noise model
    -----------
    For a single voxel::

        S2N_vxl = S / sqrt(S + B + σ_r²)

    For a box of N voxels (integrated feature), the per-voxel signal averages
    over N independent measurements, giving::

        S2N_box = sqrt(N) * S / sqrt(S + B + σ_r²)

    Signal *S* and background *B* must already be expressed in photoelectrons.

    Parameters
    ----------
    df_box_info : pandas.DataFrame
        DataFrame with signal columns matching *S_col_pattern* and corresponding
        background columns named ``<signal_col>_bg``.
    S2N_type : {"vxl", "box_feature"}, optional
        Noise model variant.  ``"vxl"`` (default) computes single-voxel S2N;
        ``"box_feature"`` scales by ``sqrt(box_size)``.
    box_size : int, optional
        Number of voxels in the integration box.  Used only when *S2N_type* is
        ``"box_feature"`` (default 27).
    S_col_pattern : str, optional
        Regex identifying signal columns (default ``r"^r\\d+c\\d+$"``).
    bg_col_pattern : str, optional
        Regex identifying background columns (default ``r"^r\\d+c\\d+_bg"``).
        Not used directly; background column names are constructed as
        ``<signal_col> + "_bg"``.
    rn_photoe : tuple[float, float], optional
        Read-noise standard deviations in photoelectrons as
        ``(rn_default, rn_c4)``.  ``rn_default`` applies to all channels whose
        column name does not contain ``"c4"``; ``rn_c4`` applies to channel 4
        (750 nm).  Default is ``(2.3, 2.75)``.

    Returns
    -------
    pandas.DataFrame
        *df_box_info* with new S2N columns added (``<signal_col>_s2n``).
        Original signal and background columns are preserved unchanged.

    Raises
    ------
    ValueError
        If *S2N_type* is not ``"vxl"`` or ``"box_feature"``.
    ValueError
        If any expected background column is missing from *df_box_info*.
    """
    if S2N_type not in ("vxl", "box_feature"):
        raise ValueError(f"S2N_type must be 'vxl' or 'box_feature', got {S2N_type!r}")

    S_columns = df_box_info.filter(regex=S_col_pattern).columns.tolist()
    if not S_columns:
        return df_box_info

    # Validate all background columns upfront before modifying any data
    missing_bg = [c + "_bg" for c in S_columns if c + "_bg" not in df_box_info.columns]
    if missing_bg:
        raise ValueError(f"Background column(s) not found: {missing_bg}")

    rn_default, rn_c4 = rn_photoe
    # box_feature simplification: N*S / sqrt(N*(S+B+rn²)) = sqrt(N)*S / sqrt(S+B+rn²)
    scale = np.sqrt(box_size) if S2N_type == "box_feature" else 1.0

    # Group columns by read-noise value and apply formula in two vectorised batches
    for rn, cols in [
        (rn_default, [c for c in S_columns if "c4" not in c]),
        (rn_c4, [c for c in S_columns if "c4" in c]),
    ]:
        if not cols:
            continue
        bg_cols = [c + "_bg" for c in cols]
        s2n_cols = [c + "_s2n" for c in cols]
        S = df_box_info[cols].to_numpy(dtype=np.float64)
        B = df_box_info[bg_cols].to_numpy(dtype=np.float64)
        s2n_values = scale * S / np.sqrt(S + B + rn**2)
        df_box_info[s2n_cols] = s2n_values

    return df_box_info


# --------------------------------------------------------------------------------------------------
# -- Feature intensity tables from Parquet files --
# --------------------------------------------------------------------------------------------------
# -- uses the ParquetWrapper class to read CAT, AMP, and VOX files and create dataframes -


def create_vxl_info_df_from_parquet(
    parquet_filepath,
    convert_to_photoe=False,
    bias1=48,
    gain1=1.9,
    bias2=100,
    gain2=0.35,
):
    """
    Load a voxel intensity table from a parquet file and optionally convert
    digital-unit (DU) values to photoelectrons (e-).

    Parameters
    ----------
    parquet_filepath : str
        Path to the CAT*.parquet file to read.
    convert_to_photoe : bool, optional
        If False (default), values are returned in raw DU units.  If True,
        convert signal and background columns from DU to photoelectrons using
        the supplied gain and bias parameters.
    bias1 : float, optional
        ADC bias offset (DU) for channels 1 and 2 (default: 48).
    gain1 : float, optional
        Conversion gain (e-/DU) for channels 1 and 2 (default: 1.9).
    bias2 : float, optional
        ADC bias offset (DU) for channel 3 (default: 100).
    gain2 : float, optional
        Conversion gain (e-/DU) for channel 3 (default: 0.35).

    Returns
    -------
    pandas.DataFrame
        DataFrame with one row per voxel.  Intensity columns are renamed to
        the compact format ``r<round>c<channel>`` (signal) and
        ``r<round>c<channel>_bg`` (background), matching the output structure
        of :func:`create_vxl_info_df_fastvmf`.  Spatial coordinates ``x``,
        ``y``, ``z`` and catalog columns (``VoxelIndex``, ``Mask``,
        ``BlobID``, …) are preserved unchanged.
        If ``convert_to_photoe`` is True, signal values are
        ``S_e = S_DU * gain`` and background values are
        ``bg_e = (bg_DU - bias) * gain``.
    """

    wrapper = ParquetWrapper(parquet_filepath)
    df = wrapper.GetVoxelTable()

    df.columns = [
        f.replace("_AvgInt", "")
        .replace("R", "r")
        .replace("CH", "c")
        .replace("Bkg", "bg")
        for f in df.columns
    ]

    # -- converting counts to photoelectrons --
    if convert_to_photoe:
        # convert signal columns: S_e = S_DU * gain
        for col in df.filter(regex="^r\d+c\d+$").columns:
            if "c3" in col:
                df[col] = (df[col]) * gain2
            else:
                df[col] = (df[col]) * gain1

        # convert bg columns: bg_e = (bg_DU - bias) * gain
        for col in df.filter(regex="^r\d+c\d+_bg").columns:
            if "c3" in col:
                df[col] = (df[col] - bias2) * gain2
            else:
                df[col] = (df[col] - bias1) * gain1

    return df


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


def _parse_round_index(path_or_stem):
    """Extract numeric round index from RND01/Round01 tokens in names or paths."""
    if path_or_stem is None:
        return None

    path_obj = Path(str(path_or_stem))
    filename = path_obj.name

    # Match filename tokens like "RND1", "RND01", "Round_7", "_RND007_", etc.
    match = re.search(
        r"(?:^|[_-])(?:RND|Round)_?0*(\d{1,3})(?:[_-]|\.|$)",
        filename,
        flags=re.IGNORECASE,
    )
    if match is not None:
        return int(match.group(1))

    # Fall back to path segments like "Round1", "Round_01", "RND01", or "RND7".
    for part in reversed(path_obj.parts):
        folder_match = re.match(
            r"^(?:RND|Round)_?0*(\d{1,3})$", part, flags=re.IGNORECASE
        )
        if folder_match is not None:
            return int(folder_match.group(1))

    return None


def create_fov_files_df(well_folder, check_for_vmf=True):
    # NOTE: This function is a major robustness improvement over the archived code.
    # It aggregates VMF, CAT parquet, DAPI, and AMP files in one pass and infers
    # available rounds and FOV metadata instead of depending on a single naming convention.
    parquet_by_idx = {}
    amp_rounds_by_idx = {}
    dapi_by_idx = {}
    vmf_by_idx = {}

    _re_parquet = re.compile(r"^CAT.+\.parquet$", re.IGNORECASE)
    _re_amp = re.compile(r"^AMP.+\.parquet$", re.IGNORECASE)
    _re_dapi = re.compile(r"^FOV.+_405_Nuc\.tif$", re.IGNORECASE)
    amp_round_parse_failures = []

    def _get_cat_round_count(cat_path):
        """Read CAT metadata round count, or None if unavailable."""
        if cat_path is None:
            return None
        try:
            meta = pq.read_metadata(cat_path).metadata or {}
            rounds_raw = meta.get(b"Rounds")
            if rounds_raw is None:
                return None
            return int(rounds_raw.decode())
        except Exception:
            return None

    def _normalize_rounds_for_selection(round_values, expected_round_count=None):
        """Normalize parsed round tokens to 1-based values used by round selection UI.

        Some datasets encode AMP rounds as RND00..RNDNN (0-based), while others
        use RND01..RNDNN (1-based). Downstream scripts select rounds using 1-based
        numbers, so we normalize here to avoid off-by-one targeting.

        If CAT metadata provides an expected round count and parsed AMP rounds are a
        contiguous block with that exact length (for example 2..7 for six rounds),
        we shift the block so it maps to 1..N.
        """
        cleaned = sorted({int(r) for r in round_values if r is not None})
        if not cleaned:
            return []

        if expected_round_count is not None and expected_round_count > 0:
            expected_round_count = int(expected_round_count)
            # Exact 0-based sequence 0..N-1
            if cleaned == list(range(0, expected_round_count)):
                return [r + 1 for r in cleaned]
            # Exact 1-based sequence 1..N
            if cleaned == list(range(1, expected_round_count + 1)):
                return cleaned
            # Contiguous shifted sequence with N rounds, e.g. 2..7 for N=6
            is_contiguous = (cleaned[-1] - cleaned[0] + 1) == len(cleaned)
            if is_contiguous and len(cleaned) == expected_round_count:
                shift = 1 - cleaned[0]
                return [r + shift for r in cleaned]

        # Heuristic: presence of round 0 implies 0-based encoding.
        if 0 in cleaned:
            return [r + 1 for r in cleaned]
        return cleaned

    # -- single directory walk to collect all three file types at once --
    for dirpath, _dirnames, filenames in os.walk(well_folder):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if _re_parquet.match(fname):
                idx = _parse_fov_index(fpath.stem)
                if idx is not None:
                    parquet_by_idx[idx] = fpath
            elif _re_amp.match(fname):
                idx = _parse_fov_index(fpath.stem)
                round_idx = _parse_round_index(fpath)
                if idx is not None and round_idx is not None:
                    amp_rounds_by_idx.setdefault(idx, set()).add(round_idx)
                else:
                    amp_round_parse_failures.append(str(fpath))
            elif _re_dapi.match(fname):
                idx = _parse_fov_index(fpath.stem)
                if idx is not None:
                    dapi_by_idx[idx] = fpath
            elif check_for_vmf and fname.lower().endswith(".vmf"):
                idx = _parse_fov_index(fpath.stem)
                if idx is not None:
                    # keep shallowest path when duplicates exist
                    if idx not in vmf_by_idx or len(fpath.parts) < len(
                        vmf_by_idx[idx].parts
                    ):
                        vmf_by_idx[idx] = fpath

    fov_records = []

    if amp_round_parse_failures:
        print(
            f"Warning: could not parse round token in {len(amp_round_parse_failures)} AMP file(s). "
            f"Example: {amp_round_parse_failures[0]}"
        )

    if vmf_by_idx:
        # -- primary path: build records anchored on VMF files --
        for fov_index, vmf_file in sorted(vmf_by_idx.items()):
            cr = _parse_cr(vmf_file.stem)
            if cr is None:
                print(f"Warning: skipping vmf with unexpected name: {vmf_file.name}")
                continue
            fov_c_str, fov_r_str = cr
            parquet_file = parquet_by_idx.get(fov_index)
            dapi_file = dapi_by_idx.get(fov_index)
            cat_round_count = _get_cat_round_count(parquet_file)
            rounds_available = _normalize_rounds_for_selection(
                amp_rounds_by_idx.get(fov_index, set()),
                expected_round_count=cat_round_count,
            )
            if not rounds_available:
                fallback_round = _parse_round_index(
                    parquet_file
                    if parquet_file is not None
                    else vmf_file
                    if vmf_file is not None
                    else dapi_file
                )
                rounds_available = _normalize_rounds_for_selection(
                    [fallback_round],
                    expected_round_count=cat_round_count,
                )

            round_index = rounds_available[0] if rounds_available else None
            fov_records.append(
                {
                    "FOV": fov_index,
                    "FOV_C": int(fov_c_str),
                    "FOV_R": int(fov_r_str),
                    "round": round_index,
                    "rounds_available": rounds_available,
                    "vmf_path": vmf_file,
                    "parquet_path": parquet_file,
                    "dapi_path": dapi_file,
                }
            )
    else:
        # -- fallback: no VMF files — build records from parquet/dapi files --
        if not check_for_vmf:
            print(
                "Info: VMF search skipped (check_for_vmf=False). Building FOV table from parquet/dapi files."
            )
        else:
            print(
                "Warning: no VMF files found. Building FOV table from parquet/dapi files."
            )

        all_fov_indices = sorted(set(parquet_by_idx) | set(dapi_by_idx) | set(amp_rounds_by_idx))
        for fov_index in all_fov_indices:
            source_file = parquet_by_idx.get(fov_index) or dapi_by_idx.get(fov_index)
            cr = _parse_cr(source_file.stem) if source_file is not None else None
            cat_round_count = _get_cat_round_count(parquet_by_idx.get(fov_index))
            rounds_available = _normalize_rounds_for_selection(
                amp_rounds_by_idx.get(fov_index, set()),
                expected_round_count=cat_round_count,
            )
            if not rounds_available:
                fallback_round = _parse_round_index(source_file)
                rounds_available = _normalize_rounds_for_selection(
                    [fallback_round],
                    expected_round_count=cat_round_count,
                )

            round_index = rounds_available[0] if rounds_available else None
            fov_records.append(
                {
                    "FOV": fov_index,
                    "FOV_C": int(cr[0]) if cr is not None else None,
                    "FOV_R": int(cr[1]) if cr is not None else None,
                    "round": round_index,
                    "rounds_available": rounds_available,
                    "vmf_path": None,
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
