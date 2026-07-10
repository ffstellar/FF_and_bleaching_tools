import os
import glob
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

import os
import glob
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import tifffile
import time


class ParquetWrapper:
    def __init__(self, parquet_path: str):
        """
        :param parquet_path: Full path to the Catalog .parquet file
                             (e.g., 'D:/Data/CAT001_C039_R029.parquet')
        """
        self.parquet_path = parquet_path
        self.directory = os.path.dirname(parquet_path)
        self.peak_mask = 0xF0  # Bits 4, 5, 6, 7

        # Parse filename components
        # CAT001_C039_R029 -> id_part='001', coord_suffix='C039_R029'
        stem = os.path.splitext(os.path.basename(parquet_path))[0]
        first_underscore = stem.find("_")
        if first_underscore != -1:
            self.id_part = (
                stem[3:first_underscore]
                if stem.startswith("CAT")
                else stem[:first_underscore]
            )
            self.coord_suffix = stem[first_underscore + 1 :]
        else:
            raise ValueError(
                f"Filename {stem} does not match expected CATxxx_Coord structure."
            )

        # Load metadata immediately to determine the number of rounds
        self.metadata = self.get_metadata()
        self.num_rounds = self.metadata.get("Rounds", 0)
        self.rounds = list(range(1, self.num_rounds + 1))

    @staticmethod
    def vmf_to_catalog(parquet_path: str) -> str:
        return parquet_path

    @staticmethod
    def vmf_to_amplicon(parquet_path: str, round_id: int) -> str:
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
        cat_path = self.vmf_to_catalog(self.parquet_path)
        if not os.path.exists(cat_path):
            raise FileNotFoundError(f"Catalog file missing: {cat_path}")

        meta_obj = pq.read_metadata(cat_path).metadata
        metadata = {k.decode(): v.decode() for k, v in meta_obj.items()}
        for key in ["Width", "Height", "Depth", "Channels", "Rounds"]:
            if key in metadata:
                metadata[key] = int(metadata[key])
        return metadata

    def GetAmpliconTable(self) -> pd.DataFrame:

        cat_path = self.vmf_to_catalog(self.parquet_path)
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
        print(f"N peaks identified in catalog: {n_expected_peaks}")

        all_round_data = []

        for r in self.rounds:
            amp_path = self.vmf_to_amplicon(self.parquet_path, r)
            if not os.path.exists(amp_path):
                raise FileNotFoundError(
                    f"Amplicon file missing for round {r}: {amp_path}"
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


if __name__ == "__main__":

    # Example Catalog parquet path
    PARQUET_INPUT = r"L:\BoxMethod\a5moonshot\Run01\A1\Pipeline\Analysis Group\Region\CAT001_C039_R029.parquet"

    # Initialize Wrapper
    wrapper = ParquetWrapper(PARQUET_INPUT)
    print(f"Loaded Metadata: {wrapper.metadata}")

    # Amplicon Intensity / Bkg Table
    t0 = time.perf_counter_ns()
    df = wrapper.GetAmpliconTable()
    print(f"Amplicon table built in {(time.perf_counter_ns() - t0) / 1000000.0:.2f} ms")
    csv_out = os.path.basename(PARQUET_INPUT).replace(".parquet", "_Amplicons.csv")
    df.to_csv(csv_out, index=False)
    print(df.head())
