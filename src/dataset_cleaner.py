"""Module 3: Data Hygiene & Lobby Filtering.

Implements strict lobby filtering to remove blowout matches (where raw skill dominates
tactical composition) and outputs sanitized datasets ready for machine learning.
"""

import logging
from pathlib import Path
import sys
from typing import Dict, Tuple
import pandas as pd

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    CLEANED_CSV_PATH,
    CLEANED_PARQUET_PATH,
    COMPOSITION_FEATURES,
    CONTROL_VARIABLE,
    KD_SAFETY_THRESHOLD,
    RAW_CSV_PATH,
    RAW_PARQUET_PATH,
    TARGET_LABEL,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class DatasetCleaner:
    """Cleans and filters transformed Trials match data."""

    def __init__(self, kd_safety_threshold: float = KD_SAFETY_THRESHOLD):
        self.kd_safety_threshold = kd_safety_threshold
        self.required_columns = COMPOSITION_FEATURES + [CONTROL_VARIABLE, TARGET_LABEL]

    def apply_lobby_hygiene_filter(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Applies skill-gap and completeness filters to the dataset.

        Args:
            df: Unfiltered DataFrame of differential match features.

        Returns:
            Tuple of (cleaned_df, filter_summary_stats).
        """
        initial_count = len(df)
        stats = {"initial_matches": initial_count}

        # 1. Missing Value / Incomplete Record Filter
        df_clean = df.dropna(subset=self.required_columns).copy()
        stats["dropped_nulls"] = initial_count - len(df_clean)

        # 2. Skill Gap (Blowout) Filter
        # Drops matches where absolute delta_team_kd exceeds the safety threshold.
        # This isolates lobbies where tactical setup and team synergy actually matter.
        skill_mask = df_clean[CONTROL_VARIABLE].abs() <= self.kd_safety_threshold
        df_filtered = df_clean[skill_mask].copy()
        stats["dropped_blowout_lobbies"] = len(df_clean) - len(df_filtered)
        stats["final_valid_matches"] = len(df_filtered)

        logger.info(
            "Lobby Filtering Complete: %d initial -> %d filtered out (blowouts: %d, nulls: %d) -> %d final",
            stats["initial_matches"],
            stats["dropped_blowout_lobbies"] + stats["dropped_nulls"],
            stats["dropped_blowout_lobbies"],
            stats["dropped_nulls"],
            stats["final_valid_matches"],
        )

        return df_filtered, stats

    def save_unfiltered_dataset(
        self,
        df: pd.DataFrame,
        csv_path: str = str(RAW_CSV_PATH),
        parquet_path: str = str(RAW_PARQUET_PATH),
    ) -> pd.DataFrame:
        """Saves transformed match DataFrame without applying the K/D lobby hygiene filter."""
        df_unfiltered = df.copy()

        # Format column data types
        for col in COMPOSITION_FEATURES:
            if col != "map_hash" and col not in ("delta_ability_reliance", "delta_precision_ratio"):
                if col in df_unfiltered.columns:
                    df_unfiltered[col] = df_unfiltered[col].fillna(0).astype(int)

        if TARGET_LABEL in df_unfiltered.columns:
            df_unfiltered[TARGET_LABEL] = df_unfiltered[TARGET_LABEL].astype(int)
        if "map_hash" in df_unfiltered.columns:
            df_unfiltered["map_hash"] = df_unfiltered["map_hash"].astype(str)

        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        df_unfiltered.to_csv(csv_path, index=False)
        try:
            df_unfiltered.to_parquet(parquet_path, index=False)
        except Exception:
            pass

        logger.info("Saved raw UNFILTERED dataset (%d matches) to:\n  - CSV: %s", len(df_unfiltered), csv_path)
        return df_unfiltered

    def clean_and_export(
        self,
        df: pd.DataFrame,
        csv_path: str = str(CLEANED_CSV_PATH),
        parquet_path: str = str(CLEANED_PARQUET_PATH),
    ) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Cleans transformed match DataFrame and exports to CSV and Parquet formats."""
        cleaned_df, stats = self.apply_lobby_hygiene_filter(df)

        # Ensure correct column types
        for col in COMPOSITION_FEATURES:
            if col != "map_hash" and col not in ("delta_ability_reliance", "delta_precision_ratio"):
                if col in cleaned_df.columns:
                    cleaned_df[col] = cleaned_df[col].fillna(0).astype(int)

        if TARGET_LABEL in cleaned_df.columns:
            cleaned_df[TARGET_LABEL] = cleaned_df[TARGET_LABEL].fillna(0).astype(int)
        if "map_hash" in cleaned_df.columns:
            cleaned_df["map_hash"] = cleaned_df["map_hash"].astype(str)

        # Ensure parent directories exist
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        Path(parquet_path).parent.mkdir(parents=True, exist_ok=True)

        # Save outputs
        cleaned_df.to_csv(csv_path, index=False)
        try:
            cleaned_df.to_parquet(parquet_path, index=False)
        except Exception as e:
            logger.warning("Parquet export skipped (install pyarrow to enable): %s", e)

        logger.info("Saved processed dataset to:\n  - CSV: %s\n  - Parquet: %s", csv_path, parquet_path)
        return cleaned_df, stats
