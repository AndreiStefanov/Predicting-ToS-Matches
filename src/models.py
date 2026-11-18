"""Module 4: Machine Learning & Ablation Study Benchmarking.

Evaluates whether loadout and team composition dictate match outcomes independently
of raw player skill through a controlled ablation study comparing:
- Model A: Pure Composition & Loadout (15 features)
- Model B: Composition + Skill Control (15 features + delta_team_kd)
Using Random Forest and XGBoost classifiers.
"""

import logging
from pathlib import Path
import sys
from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

# Ensure project root is in python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    MODEL_A_FEATURES,
    MODEL_B_FEATURES,
    PROCESSED_CSV_PATH,
    TARGET_LABEL,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class AblationStudyPipeline:
    """Manages training, cross-validation, and benchmarking for Model A and Model B."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.results: Dict[str, Dict[str, float]] = {}

    def prepare_data(
        self, df: pd.DataFrame, test_size: float = 0.2
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Encodes categorical map_hash and splits data into train/test sets."""
        df_encoded = df.copy()

        # One-hot encode map_hash with integer representation (0/1)
        if "map_hash" in df_encoded.columns:
            df_encoded = pd.get_dummies(df_encoded, columns=["map_hash"], drop_first=True, dtype=int)

        X = df_encoded.drop(columns=[TARGET_LABEL, "activity_id"], errors="ignore")
        y = df_encoded[TARGET_LABEL]

        return train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )

    def _get_feature_subset(self, X: pd.DataFrame, feature_names: list) -> pd.DataFrame:
        """Selects features and includes one-hot encoded map columns."""
        cols = [c for c in X.columns if c in feature_names or c.startswith("map_hash_")]
        return X[cols]

    def evaluate_model(
        self,
        clf: Any,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        model_name: str,
    ) -> Dict[str, float]:
        """Fits a classifier, computes performance metrics, and logs results."""
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else y_pred

        metrics = {
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "F1_Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
        }

        self.results[model_name] = metrics
        return metrics

    def run_kfold_cv(
        self,
        clf: Any,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int = 5,
    ) -> Dict[str, float]:
        """Performs Stratified K-Fold Cross Validation."""
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        acc_scores, auc_scores = [], []

        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_val)
            y_prob = clf.predict_proba(X_val)[:, 1] if hasattr(clf, "predict_proba") else y_pred

            acc_scores.append(accuracy_score(y_val, y_pred))
            auc_scores.append(roc_auc_score(y_val, y_prob))

        return {
            "CV_Accuracy_Mean": round(float(np.mean(acc_scores)), 4),
            "CV_Accuracy_Std": round(float(np.std(acc_scores)), 4),
            "CV_ROC_AUC_Mean": round(float(np.mean(auc_scores)), 4),
        }

    def run_ablation_study(self, df: pd.DataFrame) -> pd.DataFrame:
        """Runs the complete ablation benchmark:

        - Model A (Pure Composition) with Random Forest and XGBoost
        - Model B (Composition + Skill Control) with Random Forest and XGBoost
        """
        X_train, X_test, y_train, y_test = self.prepare_data(df)

        models = {
            "RandomForest": RandomForestClassifier(
                n_estimators=150, max_depth=10, random_state=self.random_state, n_jobs=-1
            ),
            "XGBoost": XGBClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.05,
                random_state=self.random_state,
                eval_metric="logloss",
            ),
        }

        records = []

        # Benchmark configurations
        configs = [
            ("Model A (Pure Composition)", MODEL_A_FEATURES),
            ("Model B (Composition + Skill Control)", MODEL_B_FEATURES),
        ]

        for setting_name, feature_list in configs:
            X_tr_sub = self._get_feature_subset(X_train, feature_list)
            X_te_sub = self._get_feature_subset(X_test, feature_list)

            for algo_name, clf in models.items():
                label = f"{setting_name} - {algo_name}"
                logger.info("Evaluating %s...", label)

                metrics = self.evaluate_model(clf, X_tr_sub, X_te_sub, y_train, y_test, label)
                cv_metrics = self.run_kfold_cv(clf, X_tr_sub, y_train)

                row = {
                    "Experiment": setting_name,
                    "Algorithm": algo_name,
                    **metrics,
                    **cv_metrics,
                }
                records.append(row)

        summary_df = pd.DataFrame(records)
        return summary_df


def generate_synthetic_benchmark_dataset(num_samples: int = 1200) -> pd.DataFrame:
    """Generates synthetic match data matching the 15-feature schema for pipeline testing."""
    np.random.seed(42)

    data = {
        "activity_id": np.arange(100000, 100000 + num_samples),
        "map_hash": np.random.choice(["map_javelin4", "map_burnout", "map_endlessvale"], size=num_samples),
        "delta_warlocks": np.random.choice([-2, -1, 0, 1, 2], size=num_samples),
        "delta_hunters": np.random.choice([-2, -1, 0, 1, 2], size=num_samples),
        "delta_titans": np.random.choice([-2, -1, 0, 1, 2], size=num_samples),
        "delta_class_diversity": np.random.choice([-1, 0, 1], size=num_samples),
        "delta_hand_cannons": np.random.choice([-3, -2, -1, 0, 1, 2, 3], size=num_samples),
        "delta_pulse_scouts": np.random.choice([-2, -1, 0, 1, 2], size=num_samples),
        "delta_auto_smg_sidearm": np.random.choice([-2, -1, 0, 1, 2], size=num_samples),
        "delta_snipers": np.random.choice([-2, -1, 0, 1, 2], size=num_samples),
        "delta_shotguns_fusions": np.random.choice([-2, -1, 0, 1, 2], size=num_samples),
        "delta_exotic_weapons": np.random.choice([-2, -1, 0, 1, 2], size=num_samples),
        "delta_premade_clan_pairs": np.random.choice([-2, -1, 0, 1, 2], size=num_samples),
        "delta_ability_reliance": np.round(np.random.normal(0.0, 0.25, size=num_samples), 4),
        "delta_precision_ratio": np.round(np.random.normal(0.0, 0.2, size=num_samples), 4),
        "delta_recent_fireteam_matches": np.random.choice([-1, 0, 1], size=num_samples),
        "delta_team_kd": np.round(np.random.normal(0.0, 0.45, size=num_samples), 4),
    }

    df = pd.DataFrame(data)
    # Probabilistic win label correlated with loadouts and KD
    logit = (
        0.35 * df["delta_hand_cannons"]
        + 0.25 * df["delta_premade_clan_pairs"]
        + 0.20 * df["delta_class_diversity"]
        + 0.85 * df["delta_team_kd"]
        + np.random.normal(0, 0.5, size=num_samples)
    )
    probs = 1 / (1 + np.exp(-logit))
    df[TARGET_LABEL] = (probs > 0.5).astype(int)

    return df


if __name__ == "__main__":
    logger.info("Initializing Ablation Study Pipeline test...")

    # Load from processed CSV or generate test synthetic data
    if PROCESSED_CSV_PATH.exists():
        logger.info("Loading processed dataset from %s", PROCESSED_CSV_PATH)
        match_df = pd.read_csv(PROCESSED_CSV_PATH)
    else:
        logger.info("Processed dataset not found. Generating synthetic benchmarking dataset...")
        match_df = generate_synthetic_benchmark_dataset(num_samples=1500)

    pipeline = AblationStudyPipeline()
    results_table = pipeline.run_ablation_study(match_df)
    print("\n" + "=" * 90)
    print("DESTINY 2 TRIALS OF OSIRIS - ABLATION STUDY BENCHMARK RESULTS")
    print("=" * 90)
    print(results_table.to_string(index=False))
    print("=" * 90 + "\n")
