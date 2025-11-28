"""Model training for race time prediction."""

import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    train_test_split,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
import warnings

warnings.filterwarnings("ignore")

from src.config import MODELS_DIR, PROCESSED_DATA_DIR
from src.feature_engineer import engineer_all_features
from src.heart_rate_analyzer import estimate_threshold_hr


def prepare_training_data(
    activities_df: Optional[pd.DataFrame] = None,
    target_distance: str = "10K",
    apply_overrides: bool = True,
) -> Tuple[
    pd.DataFrame, pd.Series, List[str], Optional[pd.Series], Optional[pd.DataFrame]
]:
    """Prepare training data for a specific race distance.

    Args:
        activities_df: DataFrame with activities (if None, will load from processed data)
        target_distance: Target race distance ("10K", "Half Marathon", "Marathon")
        apply_overrides: Whether to apply manual race overrides (default True)

    Returns:
        Tuple of (X: features DataFrame, y: target Series, feature_names: List[str],
                  groups: Optional[pd.Series], metadata_df: Optional[pd.DataFrame])
    """
    if activities_df is None:
        from src.data_transformer import load_processed_data

        dataframes = load_processed_data()
        activities_df = dataframes.get("activities")
        intervals_df = dataframes.get("intervals")
        hr_zones_df = dataframes.get("hr_zones")
    else:
        from src.data_transformer import load_processed_data

        dataframes = load_processed_data()
        intervals_df = dataframes.get("intervals")
        hr_zones_df = dataframes.get("hr_zones")

    if activities_df is None or activities_df.empty:
        raise ValueError("No activities data available for training")

    # Apply manual race overrides if requested
    if apply_overrides:
        from src.race_overrides import apply_race_overrides

        print("\nApplying manual race overrides to training data...")
        activities_df = apply_race_overrides(activities_df)

    # Engineer all features
    features_df = engineer_all_features(activities_df, intervals_df, hr_zones_df)

    if features_df.empty:
        raise ValueError("Failed to engineer features")

    # Select target variable based on distance
    race_targets = {
        "10K": {
            "target": "best_10k_time",
            "race_id": "race_activity_id_10k",
            "race_date": "race_date_10k",
        },
        "Half Marathon": {
            "target": "best_half_marathon_time",
            "race_id": "race_activity_id_half",
            "race_date": "race_date_half",
        },
        "Marathon": {
            "target": "best_marathon_time",
            "race_id": "race_activity_id_marathon",
            "race_date": "race_date_marathon",
        },
    }

    target_meta = race_targets.get(target_distance)
    if not target_meta:
        raise ValueError(f"Unsupported target distance: {target_distance}")

    target_col = target_meta["target"]
    if target_col not in features_df.columns:
        raise ValueError(
            f"Target variable {target_col} not found for {target_distance}"
        )

    # CRITICAL: Only use NON-RACE activities for training
    non_race_mask = ~features_df.get(
        "is_race", pd.Series([False] * len(features_df), index=features_df.index)
    )

    # Filter to activities that have a target value (best time exists)
    valid_mask = features_df[target_col].notna() & non_race_mask

    if valid_mask.sum() == 0:
        raise ValueError(
            f"No valid training data found for {target_distance}. "
            f"Need non-race activities with target values."
        )

    print(f"  Using {valid_mask.sum()} non-race activities for training")
    print(f"  Target: {target_col} (best race time from race activities)")

    groups: Optional[pd.Series] = None
    if "athlete_id" in features_df.columns:
        groups = features_df.loc[valid_mask, "athlete_id"].fillna("legacy")
        unique_athletes = groups.nunique()
        print(f"  Athletes represented: {unique_athletes}")

    # Select feature columns (exclude metadata and target variables)
    # CRITICAL: Exclude features that directly encode race performance (data leakage)
    exclude_cols = [
        # Metadata
        "activity_id",
        "name",
        "type",
        "start_date",
        "start_date_local",
        "timezone",
        "start_date_dt",
        "athlete_name",
        "athlete_id",  # do not use raw athlete identity as a feature in a global model
        # Target variables
        "best_10k_time",
        "best_half_marathon_time",
        "best_marathon_time",
        # Race identification
        "is_race",
        "race_type",
        "confidence",
        "reasons",
        # Non-numeric IDs / flags
        "gear_id",
        "has_kudoed",
        # PERFORMANCE FEATURES - These directly encode race performance (DATA LEAKAGE!)
        "elapsed_time",  # Time for this activity
        "moving_time",  # Moving time for this activity
        "average_speed",  # Speed for this activity
        "max_speed",  # Max speed for this activity
        "pace_min_per_km",  # Pace for this activity
        "pace_min_per_mile",  # Pace for this activity
        "pace_per_km_squared",  # Derived from pace
        "distance",  # Distance of this activity
        "total_elevation_gain",  # Elevation for this activity
        "elevation_gain_per_km",  # Elevation per km for this activity
        "average_heartrate",  # HR for this activity
        "max_heartrate",  # Max HR for this activity
        "average_cadence",  # Cadence for this activity
        "hr_reserve_pct",  # HR reserve for this activity
        # Interval features from THIS activity (not training history)
        "has_intervals",  # Whether THIS activity has intervals
        "interval_volume_km",  # Interval volume in THIS activity
        "interval_intensity_hr",  # Interval intensity in THIS activity
        "interval_pace_min_per_km",  # Interval pace in THIS activity
        "num_intervals",  # Number of intervals in THIS activity
    ]

    metadata_cols = [
        "activity_id",
        "athlete_id",
        "athlete_name",
        "start_date",
        "start_date_dt",
        target_meta["race_id"],
        target_meta["race_date"],
    ]
    metadata_available = [col for col in metadata_cols if col in features_df.columns]
    metadata_df = (
        features_df.loc[valid_mask, metadata_available].copy()
        if metadata_available
        else None
    )
    if metadata_df is not None:
        rename_map = {}
        if target_meta["race_id"] in metadata_df.columns:
            rename_map[target_meta["race_id"]] = "race_activity_id"
        if target_meta["race_date"] in metadata_df.columns:
            rename_map[target_meta["race_date"]] = "race_date"
        if rename_map:
            metadata_df = metadata_df.rename(columns=rename_map)
        for col in ["activity_id", "athlete_id", "race_activity_id"]:
            if col in metadata_df.columns:
                metadata_df[col] = metadata_df[col].astype(str)
        if "race_date" in metadata_df.columns:
            metadata_df["race_date"] = pd.to_datetime(
                metadata_df["race_date"], errors="coerce"
            )
        metadata_df = metadata_df.reset_index(drop=True)

    # Filter to valid rows first
    X = features_df.loc[valid_mask].copy()
    y = features_df.loc[valid_mask, target_col].copy()

    # Remove excluded columns
    feature_cols = [col for col in X.columns if col not in exclude_cols]
    excluded_found = [col for col in X.columns if col in exclude_cols]
    if excluded_found:
        print(f"  Excluding {len(excluded_found)} columns: {excluded_found[:10]}")
    X = X[feature_cols].copy()

    print(f"  After excluding metadata: {len(X.columns)} columns")

    # Only keep numeric columns (exclude object/string columns)
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric_cols = [col for col in X.columns if col not in numeric_cols]
    if non_numeric_cols:
        print(
            f"  Removed {len(non_numeric_cols)} non-numeric columns: {non_numeric_cols[:5]}{'...' if len(non_numeric_cols) > 5 else ''}"
        )
    X = X[numeric_cols].copy()

    # Remove columns with all NaN values
    before_dropna = len(X.columns)
    X = X.dropna(axis=1, how="all")
    if len(X.columns) < before_dropna:
        print(f"  Removed {before_dropna - len(X.columns)} columns with all NaN values")

    # Fill remaining NaN values with median for numeric columns
    nan_cols = []
    for col in X.columns:
        if X[col].isna().any():
            nan_cols.append(col)
            median_val = X[col].median()
            if pd.notna(median_val):
                X[col] = X[col].fillna(median_val)
            else:
                # If median is NaN (all values are NaN), fill with 0
                X[col] = X[col].fillna(0)
    if nan_cols:
        print(f"  Filled NaN values in {len(nan_cols)} columns with median/0")

    # Ensure no NaN values remain
    if X.isna().any().any():
        # Fill any remaining NaN with 0
        X = X.fillna(0)

    # Remove any columns that still have all NaN or are constant (zero variance)
    before_constant = len(X.columns)
    if len(X) > 0:
        X = X.loc[:, (X != X.iloc[0]).any()]  # Remove constant columns
    if len(X.columns) < before_constant:
        print(
            f"  Removed {before_constant - len(X.columns)} constant columns (zero variance)"
        )

    # Final check: ensure no NaN values
    assert not X.isna().any().any(), "X still contains NaN values after preprocessing"

    print(f"  Final feature count: {len(X.columns)} features")
    print(f"  Features used: {list(X.columns)}")

    # Check for data leakage: verify target column is not in features
    if target_col in X.columns:
        raise ValueError(
            f"DATA LEAKAGE: Target column '{target_col}' found in features!"
        )

    # Check for high correlation with target (potential leakage) - for logging
    if len(X) > 1:
        corr_with_target = X.corrwith(y).abs().sort_values(ascending=False)
        high_corr = corr_with_target[corr_with_target > 0.95]
        if len(high_corr) > 0:
            print(
                f"  WARNING: Features with very high correlation (>0.95) to target: {list(high_corr.index)}"
            )
            print(f"  These might indicate data leakage!")

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    if groups is not None:
        groups = groups.reset_index(drop=True)

    return X, y, list(X.columns), groups, metadata_df


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "gradient_boosting",
    test_size: float = 0.2,
    random_state: int = 42,
    groups: Optional[pd.Series] = None,
    metadata: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Train a model for race time prediction.

    Args:
        X: Feature matrix
        y: Target variable (race time in seconds)
        model_type: Type of model ("linear", "random_forest", "gradient_boosting")
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility

    Returns:
        Dictionary with trained model, metrics, and metadata
    """
    index_array = np.arange(len(X))
    if (
        groups is not None
        and hasattr(groups, "nunique")
        and groups.nunique() > 1
        and len(X) == len(groups)
    ):
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = next(splitter.split(X, y, groups))
    else:
        train_idx, test_idx = train_test_split(
            index_array,
            test_size=test_size,
            random_state=random_state,
            shuffle=True,
        )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Insufficient data for train/test split")

    # Initialize model
    if model_type == "linear":
        # Scale features for linear model to improve conditioning
        model = make_pipeline(StandardScaler(), LinearRegression())
    elif model_type == "random_forest":
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_type == "gradient_boosting":
        model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate metrics
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    # Convert MAE and RMSE to minutes for readability
    train_mae_min = train_mae / 60
    test_mae_min = test_mae / 60
    train_rmse_min = train_rmse / 60
    test_rmse_min = test_rmse / 60

    # Baseline: always predict median training target
    baseline_pred = float(np.median(y_train))
    baseline_test_mae = float(
        mean_absolute_error(y_test, np.full_like(y_test, baseline_pred))
    )
    baseline_test_rmse = float(
        np.sqrt(mean_squared_error(y_test, np.full_like(y_test, baseline_pred)))
    )

    # Feature importance (if available)
    feature_importance = None
    if hasattr(model, "named_steps"):
        # Pipeline case (linear)
        lin = model.named_steps.get("linearregression")
        if lin is not None and hasattr(lin, "coef_"):
            feature_importance = dict(zip(X.columns, np.abs(lin.coef_)))
            feature_importance = dict(
                sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            )
    elif hasattr(model, "feature_importances_"):
        feature_importance = dict(zip(X.columns, model.feature_importances_))
        feature_importance = dict(
            sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        )
    elif hasattr(model, "coef_"):
        # For plain linear regression, if not wrapped
        feature_importance = dict(zip(X.columns, np.abs(model.coef_)))
        feature_importance = dict(
            sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        )

    unique_athletes = int(groups.nunique()) if groups is not None else None

    # Group-wise cross-validation to evaluate generalization across athletes
    cv_results: Optional[Dict[str, float]] = None
    if (
        groups is not None
        and hasattr(groups, "nunique")
        and groups.nunique() > 2
        and len(X) == len(groups)
    ):
        n_splits = int(min(5, groups.nunique()))
        gkf = GroupKFold(n_splits=n_splits)
        cv_scores = cross_val_score(
            model,
            X,
            y,
            cv=gkf,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        cv_results = {
            "cv_mae_seconds_mean": float(-cv_scores.mean()),
            "cv_mae_seconds_std": float(cv_scores.std()),
            "cv_n_splits": n_splits,
        }

    # Check for high-correlation features against target (potential leakage)
    high_corr_features: Optional[List[str]] = None
    if len(X) > 1:
        corr_with_target = X.corrwith(y).abs().sort_values(ascending=False)
        high_corr = corr_with_target[corr_with_target > 0.95]
        if len(high_corr) > 0:
            high_corr_features = list(high_corr.index)
            print(
                f"  WARNING (train_model): Features with very high correlation (>0.95) to target: {high_corr_features}"
            )

    prediction_records: List[Dict[str, Any]] = []
    if metadata is not None and len(metadata) == len(X):
        metadata = metadata.reset_index(drop=True)

        def build_records(indexes, preds, actuals_array, split_label):
            records = []
            for pos, idx in enumerate(indexes):
                if idx >= len(metadata):
                    continue
                meta = metadata.iloc[idx].to_dict()
                activity_date = meta.get("start_date_dt") or meta.get("start_date")
                if pd.notna(activity_date):
                    try:
                        activity_date = pd.to_datetime(activity_date).isoformat()
                    except Exception:
                        activity_date = str(activity_date)
                race_date = meta.get("race_date")
                if pd.notna(race_date):
                    try:
                        race_date = pd.to_datetime(race_date).isoformat()
                    except Exception:
                        race_date = str(race_date)
                record = {
                    "split": split_label,
                    "activity_id": meta.get("activity_id"),
                    "athlete_id": meta.get("athlete_id"),
                    "athlete_name": meta.get("athlete_name"),
                    "activity_date": activity_date,
                    "race_activity_id": meta.get("race_activity_id"),
                    "race_date": race_date,
                    "predicted_seconds": float(preds[pos]),
                    "actual_seconds": float(actuals_array[pos]),
                }
                record["error_seconds"] = (
                    record["predicted_seconds"] - record["actual_seconds"]
                )
                records.append(record)
            return records

        prediction_records.extend(
            build_records(train_idx, y_train_pred, y_train.values, "train")
        )
        prediction_records.extend(
            build_records(test_idx, y_test_pred, y_test.values, "test")
        )

    return {
        "model": model,
        "model_type": model_type,
        "metrics": {
            "train": {
                "mae_seconds": float(train_mae),
                "mae_minutes": float(train_mae_min),
                "rmse_seconds": float(train_rmse),
                "rmse_minutes": float(train_rmse_min),
                "r2": float(train_r2),
            },
            "test": {
                "mae_seconds": float(test_mae),
                "mae_minutes": float(test_mae_min),
                "rmse_seconds": float(test_rmse),
                "rmse_minutes": float(test_rmse_min),
                "r2": float(test_r2),
            },
            "baseline": {
                "mae_seconds": baseline_test_mae,
                "mae_minutes": baseline_test_mae / 60.0,
                "rmse_seconds": baseline_test_rmse,
                "rmse_minutes": baseline_test_rmse / 60.0,
            },
            "cv": cv_results,
        },
        "feature_importance": feature_importance,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "unique_athletes": unique_athletes,
        "feature_names": list(X.columns),
        "predictions": prediction_records,
        "high_corr_features": high_corr_features,
        "test_size": float(test_size),
        "random_state": random_state,
    }


def train_all_models(
    target_distances: List[str] = ["10K", "Half Marathon", "Marathon"],
    model_types: List[str] = ["linear", "random_forest", "gradient_boosting"],
) -> Dict[str, Dict[str, Any]]:
    """Train models for all target distances and model types.

    Args:
        target_distances: List of race distances to train models for
        model_types: List of model types to train

    Returns:
        Dictionary mapping (distance, model_type) to training results
    """
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for distance in target_distances:
        print(f"\n=== Training models for {distance} ===")

        try:
            # Prepare data
            X, y, feature_names, groups, metadata = prepare_training_data(
                target_distance=distance
            )
            print(f"Prepared {len(X)} samples with {len(feature_names)} features")

            for model_type in model_types:
                print(f"\nTraining {model_type} model...")
                try:
                    result = train_model(
                        X,
                        y,
                        model_type=model_type,
                        groups=groups,
                        metadata=metadata,
                    )
                    result["target_distance"] = distance
                    results[(distance, model_type)] = result

                    test_mae_min = result["metrics"]["test"]["mae_minutes"]
                    test_r2 = result["metrics"]["test"]["r2"]
                    baseline_mae_min = result["metrics"]["baseline"]["mae_minutes"]

                    print(
                        f"  Test MAE: {test_mae_min:.2f} minutes "
                        f"(baseline: {baseline_mae_min:.2f} minutes)"
                    )
                    print(f"  Test R²: {test_r2:.3f}")

                except Exception as e:
                    print(f"  Error training {model_type}: {e}")
                    continue

        except Exception as e:
            print(f"Error preparing data for {distance}: {e}")
            continue

    return results


def save_model(
    model_result: Dict[str, Any],
    threshold_hr: Optional[float] = None,
) -> Path:
    """Save a trained model to disk.

    Args:
        model_result: Result dictionary from train_model()
        threshold_hr: Threshold HR used (if applicable)

    Returns:
        Path to saved model file
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    distance = model_result["target_distance"]
    model_type = model_result["model_type"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create model filename
    model_filename = f"{distance.replace(' ', '_')}_{model_type}_{timestamp}.pkl"
    model_path = MODELS_DIR / model_filename

    # Prepare metadata
    metadata = {
        "model_type": model_type,
        "target_distance": distance,
        "threshold_hr": threshold_hr,
        "training_date": datetime.now().isoformat(),
        "metrics": model_result["metrics"],
        "feature_names": model_result["feature_names"],
        "feature_importance": model_result.get("feature_importance"),
        "n_train": model_result["n_train"],
        "n_test": model_result["n_test"],
        "unique_athletes": model_result.get("unique_athletes"),
        "high_corr_features": model_result.get("high_corr_features"),
        "train_config": {
            "test_size": model_result.get("test_size"),
            "random_state": model_result.get("random_state"),
        },
    }

    # Save model and metadata
    model_data = {
        "model": model_result["model"],
        "metadata": metadata,
    }

    with open(model_path, "wb") as f:
        pickle.dump(model_data, f)

    # Also save metadata as JSON for easy inspection
    metadata_path = model_path.with_suffix(".json")
    # Convert numpy types to native Python types for JSON
    json_metadata = json.loads(json.dumps(metadata, default=str))
    with open(metadata_path, "w") as f:
        json.dump(json_metadata, f, indent=2)

    print(f"Saved model to {model_path}")
    return model_path


def load_model(model_path: Path) -> Dict[str, Any]:
    """Load a trained model from disk.

    Args:
        model_path: Path to model file

    Returns:
        Dictionary with model and metadata
    """
    with open(model_path, "rb") as f:
        model_data = pickle.load(f)

    return model_data


def get_best_models(results: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Get the best model for each distance based on test R².

    Args:
        results: Dictionary of training results from train_all_models()

    Returns:
        Dictionary mapping distance to best model result
    """
    best_models: Dict[str, Dict[str, Any]] = {}

    distances = set([dist for dist, _ in results.keys()])

    for distance in distances:
        distance_results = {(d, m): r for (d, m), r in results.items() if d == distance}

        if not distance_results:
            continue

        # Find best model by test R²
        best_key = max(
            distance_results.keys(),
            key=lambda k: distance_results[k]["metrics"]["test"]["r2"],
        )
        best_models[distance] = distance_results[best_key]

    return best_models
