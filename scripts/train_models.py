#!/usr/bin/env python3
"""Script to train race prediction models."""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_trainer import train_all_models, save_model, get_best_models
from src.heart_rate_analyzer import estimate_threshold_hr
from src.data_transformer import load_processed_data
from src.config import MODEL_HISTORY_DIR

TARGET_DISTANCE_KM = {
    "10K": 10.0,
    "Half Marathon": 21.0975,
    "Marathon": 42.195,
}


def main():
    """Train models for all race distances."""
    print("=" * 60)
    print("Training Race Prediction Models")
    print("=" * 60)

    # Load data and estimate threshold HR
    print("\n1. Loading processed data...")
    dataframes = load_processed_data()
    activities_df = dataframes.get("activities")

    if activities_df is None or activities_df.empty:
        print("ERROR: No activities data found. Please run data transformation first.")
        return

    print(f"   Loaded {len(activities_df)} activities")

    print("\n2. Estimating threshold HR...")
    threshold_hr = estimate_threshold_hr(activities_df)
    if threshold_hr:
        print(f"   Estimated threshold HR: {threshold_hr:.0f} bpm")
    else:
        print("   Warning: Could not estimate threshold HR (no race data)")

    print("\n3. Training models...")
    results = train_all_models(
        target_distances=["10K", "Half Marathon", "Marathon"],
        model_types=["linear", "random_forest", "gradient_boosting"],
    )

    if not results:
        print("ERROR: No models were successfully trained.")
        return

    print("\n4. Selecting best models...")
    best_models = get_best_models(results)

    print("\n5. Saving models...")
    saved_models = []
    for distance, result in best_models.items():
        model_path = save_model(result, threshold_hr)
        saved_models.append((distance, model_path))
        print(f"   {distance}: {model_path.name}")
        history_path = save_history_record(distance, result, threshold_hr)
        print(f"   ↳ Saved training history: {history_path.name}")

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print("\nBest Models Summary:")
    for distance, result in best_models.items():
        metrics = result["metrics"]["test"]
        print(f"\n{distance}:")
        print(f"  Model: {result['model_type']}")
        print(f"  Test MAE: {metrics['mae_minutes']:.2f} minutes")
        print(f"  Test RMSE: {metrics['rmse_minutes']:.2f} minutes")
        print(f"  Test R²: {metrics['r2']:.3f}")

    print(f"\nAll models saved to: {PROJECT_ROOT / 'data' / 'models'}")
    print(f"History records saved to: {MODEL_HISTORY_DIR}")


def save_history_record(
    distance: str, result: Dict[str, Any], threshold_hr: Any
) -> Path:
    """Persist training metadata and predictions to history JSON."""
    MODEL_HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    slug = f"{timestamp}_{distance.replace(' ', '').lower()}_{result['model_type']}"
    history_path = MODEL_HISTORY_DIR / f"{slug}.json"

    predictions: List[Dict[str, Any]] = result.get("predictions", [])
    athlete_summary = summarize_predictions_by_athlete(predictions)

    target_distance_km = TARGET_DISTANCE_KM.get(distance)

    record = {
        "id": slug,
        "trained_at": datetime.utcnow().isoformat(),
        "target_distance": distance,
        "target_distance_km": target_distance_km,
        "model_type": result["model_type"],
        "threshold_hr": threshold_hr,
        "metrics": result["metrics"],
        "n_train": result["n_train"],
        "n_test": result["n_test"],
        "unique_athletes": result.get("unique_athletes"),
        "feature_names": result["feature_names"],
        "predictions": predictions,
        "athlete_summary": athlete_summary,
    }

    with open(history_path, "w") as f:
        json.dump(record, f, indent=2)

    return history_path


def summarize_predictions_by_athlete(predictions: List[Dict[str, Any]]):
    summary = {}
    for entry in predictions:
        athlete_id = entry.get("athlete_id") or "unknown"
        athlete_name = entry.get("athlete_name") or ""
        error = abs(entry.get("error_seconds") or 0)
        rec = summary.setdefault(
            athlete_id,
            {
                "athlete_id": athlete_id,
                "athlete_name": athlete_name,
                "count": 0,
                "mae_seconds": 0.0,
            },
        )
        rec["count"] += 1
        rec["mae_seconds"] += error

    for rec in summary.values():
        if rec["count"]:
            rec["mae_seconds"] = rec["mae_seconds"] / rec["count"]
    return list(summary.values())


if __name__ == "__main__":
    main()
