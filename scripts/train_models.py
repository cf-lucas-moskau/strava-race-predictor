#!/usr/bin/env python3
"""Script to train race prediction models."""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_trainer import train_all_models, save_model, get_best_models
from src.heart_rate_analyzer import estimate_threshold_hr
from src.data_transformer import load_processed_data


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


if __name__ == "__main__":
    main()

