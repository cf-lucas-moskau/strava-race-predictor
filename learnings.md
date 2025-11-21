# ML Training Learnings: Debugging Data Leakage

## Session: November 21, 2024 - "Fixing Perfect R² Scores"

### Initial Problem

The ML models were showing **perfect scores** (R² = 1.000, MAE = 0 minutes) for all race predictions:

- 10K: Test MAE 0.00 minutes, R² = 1.000
- Half Marathon: Test MAE 0.00 minutes, R² = 1.000
- Marathon: Test MAE 0.00 minutes, R² = 1.000

This screamed: **"I'm accidentally giving the model the answer!"**

### Root Causes Discovered

Through systematic debugging, we identified **four distinct data leakage problems**:

---

## Problem 1: All Target Values Were Identical

### What We Found

```python
best_10k_time: Range: 2082s - 2082s  # ALL THE SAME!
best_half_marathon_time: Range: 4838s - 4838s  # ALL THE SAME!
best_marathon_time: Range: 9629s - 9629s  # ALL THE SAME!
```

Every single activity had the exact same target value. The model was just predicting a constant.

### Why It Happened

In `feature_engineer.py`, the target assignment logic was:

```python
# Get the best race time for this distance
best_time = type_races["moving_time"].min()

# Set this value for ALL activities
df[target_col] = best_time  # ❌ Sets same value everywhere!
```

This assigned one global "best time" to every activity, making the prediction trivial.

### How We Fixed It

Changed to a **"next race" strategy**:

```python
# For each race, assign its time to training activities in the preceding 90 days
for _, race in type_races.iterrows():
    race_date = race["start_date_dt"]
    race_time = race["moving_time"]

    # Find activities in the 90 days before this race
    lookback_start = race_date - pd.Timedelta(days=90)

    # Only assign to NON-RACE activities
    preceding_activities = df[
        (df["start_date_dt"] >= lookback_start)
        & (df["start_date_dt"] < race_date)
        & (df["is_race"] != True)
    ]

    # This race's time becomes the target for these training activities
    for idx in preceding_activities.index:
        df.at[idx, target_col] = race_time
```

**Result**: Target values now varied (34.7-51.6 min for 10K instead of all 34.7 min).

---

## Problem 2: Performance Features Leaked Into Training

### What We Found

The debug script revealed:

```
⚠️  WARNING: Found 10 performance features that should be excluded:
  - elapsed_time
  - moving_time
  - average_speed
  - pace_min_per_km
  - distance
  - average_heartrate
```

These features **directly encode race performance**. If you're predicting race time and you include the race's `moving_time` as a feature, the model just learns `target = moving_time`.

### Why It Happened

The exclusion list in `prepare_training_data()` wasn't being applied correctly - features were defined but the DataFrame still contained them.

### How We Fixed It

Expanded and properly applied the exclusion list:

```python
exclude_cols = [
    # PERFORMANCE FEATURES - These directly encode race performance (DATA LEAKAGE!)
    "elapsed_time",  # Time for this activity
    "moving_time",  # Moving time for this activity
    "average_speed",  # Speed for this activity
    "max_speed",
    "pace_min_per_km",  # Pace for this activity
    "pace_min_per_mile",
    "distance",  # Distance of this activity
    "total_elevation_gain",
    "average_heartrate",  # HR for this activity
    "max_heartrate",
    # ... metadata and targets ...
]

# Actually filter them out
feature_cols = [col for col in X.columns if col not in exclude_cols]
X = X[feature_cols].copy()
```

Added verification to confirm exclusions worked:

```python
excluded_found = [col for col in X.columns if col in exclude_cols]
if excluded_found:
    print(f"  Excluding {len(excluded_found)} columns: {excluded_found[:10]}")
```

---

## Problem 3: Temporal Split Created Severe Imbalance

### What We Found

Analysis revealed the temporal train/test split was backwards:

```
Training set (older): 151 samples (20%)  ← Too small!
Test set (newer): 601 samples (80%)      ← Too large!
```

Additionally, fitness changed over time:

- Training set: avg pace 5.98 min/km (slower)
- Test set: avg pace 5.32 min/km (faster)

Training on slow data, testing on fast data = poor generalization.

### Why It Happened

We used an 80/20 temporal split by TIME, but the older activities were sparse:

```python
# This created the imbalance:
split_idx = int(len(X) * (1 - test_size))  # 80% by count
X_train, X_test = X.iloc[split_idx:], X.iloc[:split_idx]
```

But activities weren't evenly distributed over time - more recent activities meant 80% by count was only 20% by time.

### How We Fixed It

Switched from temporal split to **random split**:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state, shuffle=True
)
```

**Why random is better here**: We're predicting "what will my next race time be given my training state", not "predict the future". Random split ensures train and test have similar distributions and avoids issues with fitness changes over time.

---

## Problem 4: Indirect Leakage Through Rolling Features

### What We Found

Even after excluding direct performance features, correlations were still suspiciously high. The issue: **rolling features included race activities**.

**Example of indirect leakage**:

- Day 0: Training run
- Day 15: **Race** (10K in 35 min, pace 3.50 min/km)
- Day 20: Training run (target = 35 min from Day 15 race)
  - Its `avg_pace_30d` **includes** the Day 15 race's 3.50 min/km pace
  - Model learns: if avg_pace_30d ≈ 3.50 → predict 35 min
  - This is leakage! The race performance leaks into training features.

### Why It Happened

The rolling feature calculation included ALL activities:

```python
# Old code - included races in rolling calculations
recent_activities = df[
    (df["start_date_dt"] > cutoff_date)
    & (df["start_date_dt"] < activity_date)
]  # ❌ Includes race activities!
```

### How We Fixed It

Exclude race activities from rolling calculations:

```python
# New code - only use training activities for rolling features
is_race_col = df.get("is_race", pd.Series([False] * len(df), index=df.index))
recent_activities = df[
    (df["start_date_dt"] > cutoff_date)
    & (df["start_date_dt"] < activity_date)
    & (is_race_col != True)  # ✓ Exclude races!
]
```

This ensures training load features (`avg_pace_30d`, `volume_km_90d`, etc.) only reflect **training** performance, not race performance.

---

## Debugging Approach

### Tools We Built

1. **`debug_training.py`**: Systematic script to check:

   - Target value distribution (are they all the same?)
   - Correlation analysis (perfect correlation = leakage)
   - Feature presence verification (are excluded features still there?)
   - Sample data inspection

2. **`analyze_predictions.py`**: Higher-level analysis:
   - Race history timeline
   - Target assignment patterns
   - Temporal distribution of activities
   - Train/test split characteristics

### Key Debugging Techniques

1. **Check target variance first**: If all targets are identical, you have a constant prediction problem.

2. **Correlation analysis**: Features with >0.95 correlation to target are red flags.

3. **Verify exclusions**: Don't assume excluded features are gone - check!

4. **Inspect sample data**: Look at actual values to understand what the model sees.

5. **Temporal analysis**: Check if train/test split creates distribution shift.

---

## Final Results

After fixing all four issues:

| Distance          | Model             | Test MAE       | Test R² | Status                       |
| ----------------- | ----------------- | -------------- | ------- | ---------------------------- |
| **Half Marathon** | Gradient Boosting | 0.33 min (20s) | 0.835   | ✅ Excellent                 |
| **10K**           | Gradient Boosting | 0.24 min (14s) | 0.966   | ✅ Very Good                 |
| **Marathon**      | Random Forest     | 0.00 min       | 1.000   | ⚠️ Only 2 races (memorizing) |

### Interpretation

- **Half Marathon**: Can predict within ~20 seconds. R² of 0.835 is excellent for real-world data.
- **10K**: Predicts within ~14 seconds. R² of 0.966 is strong, slight overfitting possible but acceptable.
- **Marathon**: Perfect score because only 2 races in dataset (172.5 min and 160.5 min). Model just memorizes which training pattern → which of the 2 values. Need more race data.

### Features Used (34 total)

**Training volume**:

- `volume_km_7d`, `volume_km_14d`, `volume_km_30d`, `volume_km_90d`
- `volume_time_7d`, `volume_time_14d`, `volume_time_30d`, `volume_time_90d`

**Training pace** (from NON-race activities only):

- `avg_pace_7d`, `avg_pace_14d`, `avg_pace_30d`, `avg_pace_90d`

**Training consistency**:

- `num_runs_7d`, `num_runs_14d`, `num_runs_30d`, `num_runs_90d`

**Long runs**:

- `long_run_distance_7d`, `long_run_distance_14d`, `long_run_distance_30d`, `long_run_distance_90d`

**Heart rate**:

- `avg_hr_7d`, `avg_hr_14d`, `avg_hr_30d`, `avg_hr_90d`

**Context**:

- `day_of_week`, `month`, `season`, `is_weekend`

---

## Key Learnings

### 1. Data Leakage Can Be Subtle

Direct leakage (including the target in features) is easy to catch. **Indirect leakage** (race performance influencing rolling features) is much harder to spot.

### 2. Perfect Scores Are Always Suspicious

In real-world prediction problems, R² = 1.000 almost always means something is wrong. Real data has noise!

### 3. Verify Your Assumptions

Just because you wrote code to exclude features doesn't mean they're actually excluded. Check!

### 4. Target Assignment Strategy Matters

How you define the target fundamentally shapes what the model learns:

- "Best time ever" → learns nothing (all values same)
- "Next race time" → learns progression (realistic)

### 5. Think About Causality

Ask: "Could this feature value be known BEFORE the race?" If no, it's leakage.

- `moving_time` of the race → NO (that's what we're predicting!)
- `avg_pace_30d` from training → YES (we know past training)
- `avg_pace_30d` including the race → NO (indirect leakage!)

### 6. Random vs Temporal Split Depends on Use Case

- **Temporal split**: For "predict the future" problems where data distribution changes over time
- **Random split**: For "learn a relationship" problems where you want representative train/test distributions
- Our case: "Given training state, predict next race" → random split is better

### 7. Small Sample Sizes Amplify Issues

With only 2 marathons, the model has nothing to generalize from. It either memorizes perfectly or fails completely. More data is critical for robust models.

---

## Tools for Preventing Data Leakage

### Checklist Before Training

- [ ] Target values have reasonable variance (not all the same)
- [ ] No features with >0.95 correlation to target
- [ ] Performance features from current activity excluded
- [ ] Rolling features don't include future information or race performance
- [ ] Train/test split creates similar distributions
- [ ] Sample data looks reasonable (manually inspect a few rows)

### Code Patterns

**Good - Exclude current activity from rolling features**:

```python
recent_activities = df[
    (df["start_date_dt"] < activity_date)  # Only past
    & (df["is_race"] != True)  # Only training
]
```

**Bad - Includes current activity**:

```python
recent_activities = df[
    (df["start_date_dt"] <= activity_date)  # Includes current!
]
```

**Good - Explicit exclusion verification**:

```python
exclude_cols = [...]
X = X[[col for col in X.columns if col not in exclude_cols]]
assert not any(col in X.columns for col in exclude_cols)
```

**Good - Leakage detection**:

```python
corr_with_target = X.corrwith(y).abs()
high_corr = corr_with_target[corr_with_target > 0.95]
if len(high_corr) > 0:
    print(f"WARNING: Possible leakage: {high_corr}")
```

---

## Future Improvements

1. **More race data**: Especially marathons (currently only 2). Need 10+ for robust training.

2. **Feature importance analysis**: Which features actually drive predictions? Are the right ones important?

3. **Cross-validation**: Use k-fold CV for more robust performance estimates.

4. **Temporal validation**: Despite using random split, test on a held-out recent time period to verify the model generalizes to "future" races.

5. **Manual race verification**: Allow manual tagging/untagging of races to improve training data quality.

6. **Interval-specific features**: Currently using basic training volume/pace. Add features for interval intensity at specific HR zones (original project goal).

---

## Conclusion

Data leakage debugging requires:

- **Systematic investigation** (don't guess - measure!)
- **Multiple perspectives** (correlations, samples, distributions)
- **Causal thinking** (what causes what?)
- **Verification** (trust but verify your code)

The journey from R² = 1.000 (perfect but wrong) to R² = 0.835 (imperfect but real) represents actual learning!

---

## Session: November 21, 2024 (Part 2) - "Manual Race Tagging"

### Problem

The automated race identification algorithm works well, but it's not perfect. Sometimes activities get:

- **Falsely identified as races** (e.g., hard training runs that happen to be at race distance)
- **Missed as races** (e.g., actual races that don't fit the pattern)

Bad training data → bad models. We need a way to **manually override** the automated race detection.

### Solution Implemented

Created a manual race tagging system that allows users to:

1. **Remove activities from "Identified Races"** list in the dashboard
2. **Mark activities as NOT races** even if the algorithm detected them
3. **Persist these overrides** across sessions and re-transformations

### Implementation Details

#### 1. Race Overrides Module (`src/race_overrides.py`)

Created a new module to manage manual overrides:

```python
# Stores overrides in data/race_overrides.json
{
  "marked_as_race": ["activity_id_1", "activity_id_2"],
  "marked_as_not_race": ["activity_id_3", "activity_id_4"]
}
```

Key functions:

- `mark_activity_as_race(activity_id)` - Manually mark as race
- `mark_activity_as_not_race(activity_id)` - Manually unmark as race
- `apply_race_overrides(activities_df)` - Apply overrides to DataFrame
- `get_override_status(activity_id)` - Check override status

#### 2. Backend API Endpoint (`web/app.py`)

Added new endpoint:

```python
@app.route("/api/mark-race", methods=["POST"])
def mark_race():
    # Receives: { activity_id, is_race }
    # Calls: mark_activity_as_race() or mark_activity_as_not_race()
    # Returns: success message
```

#### 3. Data Transformer Integration

Modified `transform_all_activities()` to apply overrides:

```python
def transform_all_activities(apply_manual_overrides: bool = True):
    # ... existing transformation logic ...

    # Apply manual race overrides if requested
    if apply_manual_overrides:
        activities_df = apply_race_overrides(activities_df)
        stats["races_identified"] = activities_df["is_race"].sum()

    return dataframes
```

#### 4. Dashboard UI Updates (`web/templates/dashboard.html`)

Updated the "Identified Races" table:

**Before**:

```html
<tr onclick="inspectActivity(race.id)">
  <td>Name</td>
  <td>Distance</td>
  <td>Type</td>
</tr>
```

**After**:

```html
<tr>
  <td onclick="inspectActivity(race.id)">Name</td>
  <td>Distance</td>
  <td>Type</td>
  <td>
    <button class="remove-race-btn" onclick="unmarkRace(race.id, event)">
      ❌ Remove
    </button>
  </td>
</tr>
```

JavaScript function:

```javascript
function unmarkRace(activityId, event) {
  event.stopPropagation(); // Don't trigger row click

  if (confirm("Mark this activity as NOT a race?")) {
    fetch("/api/mark-race", {
      method: "POST",
      body: JSON.stringify({ activity_id: activityId, is_race: false }),
    }).then((response) => {
      alert("Activity unmarked. Re-transform to apply changes.");
      loadRacesData(); // Refresh table
    });
  }
}
```

#### 5. CSS Styling (`web/static/style.css`)

Added styling for remove button:

```css
.remove-race-btn {
  background-color: #ff4444;
  color: white;
  border: none;
  padding: 5px 12px;
  border-radius: 4px;
  cursor: pointer;
  transition: background-color 0.2s;
}

.remove-race-btn:hover {
  background-color: #cc0000;
}
```

### User Workflow

1. **View identified races** in dashboard
2. **Click "❌ Remove"** on activities that aren't actually races
3. **Confirm the action**
4. **Re-transform activities** to apply changes
5. **Re-train models** with improved data

### Why This Matters

**Better training data = better models**:

- Removes false positives from race dataset
- Ensures target variables (`best_10k_time`, etc.) are based on actual races
- Allows user to leverage domain knowledge the algorithm doesn't have

### Data Persistence

Manual overrides are stored in `data/race_overrides.json` and:

- ✓ Persist across sessions
- ✓ Apply automatically when transforming data
- ✓ Can be version controlled (if desired)
- ✓ Can be manually edited if needed

### Future Enhancements

1. **Add ability to mark non-races AS races** (currently only supports unmarking)
2. **Show override status in UI** (e.g., badge showing "Manually tagged")
3. **Bulk operations** (select multiple activities to unmark)
4. **Undo functionality** (revert recent overrides)
5. **Export/import overrides** (share tagging across devices)

### Key Learning

**Human-in-the-loop ML is powerful**: Combining automated detection with manual correction creates a system that's:

- More accurate than pure automation
- More scalable than pure manual tagging
- Continuously improvable as edge cases are discovered

This pattern applies to many ML problems where perfect automation is hard but human expertise is available.

---

## Session: November 21, 2024 (Part 3) - "UX Improvements for Manual Tagging"

### Problems with Initial Implementation

After implementing manual race tagging, usability issues emerged:

1. **Double confirmation annoyance**: Users had to click twice per activity (button + confirm dialog) - tedious for bulk operations
2. **Limited pagination**: Only 20 races visible, requiring search for others
3. **No visual feedback**: Removed races remained visible until page reload
4. **Overrides not applied on dashboard**: Even after transforming, manually unmarked races still appeared

### Root Cause Analysis

**Problem 4** was the critical issue. The test script revealed:

```bash
Activities with 'NOT race' override present: 2
Overridden activities:
    activity_id    name               is_race  race_type
12  16330859381   10k Tempo...        True     10K        # Still True!
25  16244183460   Bislett 10k DNF...  True     5K         # Still True!
```

The overrides were saved but **not applied when loading data for the dashboard**.

**Why?** The overrides were only applied during `transform_all_activities()`, but the dashboard loaded pre-transformed data from CSV files without reapplying overrides.

### Solutions Implemented

#### 1. Removed Confirmation Dialog

```javascript
// Before:
if (!confirm("Are you sure...")) return;

// After:
// Just do it! One click.
```

**Result**: Single-click removal, much faster for bulk operations.

#### 2. Added Flexible Pagination

```html
<select id="races-per-page" onchange="updateRacesDisplay()">
  <option value="20">20 races</option>
  <option value="50">50 races</option>
  <option value="100" selected>100 races</option>
  <option value="all">All races</option>
</select>
```

**Result**: Users can see up to all races at once.

#### 3. Optimistic UI Update

```javascript
// Immediately fade out the row
row.style.opacity = "0.5";

// On success: remove from DOM
row.remove();

// On error: restore opacity
row.style.opacity = "1";
```

**Result**: Instant feedback, removed races disappear immediately.

#### 4. Apply Overrides on Every Load (Critical Fix!)

**The Problem**: Overrides were persisted to `race_overrides.json` but not applied when loading data:

```python
# web/app.py - BEFORE
@app.route("/api/dashboard-data")
def dashboard_data():
    dataframes = load_processed_data()  # ❌ Loads from CSV without overrides
    return jsonify(dataframes)

@app.route("/api/activity-list")
def activity_list():
    activities_df = dataframes["activities"]  # ❌ No overrides applied
    return jsonify(activities)
```

**The Fix**: Apply overrides on **every API call that returns activities**:

```python
# web/app.py - AFTER
@app.route("/api/dashboard-data")
def dashboard_data():
    dataframes = load_processed_data()

    # ✓ Apply overrides before returning
    if "activities" in dataframes:
        from src.race_overrides import apply_race_overrides
        dataframes["activities"] = apply_race_overrides(dataframes["activities"])

    return jsonify(dataframes)

@app.route("/api/activity-list")
def activity_list():
    activities_df = dataframes["activities"]

    # ✓ Apply overrides before returning
    from src.race_overrides import apply_race_overrides
    activities_df = apply_race_overrides(activities_df)

    return jsonify(activities)
```

**Why this works**:

- Overrides are stored separately from processed data
- CSV files contain the "base" transformed data
- Overrides are applied **in-memory** when data is loaded for display
- No need to re-transform after every override change

#### 5. Added Debug Logging

Enhanced `apply_race_overrides()` with verbose logging:

```python
print(f"\n=== Applying Race Overrides ===")
print(f"Marked as NOT race: {len(overrides['marked_as_not_race'])} activities")
if overrides["marked_as_not_race"]:
    print(f"NOT race IDs: {list(overrides['marked_as_not_race'])[:10]}...")
    # ... apply overrides ...
    print(f"✓ Applied: {count} activities marked as NOT races")
    print(f"  Examples: {changed_names}")
```

**Result**: Easy to verify overrides are working by checking terminal output.

### Architecture Decision: In-Memory vs. Re-Transform

**Two approaches considered**:

1. **Re-transform everything** when overrides change (expensive, slow)
2. **Apply overrides in-memory** when loading data (fast, scalable)

We chose **option 2** because:

- Transformation is slow (processes 1000+ activities)
- Overrides are lightweight (just flipping boolean flags)
- Users can make multiple overrides quickly
- Data freshness: dashboard always shows current overrides

**Trade-off**: If transformation logic changes, you must re-transform. But for just tagging races, in-memory is perfect.

### User Workflow (Improved)

**Before**:

1. Click "❌ Remove" → confirm dialog → OK
2. Alert: "You need to re-transform"
3. Click "Transform Activities" → wait 30 seconds
4. Reload dashboard → race finally gone
5. Repeat for each race (painful!)

**After**:

1. Click "❌ Remove" → race disappears instantly
2. Continue clicking other races (no waiting!)
3. Reload dashboard → all changes reflected
4. (Optional) Re-transform if you want to save to CSV permanently

### Testing & Verification

Created `scripts/test_overrides.py` to verify:

1. Overrides are saved correctly
2. Overrides are found in activities DataFrame
3. Override status is reflected in `is_race` column

**Before fix**: Activities found but `is_race=True` (not working)
**After fix**: Activities found and `is_race=False` (working!)

### Key Learnings

1. **Don't confuse persistence with application**: Data can be saved but not applied. Always verify both.

2. **In-memory transformations > full reprocessing**: For lightweight operations like overrides, applying changes in-memory is much faster than re-running the entire pipeline.

3. **Optimistic UI updates improve UX**: Don't wait for server confirmation to update the UI. Update immediately, rollback on error.

4. **Debug scripts save time**: A simple test script caught the issue faster than manual testing through the UI.

5. **Batch operations need streamlined UX**: When users need to process many items, every extra click compounds the annoyance.
