# Strava Race Predictor - Project Plan

## Overview

Build an open-source machine learning model to predict race times (Marathon, Half Marathon, 10K) based on training run data from Strava activities. The project should be easily cloneable and usable by anyone with Strava API access.

**Key Innovation**: Unlike simple pace-based predictors, this model uses detailed lap/interval data and heart rate zones to make more accurate predictions. It estimates threshold heart rate from race efforts and uses interval training at specific heart rates to predict race performance.

## Project Structure

```
strava-ml/
├── plan.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration and env loading
│   ├── strava_api.py          # Strava API client (OAuth, token refresh)
│   ├── data_fetcher.py        # Two-step fetching: list + individual activities
│   ├── data_transformer.py    # Transform raw data, extract laps/intervals
│   ├── heart_rate_analyzer.py # Threshold HR estimation, zone analysis
│   ├── feature_engineer.py    # Create ML features from intervals & HR zones
│   ├── model_trainer.py       # Train ML models
│   ├── predictor.py           # Make predictions
│   └── utils.py               # Helper functions (pace conversion, etc.)
├── web/
│   ├── app.py                 # Flask web application
│   ├── templates/
│   │   ├── index.html         # Main page (OAuth + progress)
│   │   └── progress.html      # Progress display page
│   └── static/
│       └── style.css          # Simple styling
├── scripts/
│   └── run_predictions.py     # CLI script to run predictions
├── data/
│   ├── raw/                   # Raw API responses
│   ├── processed/             # Transformed data
│   └── models/                # Saved models
└── notebooks/
    └── exploration.ipynb      # Data exploration
```

## Step-by-Step Implementation Plan

### Phase 1: Project Setup

1. **Initialize Python project**

   - Create virtual environment
   - Set up `requirements.txt` with dependencies:
     - `requests` - API calls
     - `pandas` - Data manipulation
     - `numpy` - Numerical operations
     - `scikit-learn` - ML models
     - `python-dotenv` - Environment variables
     - `flask` - Web framework for OAuth and progress UI
     - `flask-socketio` or `flask-cors` - For real-time progress updates (optional)
     - `matplotlib` / `seaborn` - Visualization (optional)
   - Create `.gitignore` (exclude `.env`, `__pycache__`, `data/`, etc.)

2. **Web Frontend for OAuth & Progress Tracking**

   - Create Flask web application (`web/app.py`)
   - **Workflow**:

     1. User runs `python web/app.py` (or `flask run`)
     2. Opens browser to `http://localhost:5000`
     3. Sees "Connect Strava" button
     4. Clicks button → redirected to Strava OAuth page
     5. Authorizes app → redirected back to `http://localhost:5000/callback`
     6. App exchanges code for tokens → saves to `.env`
     7. User sees "Start Fetching Activities" button
     8. Clicks button → redirected to progress page
     9. Progress page shows real-time updates as activities are fetched

   - **Routes**:

     - `GET /` - Main page with "Connect Strava" button
     - `GET /callback` - OAuth callback handler
     - `GET /progress` - Progress tracking page
     - `POST /api/fetch` - Start fetching activities (triggers background job)
     - `GET /api/progress` - JSON endpoint for progress updates

   - **Simple HTML interface** (`web/templates/index.html`):

     - "Connect Strava" button (if not authenticated)
     - "Start Fetching Activities" button (if authenticated)
     - Status messages

   - **Progress tracking page** (`web/templates/progress.html`):

     - Real-time display of activity fetching progress
     - Show: "Fetching activity X of Y"
     - Progress bar (percentage complete)
     - List of activities being processed (activity name, status, timestamp)
     - Status updates (success/error per activity)
     - Auto-refresh via JavaScript polling or WebSocket

   - **Technical details**:

     - Run on localhost (default: http://localhost:5000)
     - No domain setup needed - use `http://localhost:5000/callback` as redirect URI in Strava app settings
     - Store tokens in `.env` file (or session for demo)
     - Background task for fetching (use threading or Flask background tasks)
     - Progress state stored in memory or simple JSON file

   - Create `.env.example` template with clear instructions
   - Create `config.py` to load environment variables
   - Document OAuth flow clearly in README
   - Make it easy: `python web/app.py` starts the server

### Phase 2: Data Fetching

3. **Strava API Client (`strava_api.py`)**

   - Implement OAuth2 token refresh mechanism
   - Create functions to:
     - Authenticate and get access token
     - Refresh expired tokens
     - Handle API rate limits

4. **Activity Fetcher (`data_fetcher.py`) - Two-Step Process with Progress Tracking**

   **Step 1: Fetch Activity List**

   - Fetch last 1,000 activities from Strava API
   - Filter for running activities only
   - Handle pagination (Strava API returns up to 100 activities per page)
   - Save activity list (IDs, basic info) to `data/raw/activity_list.json`
   - Include error handling and retry logic
   - Respect rate limits (600 requests per 15 minutes, 30,000 per day)
   - **Progress callback**: Update web UI with total count

   **Step 2: Fetch Individual Activity Details**

   - For each activity ID, fetch detailed activity data
   - This is required to get:
     - Detailed heart rate data (streams)
     - Lap/interval data
     - Splits
     - Power data (if available)
   - Save individual activity JSON to `data/raw/activities/{activity_id}.json`
   - **Progress tracking**:
     - Callback function to update progress (current/total)
     - Store progress state (can be accessed by web UI)
     - Real-time updates via Flask routes or WebSocket
   - Implement resume capability (in case of interruption)
   - Batch requests efficiently to respect rate limits
   - **Web Integration**:
     - Expose progress via Flask route (e.g., `/api/progress`)
     - Frontend polls or uses WebSocket for real-time updates
     - Show activity name, status (fetching/success/error), and progress percentage

### Phase 3: Data Transformation

5. **Data Transformer (`data_transformer.py`)**

   - Parse raw JSON activity data from individual activity files
   - Extract activity-level fields:

     - Activity type (filter for runs)
     - Distance
     - Moving time / elapsed time
     - Average pace / speed
     - Elevation gain
     - Date/timestamp
     - Weather conditions (if available)
     - Activity name (to identify races)

   - **Extract Lap/Interval Data (Critical)**:

     - Parse `laps` array from activity data
     - For each lap, extract:
       - Distance
       - Elapsed time
       - Average pace
       - Average heart rate
       - Max heart rate
       - Elevation gain
       - Lap index/position
     - Identify interval patterns (repeated fast/slow segments)
     - Calculate interval metrics:
       - Number of intervals
       - Interval distance/duration
       - Recovery distance/duration
       - Average interval pace
       - Average interval heart rate
       - Heart rate drift during intervals

   - **Extract Heart Rate Stream Data**:

     - Parse heart rate streams (time-series data)
     - Calculate heart rate zones distribution
     - Identify max heart rate in activity
     - Calculate time in each HR zone

   - Convert to pandas DataFrames:

     - `activities_df` - one row per activity
     - `laps_df` - one row per lap (with activity_id foreign key)
     - `intervals_df` - one row per detected interval workout

   - Save processed data to `data/processed/`

6. **Data Cleaning & Race Identification**
   - Remove invalid activities (0 distance, 0 time, etc.)
   - Handle missing values (especially heart rate data)
   - **Identify race activities**:
     - Check activity name for race keywords ("race", "marathon", "10k", etc.)
     - Identify fastest runs at standard distances (10K, 21.1K, 42.2K)
     - Use effort level and consistency of pace as indicators
     - Flag potential races for threshold HR estimation
   - Calculate derived metrics:
     - Pace per km/mile
     - Training load indicators
     - Weekly/monthly volume
     - Interval workout frequency

### Phase 4: Heart Rate Analysis & Feature Engineering

7. **Heart Rate Analyzer (`heart_rate_analyzer.py`)**

   - **Estimate Threshold Heart Rate (Lactate Threshold)**:

     - From identified race activities, estimate threshold HR
     - Method: Average HR from best efforts at 10K-Half Marathon distances
     - Alternative: Highest sustainable HR from race efforts
     - Calculate as percentage of max HR if max HR is known

   - **Define Heart Rate Zones**:

     - Zone 1: Recovery (50-60% of threshold HR)
     - Zone 2: Aerobic (60-70% of threshold HR)
     - Zone 3: Tempo (70-80% of threshold HR)
     - Zone 4: Threshold (80-90% of threshold HR)
     - Zone 5: VO2 Max (90-100%+ of threshold HR)

   - **Analyze Training Distribution**:
     - Calculate time spent in each zone across all activities
     - Identify training type from HR zone distribution
     - Flag interval workouts (high time in Zone 4/5)

8. **Feature Engineering (`feature_engineer.py`)**

   - **Time-based features:**

     - Days since activity
     - Day of week
     - Month/season

   - **Overall Performance features:**

     - Average pace (min/km)
     - Distance of run
     - Elevation gain per km
     - Average heart rate
     - Max heart rate
     - Time in each HR zone

   - **Interval/Workout-specific features (Key Innovation):**

     - **Interval volume**: Total distance/time of intervals at threshold+ pace
     - **Interval intensity**: Average HR during intervals (as % of threshold HR)
     - **Interval frequency**: Number of interval workouts in recent period
     - **Interval quality**: Pace at specific HR zones (e.g., pace at 90% threshold HR)
     - **Recovery quality**: HR recovery rate between intervals
     - **Tempo run features**: Distance and pace of sustained threshold efforts
     - **VO2 max intervals**: Volume and intensity of Zone 5 work

   - **Training load features:**

     - Recent volume (last 7, 14, 30, 90 days)
     - Recent average pace
     - Recent long run distance
     - Training consistency (runs per week)
     - **Recent interval volume** (last 7, 14, 30 days)
     - **Recent tempo volume** (sustained threshold efforts)
     - **Training intensity distribution** (time in each zone, last 30 days)

   - **Target variables:**
     - Best 10K time (from race activities or best efforts)
     - Best Half Marathon time
     - Best Marathon time
     - If no race data, use best effort segments or time trials
     - Also store: HR at which these best efforts were run (for threshold estimation)

### Phase 5: Model Development

9. **Model Training (`model_trainer.py`)**

   - **Approach 1: Direct time prediction**

     - Train separate models for each distance (10K, HM, Marathon)
     - Use comprehensive feature set including:
       - Overall training metrics
       - **Interval training features** (key differentiator)
       - **Heart rate zone training distribution**
       - Recent training load
     - Models to try:
       - Linear Regression (baseline)
       - Random Forest (feature importance insights)
       - Gradient Boosting (XGBoost/LightGBM) - likely best performer
       - Neural Network (optional, if enough data)

   - **Approach 2: HR-zone-based prediction**

     - Predict race pace from interval pace at specific HR zones
     - Example: If you can run X pace at 90% threshold HR in intervals, predict race pace
     - More physiologically grounded approach

   - **Approach 3: Hybrid model**

     - Combine overall training load with interval-specific features
     - Weight recent interval workouts more heavily
     - Use threshold HR as normalization factor

   - **Model evaluation:**
     - Train/test split (temporal split - older data for training)
     - Cross-validation (time-series aware)
     - Metrics: MAE (minutes), RMSE, R², Mean Absolute Percentage Error
     - Feature importance analysis (especially interval features)
     - Compare predictions to actual race results (if available)

10. **Model Selection & Tuning**

- Hyperparameter tuning (GridSearchCV or Optuna)
- Feature selection (identify most predictive features)
- Model comparison across all approaches
- Save best models to `data/models/` with metadata:
  - Model type and parameters
  - Feature list
  - Performance metrics
  - Training date
  - Threshold HR used (if applicable)

### Phase 6: Prediction & Application

11. **Predictor (`predictor.py`)**

    - Load trained models and threshold HR estimate
    - Take current training data (last 30-90 days) as input
    - Generate predictions for:
      - 10K race time
      - Half Marathon race time
      - Marathon race time
    - Provide confidence intervals or prediction ranges
    - Format output nicely (e.g., "Predicted Marathon: 3:45:00 ± 5:00")
    - Show key features used (e.g., "Based on recent interval training at 4:15/km pace")

12. **Integration Script (`scripts/run_predictions.py`)**
    - Main CLI script that:
      - Checks for new activities (optionally fetch latest)
      - Transforms data
      - Estimates/updates threshold HR
      - Generates features
      - Makes predictions
      - Displays results in user-friendly format
    - Add command-line arguments:
      - `--fetch`: Force fetch new activities
      - `--days`: Number of recent days to use for prediction
      - `--update-model`: Retrain models with latest data

### Phase 7: Validation & Refinement

13. **Validation**

    - Compare predictions with actual race results (if available)
    - Analyze prediction errors
    - Identify edge cases
    - Validate threshold HR estimates against known values (if user provides)

14. **Open-Source Documentation & Setup**

    - **README.md** with:

      - Clear project description
      - Quick start guide
      - Detailed setup instructions
      - Strava API setup walkthrough
      - Usage examples
      - Contributing guidelines
      - License information

    - **Setup script** (`scripts/setup_auth.py`):

      - Interactive OAuth flow
      - Token management
      - Configuration validation

    - **Example outputs**:

      - Sample prediction outputs
      - Expected data structure

    - **Documentation**:
      - Model assumptions and limitations
      - How threshold HR is estimated
      - Feature importance explanation
      - Troubleshooting guide

## Key Considerations

### Data Requirements

- Need sufficient training data (ideally 100+ activities, preferably 200+)
- Need some race data or best efforts for threshold HR estimation
- **Critical**: Need activities with heart rate data for best results
- **Critical**: Need some interval/tempo workouts to make accurate predictions
- Consider data quality: GPS accuracy, manual entries, etc.
- Activities without HR data can still be used but with reduced accuracy

### Model Assumptions

- Training runs are representative of fitness
- Recent training is more predictive than old training
- **Interval training at specific HR zones is highly predictive of race performance**
- Threshold heart rate can be estimated from race efforts
- Volume and intensity both matter, but intensity distribution is key
- Individual differences (some runners are better at certain distances)
- Heart rate zones are consistent across training periods (fitness changes, but zones relative to threshold remain)

### Challenges

- Limited race data (most activities are training runs)
- Different training types (easy runs, tempo, intervals, long runs) - need to identify them
- Fitness changes over time (threshold HR may drift)
- External factors (weather, terrain, motivation)
- **Not all users have heart rate data** - need graceful degradation
- **Interval detection** - need to reliably identify interval workouts from lap data
- **Threshold HR estimation** - may be inaccurate if no race data available
- API rate limits when fetching 1000+ individual activities

### Future Enhancements

- **Already included**: Heart rate data, training zones, intensity distribution ✓
- Add weather and terrain features
- Personalize model over time (online learning)
- Web interface or CLI tool
- Compare with Strava's predictions
- Support for power data (if available)
- Multi-user support (train on multiple users' data)
- Export predictions to training plans
- Integration with training plan generators

## Implementation Priority

### Phase 1: Foundation (Start Here)

1. Project setup (structure, dependencies, .gitignore)
2. **Web frontend setup (Flask app)**
3. **OAuth flow through web interface**
4. Strava API client with token management
5. Two-step data fetching (list + individual activities) with progress tracking
6. Basic data transformation

### Phase 2: Core Data Processing

7. Extract lap/interval data
8. Extract heart rate streams
9. Race identification
10. Threshold HR estimation

### Phase 3: ML Pipeline

11. Feature engineering (especially interval features)
12. Model training
13. Prediction system

### Phase 4: Polish & Open-Source

14. User-friendly setup script (web interface already covers this)
15. Comprehensive documentation
16. Example outputs
17. Testing and validation

## Next Steps

1. Start with Phase 1: Project setup
2. **Create Flask web app structure**
3. **Implement OAuth flow in web interface**
4. Get Strava API credentials (register app with `http://localhost:5000` as redirect URI)
5. **Test OAuth flow through web interface**
6. **Implement progress tracking UI**
7. Test API connection and two-step fetching with progress display
8. Fetch sample data (start with 10-20 activities for testing)
9. Explore data structure (especially lap and HR stream data)
10. Implement interval detection
11. Implement threshold HR estimation
12. Begin feature engineering with interval data
13. Train initial model
14. Iterate and improve
