# Strava ML Race Predictor

Predict your race times (10K, Half Marathon, Marathon) using machine learning based on your Strava training data.

## Features

- 🔐 Easy OAuth setup or manual token entry via the web UI
- 👥 Built-in token vault for managing multiple athletes
- 📊 Fetches and analyzes each athlete's last 1,000 running activities
- ❤️ Uses heart rate zones and interval training data for accurate predictions
- 🎯 Predicts race times for 10K, Half Marathon, and Marathon distances

## Setup

### 1. Prerequisites

- Python 3.8 or higher
- Strava account
- Strava API credentials

### 2. Get Strava API Credentials

1. Go to https://www.strava.com/settings/api
2. Create a new application
3. Set the **Authorization Callback Domain** to: `localhost:5001`
4. Set the **Website** to: `http://localhost:5001`
5. Copy your **Client ID** and **Client Secret**

**Note**: We use port 5001 instead of 5000 because macOS AirPlay Receiver often uses port 5000.

### 3. Install Dependencies

```bash
# Create virtual environment (required)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Note**: Always activate the virtual environment before running the app:

```bash
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and add your Strava credentials:

```
STRAVA_CLIENT_ID=your_client_id_here
STRAVA_CLIENT_SECRET=your_client_secret_here
STRAVA_REDIRECT_URI=http://localhost:5001/callback
```

### 5. Run the Application

**Important**: Make sure your virtual environment is activated first!

```bash
# Activate virtual environment
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Run the app
python web/app.py
```

Or using Flask:

```bash
export FLASK_APP=web/app.py
flask run
```

The application will start on `http://localhost:5001` (or the port specified in the PORT environment variable)

## Usage

1. **Manage Athlete Tokens**

   - Open http://localhost:5001
   - Use "Connect via Strava OAuth" for yourself **or** paste an access/refresh token pair from friends into the "Manage Athletes" card
   - Tokens are stored in `data/athletes/tokens.json` so you can fetch again without re-entering them

2. **Fetch Activities**

   - Open the Fetch Console and choose the athletes you want to update
   - Each athlete is processed independently with their own progress card
   - Raw data is stored under `data/raw/<athlete_id>/` (legacy data in `data/raw/activities/` is still detected automatically)

3. **Transform & Train**

   - Run the dashboard or CLI scripts to transform data and train models
   - DataFrames now include `athlete_id` so multi-athlete training stays isolated while still powering a shared global model

4. **Predict** (Coming soon)

   - Once models are trained, generate race predictions using the blended dataset

5. **Review Model Runs**

   - Each `scripts/train_models.py` run saves metrics + predictions to `data/models/history/`
   - Visit `http://localhost:5001/models` to inspect past runs, compare predicted vs actual race outcomes, and link back to the underlying Strava race

### Multi-Athlete Notes

- Tokens are kept in `data/athletes/tokens.json` (gitignored); back it up if you move machines.
- Each athlete’s activities, lists, and streams live under `data/raw/<athlete_id>/`.
- Legacy single-user data under `data/raw/activities/` is still read automatically and mapped to the lone configured athlete when possible.

## Project Structure

```
strava-ml/
├── src/              # Core Python modules
├── web/              # Flask web application
├── data/             # Data storage (gitignored)
├── scripts/          # Utility scripts
└── notebooks/        # Jupyter notebooks for exploration
```

## Development

This project is in active development. Current status:

- ✅ OAuth authentication
- ✅ Activity fetching with progress tracking
- 🚧 Data transformation and feature engineering
- 🚧 Model training
- 🚧 Race time predictions

## License

[Add your license here]

## Contributing

Contributions welcome! Please open an issue or pull request.

TODOs:

[ ] Cross check that interval data for activities is correct
[ ] Figure out a way how we can integrate the data from indoor intervals, since data of that alot of times is skewed
   -> completely ignore it?
   -> have a model that takes it and one that doesnt?
   
