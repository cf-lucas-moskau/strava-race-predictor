# Strava ML Race Predictor

Predict your race times (10K, Half Marathon, Marathon) using machine learning based on your Strava training data.

## Features

- 🔐 Easy OAuth setup via web interface
- 📊 Fetches and analyzes your last 1,000 running activities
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

1. **Connect Strava Account**
   - Open http://localhost:5001 in your browser
   - Click "Connect Strava"
   - Authorize the application
   - You'll be redirected back and your tokens will be saved

2. **Fetch Activities**
   - Click "Start Fetching Activities"
   - Watch the progress as your activities are downloaded
   - The app will fetch up to 1,000 running activities

3. **Train Model & Predict** (Coming soon)
   - Once data is fetched, we'll analyze it and train models
   - Get predictions for your race times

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

