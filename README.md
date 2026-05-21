# AquaPredict

AquaPredict is a full-stack wastewater Biochemical Oxygen Demand (BOD) prediction dashboard. It combines a Flask API, a saved scikit-learn regression model, and a React/Vite dashboard with light and dark UI modes.

The app accepts eight water-quality measurements, builds the same engineered features used during training, scales them, runs the saved model, and returns a predicted BOD value in mg/L with a status band.

## Quick Start

Prerequisites:

- Python 3.11 or newer
- Node.js LTS with npm

Run the project on Windows:

```bat
git clone <your-repository-url>
cd AquaPredict
start.bat
```

The script installs backend and frontend dependencies, creates `backend\.venv`, and starts both servers in separate terminal windows.

Open the dashboard at:

```text
http://127.0.0.1:5173
```

The backend API runs at:

```text
http://127.0.0.1:5000
```

To install dependencies without starting the servers:

```bat
setup.bat
```

Generated folders such as `backend\.venv`, `frontend\node_modules`, and `frontend\dist` are ignored by Git and should not be committed.

## Project Structure

```text
AquaPredict/
|-- backend/
|   |-- app.py
|   |-- requirements.txt
|   |-- model/
|   |   |-- model.pkl
|   |   |-- scaler.pkl
|   |   |-- metrics.json
|   |   `-- bod_status_thresholds.json
|   `-- training/
|       |-- train_model.py
|       |-- ml_pipeline.py
|       `-- wastewater_bod_10000_rows.csv
|-- frontend/
|   |-- src/
|   |-- index.html
|   |-- package.json
|   `-- vite.config.js
|-- screenshots/
|-- start.bat
|-- setup.bat
|-- README.md
|-- requirements.txt
|-- package.json
|-- .gitignore
`-- LICENSE
```

## Tech Stack

- Frontend: React 18 and Vite
- Backend: Flask, Flask-CORS, Flask-Limiter
- ML: scikit-learn `HistGradientBoostingRegressor`
- Data handling: pandas, NumPy, joblib

## Model Inputs

The prediction API requires these numeric fields:

| Field | Range |
| --- | --- |
| `pH` | 0 to 14 |
| `COD` | 0 to 2000 mg/L |
| `DO` | 0 to 20 mg/L |
| `TSS` | 0 to 2000 mg/L |
| `Temperature` | 0 to 60 deg C |
| `Turbidity` | 0 to 5000 NTU |
| `FlowRate` | 0 to 100000 m3/h |
| `NH3` | 0 to 1000 mg/L |

The backend also computes `Organic_Load`, `COD_DO_ratio`, and `Pollution_Index` before scaling and prediction.

## API Routes

The backend runs on `http://127.0.0.1:5000` by default. Versioned API routes are available under `/api/v1`, and compatibility routes are also exposed for common health checks.

| Method | Route | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/health` and `/api/v1/health` | No | Confirms model, scaler, and thresholds loaded |
| `GET` | `/metrics` | No | Returns model metrics for local inspection |
| `GET` | `/api/v1/metrics` | Bearer token | Returns model metrics and status ranges |
| `POST` | `/predict` and `/api/v1/predict` | Bearer token | Returns BOD prediction and status metadata |

The default development API key is `default-dev-key`. Set `API_KEY` before production deployment.

Example prediction request:

```json
{
  "pH": 7.2,
  "COD": 280,
  "DO": 3,
  "TSS": 150,
  "Temperature": 28,
  "Turbidity": 70,
  "FlowRate": 115,
  "NH3": 25
}
```

Example response fields:

```json
{
  "predicted_bod": 157.12,
  "status": "Moderate",
  "safe_threshold": 100.0,
  "moderate_threshold": 300.0,
  "progress_percent": 43.14
}
```

## Model Metrics

The saved `backend/model/metrics.json` file reports metrics from the held-out real test split:

| Metric | Value |
| --- | ---: |
| R2 score | 0.8726 |
| MAE | 5.3674 |
| RMSE | 7.2017 |

The dataset contains 10,000 real rows. Training used 7,000 real training rows plus 250 generated high-pollution samples so the model can produce polluted-range outputs, because the real dataset has no samples above 300 mg/L. The selected model uses monotonic constraints so COD, TSS, NH3, organic load, COD/DO ratio, and pollution index cannot reduce the prediction, while DO cannot increase the prediction.

Configured status bands:

- Safe: below 100 mg/L
- Moderate: 100 mg/L to below 300 mg/L
- Polluted: 300 mg/L and above

## Manual Installation

Backend:

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

From the repository root, `pip install -r requirements.txt` also installs the backend requirements.

Frontend:

```bash
cd frontend
npm install
npm run dev
```

From the repository root, `npm run frontend:dev` starts the same Vite development server after dependencies are installed.

Optional frontend environment file:

```bash
cp .env.example .env
```

## Training

To retrain the model from the included training dataset:

```bash
cd backend
python training/train_model.py
```

The script writes updated artifacts to `backend/model/`.

## Screenshots

![Dashboard light mode](screenshots/dashboard-light.png)

![Dashboard dark mode](screenshots/dashboard-dark.png)

![Prediction result](screenshots/prediction-result.png)

![Mobile responsive view](screenshots/mobile-responsive.png)

## Deployment Notes

- Backend: deploy `backend/` to a Python host and set `API_KEY`.
- Frontend: deploy `frontend/` to a static host after setting `VITE_API_BASE_URL` to the backend URL.
- Keep `.env`, virtual environments, `node_modules/`, and build outputs out of Git.
