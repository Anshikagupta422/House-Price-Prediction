# House Price Prediction

A Flask web app that predicts an estimated house price from property details using a trained machine-learning model.

## Project files

- `main.py` - Flask app and prediction routes.
- `frontend/details.html` - Property input form.
- `frontend/predict.html` - Prediction result page.
- `backend/file.py` - Data preparation, model training, and model export.
- `data.csv` - Training dataset.
- `model.pkl` - Trained model and preprocessing pipeline used by the web app.

## Run locally

Use Python 3.14, then run these commands from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Open <http://127.0.0.1:5000> in a browser and submit the property form.

The repository includes `model.pkl`, so you can run the app without retraining. To train a new model from `data.csv`, install the plotting libraries and run:

```powershell
python -m pip install matplotlib seaborn
python backend\file.py
```

This replaces `model.pkl`; restart the Flask app afterward.

## Deploy to Vercel

1. Push this repository to GitHub.
2. In Vercel, choose **Add New → Project** and import the repository.
3. Keep the project root as the root directory and deploy with the default build settings.

Vercel detects the Flask app from `main.py` and `requirements.txt`. Keep `.python-version` and `model.pkl` in the repository so the deployed app uses the expected Python runtime and can load its trained model.
