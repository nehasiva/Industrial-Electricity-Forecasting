# Industrial Electricity Demand Forecasting

A machine learning project that forecasts industrial electricity usage for the next 24 hours and identifies potential peak-load periods through an interactive Streamlit dashboard.

## Features

- Electricity usage overview
- Next 24-hour forecast at 15-minute intervals
- Peak-load detection
- Forecast visualization
- Downloadable forecast CSV

## Models Compared

- Decision Tree Regressor
- Random Forest Regressor
- Support Vector Regressor (SVR)

The tuned Random Forest was selected for the dashboard.

## Model Performance

| Model | MAE | R² |
|---|---:|---:|
| Decision Tree | 7.02 | 0.7764 |
| Random Forest | 4.64 | 0.9050 |
| Support Vector Regression | 6.20 | 0.8264 |
| Tuned Random Forest | 4.61 | 0.9062 |

## Project Structure

```text
Industrial-Electricity-Forecasting/
├── app.py
├── Industrial_Electricity_Forecasting.ipynb
├── data/
├── models/
│   └── electricity_forecasting_model.pkl
├── src/
├── requirements.txt
├── .gitattributes
└── README.md
```

## Run Locally

Install Python, Git, and Git LFS first. Then run these commands in your terminal:

```bash
git lfs install
git clone https://github.com/nehasiva/Industrial-Electricity-Forecasting.git
cd Industrial-Electricity-Forecasting
git lfs pull
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL displayed in the terminal.

The trained model is stored using Git LFS, so make sure it has been downloaded before starting the app.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Joblib
- Git LFS
