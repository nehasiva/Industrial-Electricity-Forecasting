# Industrial Electricity Demand Forecasting

A machine learning project that forecasts electricity usage and identifies peak-load periods using a Streamlit dashboard.

## Features
- Electricity usage overview
- Forecasts for the next 24 hours
- Peak-load detection
- Downloadable forecast CSV

## Models compared
- Decision Tree
- Random Forest
- Support Vector Regression

The tuned Random Forest achieved an R² of 0.9062 on the test set.

## Run locally
Install Git LFS, clone the repository, then run:

```bash
pip install -r requirements.txt
streamlit run app.py
