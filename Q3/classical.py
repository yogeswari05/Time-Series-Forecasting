# classical.py
from statsmodels.tsa.arima.model import ARIMA
import numpy as np

def fit_arma(train, order=(2,0,2)):
    model = ARIMA(train, order=order)
    model_fit = model.fit()
    return model_fit

def forecast_arma(model_fit, steps):
    return model_fit.forecast(steps=steps)
