"""
SARIMA forecasting implementation using auto_arima.
"""
import pandas as pd
import numpy as np
from pmdarima import auto_arima
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')


def fit_sarima(train_data, seasonal_periods=52, max_p=3, max_d=2, max_q=3,
               max_P=2, max_D=1, max_Q=2, stepwise=True, suppress_warnings=True):
    """
    Fit SARIMA model using auto_arima.
    
    Parameters:
    -----------
    train_data : array-like
        Training time series data
    seasonal_periods : int
        Seasonal period (default 52 for weekly data)
    max_p, max_d, max_q : int
        Maximum ARIMA order parameters
    max_P, max_D, max_Q : int
        Maximum seasonal order parameters
    stepwise : bool
        Use stepwise selection
    suppress_warnings : bool
        Suppress warnings
        
    Returns:
    --------
    model : fitted SARIMAX model
    order : tuple
        (p, d, q) order
    seasonal_order : tuple
        (P, D, Q, s) seasonal order
    """
    print("Fitting SARIMA model with auto_arima...")
    
    # Convert to numpy array if needed
    if isinstance(train_data, pd.Series):
        data = train_data.values
    else:
        data = np.array(train_data)
    
    # Remove any NaN or inf values
    data = data[~np.isnan(data)]
    data = data[~np.isinf(data)]
    
    if len(data) < 10:
        raise ValueError("Insufficient data for SARIMA fitting")
    
    # Fit auto_arima
    model = auto_arima(
        data,
        seasonal=True,
        m=seasonal_periods,
        max_p=max_p,
        max_d=max_d,
        max_q=max_q,
        max_P=max_P,
        max_D=max_D,
        max_Q=max_Q,
        stepwise=stepwise,
        suppress_warnings=suppress_warnings,
        error_action='ignore',
        trace=False
    )
    
    order = model.order
    seasonal_order = model.seasonal_order
    
    print(f"Best SARIMA order: {order}, seasonal order: {seasonal_order}")
    
    return model, order, seasonal_order


def forecast_sarima(model, steps, alpha=0.05):
    """
    Generate SARIMA forecast with confidence intervals.
    
    Parameters:
    -----------
    model : fitted auto_arima model
    steps : int
        Number of steps ahead to forecast
    alpha : float
        Significance level for confidence intervals (default 0.05 for 95% CI)
        
    Returns:
    --------
    forecast : array
        Point forecasts
    conf_int : array
        Confidence intervals (lower, upper)
    """
    forecast, conf_int = model.predict(n_periods=steps, return_conf_int=True, alpha=alpha)
    
    # Ensure non-negative forecasts
    forecast = np.maximum(forecast, 0)
    conf_int = np.maximum(conf_int, 0)
    
    return forecast, conf_int


def fit_and_forecast_sarima(train_data, test_steps, seasonal_periods=52):
    """
    Convenience function to fit SARIMA and generate forecasts.
    
    Parameters:
    -----------
    train_data : array-like
        Training time series data
    test_steps : int
        Number of steps to forecast
    seasonal_periods : int
        Seasonal period
        
    Returns:
    --------
    forecast : array
        Point forecasts
    conf_int : array
        Confidence intervals
    model : fitted model
    """
    model, order, seasonal_order = fit_sarima(train_data, seasonal_periods=seasonal_periods)
    forecast, conf_int = forecast_sarima(model, test_steps)
    
    return forecast, conf_int, model


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    sample_data = np.random.poisson(100, size=100) + np.sin(np.arange(100) * 2 * np.pi / 52) * 20
    forecast, conf_int, model = fit_and_forecast_sarima(sample_data, test_steps=10)
    print(f"Forecast: {forecast}")
    print(f"Confidence intervals: {conf_int}")

