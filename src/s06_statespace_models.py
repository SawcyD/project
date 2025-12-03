"""
State-space models for epidemiological forecasting.
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.discrete.discrete_model import NegativeBinomial
from statsmodels.api import add_constant
import warnings
warnings.filterwarnings('ignore')


def fit_unobserved_components_poisson(train_data, trend=True, seasonal=True, 
                                     seasonal_periods=52):
    """
    Fit UnobservedComponents model with Poisson-like structure.
    
    Parameters:
    -----------
    train_data : array-like
        Training time series data
    trend : bool
        Include trend component
    seasonal : bool
        Include seasonal component
    seasonal_periods : int
        Seasonal period (default 52 for weekly data)
        
    Returns:
    --------
    model : fitted UnobservedComponents model
    """
    print("Fitting UnobservedComponents model...")
    
    # Convert to numpy array if needed
    if isinstance(train_data, pd.Series):
        data = train_data.values
    else:
        data = np.array(train_data)
    
    # Remove any NaN or inf values
    data = data[~np.isnan(data)]
    data = data[~np.isinf(data)]
    
    if len(data) < 10:
        raise ValueError("Insufficient data for model fitting")
    
    # Build specification string
    spec = ""
    if trend:
        spec += "irregular"
    if seasonal:
        spec += "+seasonal"
    
    if not spec:
        spec = "irregular"
    
    # Fit model
    try:
        model = UnobservedComponents(
            data,
            level=trend,
            seasonal=seasonal_periods if seasonal else None,
            irregular=True
        )
        fitted_model = model.fit(disp=False)
        print("UnobservedComponents model fitted successfully")
        return fitted_model
    except Exception as e:
        print(f"Error fitting UnobservedComponents model: {e}")
        # Fallback to simpler model
        model = UnobservedComponents(data, level=True, irregular=True)
        fitted_model = model.fit(disp=False)
        return fitted_model


def forecast_unobserved_components(model, steps, alpha=0.05):
    """
    Generate forecast from UnobservedComponents model.
    
    Parameters:
    -----------
    model : fitted UnobservedComponents model
    steps : int
        Number of steps ahead to forecast
    alpha : float
        Significance level for confidence intervals
        
    Returns:
    --------
    forecast : array
        Point forecasts
    conf_int : array
        Confidence intervals (lower, upper)
    """
    forecast_result = model.forecast(steps=steps, alpha=alpha)
    conf_int = model.get_forecast(steps=steps).conf_int(alpha=alpha)
    
    forecast = forecast_result.values
    conf_int = conf_int.values
    
    # Ensure non-negative forecasts
    forecast = np.maximum(forecast, 0)
    conf_int = np.maximum(conf_int, 0)
    
    return forecast, conf_int


def fit_negative_binomial_glm(train_data, exog=None):
    """
    Fit Negative Binomial GLM model.
    
    Parameters:
    -----------
    train_data : array-like
        Training time series data (counts)
    exog : array-like, optional
        Exogenous variables
        
    Returns:
    --------
    model : fitted NegativeBinomial model
    """
    print("Fitting Negative Binomial GLM model...")
    
    # Convert to numpy array if needed
    if isinstance(train_data, pd.Series):
        y = train_data.values
    else:
        y = np.array(train_data)
    
    # Remove any NaN or inf values
    valid_mask = ~(np.isnan(y) | np.isinf(y))
    y = y[valid_mask]
    
    if len(y) < 10:
        raise ValueError("Insufficient data for model fitting")
    
    # Create time trend and seasonal terms
    n = len(y)
    time_trend = np.arange(n)
    
    # Create design matrix
    if exog is not None:
        exog_clean = np.array(exog)[valid_mask] if hasattr(exog, '__len__') else None
        if exog_clean is not None and len(exog_clean) == len(y):
            X = add_constant(np.column_stack([time_trend, exog_clean]))
        else:
            X = add_constant(time_trend)
    else:
        X = add_constant(time_trend)
    
    # Fit Negative Binomial model
    try:
        model = NegativeBinomial(y, X)
        fitted_model = model.fit(disp=False, maxiter=100)
        print("Negative Binomial GLM model fitted successfully")
        return fitted_model
    except Exception as e:
        print(f"Error fitting Negative Binomial model: {e}")
        raise


def forecast_negative_binomial(model, steps, exog=None, alpha=0.05):
    """
    Generate forecast from Negative Binomial GLM model.
    
    Parameters:
    -----------
    model : fitted NegativeBinomial model
    steps : int
        Number of steps ahead to forecast
    exog : array-like, optional
        Future exogenous variables
    alpha : float
        Significance level for confidence intervals
        
    Returns:
    --------
    forecast : array
        Point forecasts
    conf_int : array
        Confidence intervals (lower, upper)
    """
    # Create future design matrix
    n_train = model.nobs
    future_time = np.arange(n_train, n_train + steps)
    
    if exog is not None:
        if len(exog) >= steps:
            future_exog = exog[:steps]
            X_future = add_constant(np.column_stack([future_time, future_exog]))
        else:
            X_future = add_constant(future_time)
    else:
        X_future = add_constant(future_time)
    
    # Generate forecast
    forecast = model.predict(X_future)
    
    # Calculate confidence intervals (approximate)
    # For Negative Binomial, we use prediction intervals
    try:
        pred_res = model.get_prediction(X_future)
        conf_int = pred_res.conf_int(alpha=alpha).values
    except:
        # Fallback: use standard error approximation
        se = np.sqrt(model.scale * forecast)
        z_score = 1.96  # For 95% CI
        conf_int = np.column_stack([
            forecast - z_score * se,
            forecast + z_score * se
        ])
    
    # Ensure non-negative forecasts
    forecast = np.maximum(forecast, 0)
    conf_int = np.maximum(conf_int, 0)
    
    return forecast, conf_int


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    sample_data = np.random.negative_binomial(10, 0.5, size=100)
    
    # UnobservedComponents
    uc_model = fit_unobserved_components_poisson(sample_data)
    uc_forecast, uc_ci = forecast_unobserved_components(uc_model, steps=10)
    print(f"UC Forecast: {uc_forecast}")
    
    # Negative Binomial GLM
    nb_model = fit_negative_binomial_glm(sample_data)
    nb_forecast, nb_ci = forecast_negative_binomial(nb_model, steps=10)
    print(f"NB Forecast: {nb_forecast}")

