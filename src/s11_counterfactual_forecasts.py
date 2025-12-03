"""
Counterfactual forecasting using pre-intervention data only.
"""
import pandas as pd
import numpy as np
from src.s05_sarima_forecasting import fit_sarima, forecast_sarima


def fit_pre_intervention_sarima(train_data, intervention_date, seasonal_periods=52):
    """
    Fit SARIMA model using only pre-intervention data.
    
    Parameters:
    -----------
    train_data : DataFrame or Series
        Full training data with date index
    intervention_date : str or datetime
        Date of intervention (exclusive - data before this date is used)
    seasonal_periods : int
        Seasonal period
        
    Returns:
    --------
    model : fitted SARIMAX model
    pre_intervention_data : array
        Pre-intervention data used for training
    """
    # Convert to DataFrame if Series
    if isinstance(train_data, pd.Series):
        df = pd.DataFrame({'value': train_data})
        df.index = train_data.index
    else:
        df = train_data.copy()
    
    # Ensure index is datetime
    if not isinstance(df.index, pd.DatetimeIndex):
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')
        else:
            raise ValueError("Data must have datetime index or 'date' column")
    
    # Convert intervention_date to datetime
    intervention_date = pd.to_datetime(intervention_date)
    
    # Filter pre-intervention data
    pre_intervention_df = df[df.index < intervention_date]
    
    if len(pre_intervention_df) < 20:
        raise ValueError(f"Insufficient pre-intervention data: {len(pre_intervention_df)} points")
    
    # Get values column
    if 'value' in pre_intervention_df.columns:
        pre_intervention_data = pre_intervention_df['value'].values
    elif 'weekly_cases' in pre_intervention_df.columns:
        pre_intervention_data = pre_intervention_df['weekly_cases'].values
    elif len(pre_intervention_df.columns) == 1:
        pre_intervention_data = pre_intervention_df.iloc[:, 0].values
    else:
        raise ValueError("Could not identify target column in data")
    
    # Fit SARIMA on pre-intervention data only
    model, order, seasonal_order = fit_sarima(
        pre_intervention_data,
        seasonal_periods=seasonal_periods
    )
    
    return model, pre_intervention_data


def generate_counterfactual_forecast(model, post_intervention_dates, alpha=0.05):
    """
    Generate counterfactual forecast for post-intervention period.
    
    Parameters:
    -----------
    model : fitted SARIMA model
    post_intervention_dates : array-like
        Dates for which to generate counterfactual forecast
    alpha : float
        Significance level for confidence intervals
        
    Returns:
    --------
    forecast_df : DataFrame
        DataFrame with dates, forecast, and confidence intervals
    """
    n_steps = len(post_intervention_dates)
    
    # Generate forecast
    forecast, conf_int = forecast_sarima(model, n_steps, alpha=alpha)
    
    # Create DataFrame
    forecast_df = pd.DataFrame({
        'date': pd.to_datetime(post_intervention_dates),
        'counterfactual_forecast': forecast,
        'counterfactual_lower': conf_int[:, 0],
        'counterfactual_upper': conf_int[:, 1]
    })
    
    return forecast_df


def counterfactual_analysis(train_data, intervention_date, post_intervention_dates,
                            seasonal_periods=52):
    """
    Complete counterfactual analysis pipeline.
    
    Parameters:
    -----------
    train_data : DataFrame or Series
        Full training data
    intervention_date : str or datetime
        Date of intervention
    post_intervention_dates : array-like
        Dates for counterfactual forecast
    seasonal_periods : int
        Seasonal period
        
    Returns:
    --------
    results : dict
        Dictionary containing:
        - model : fitted model
        - pre_intervention_data : pre-intervention training data
        - counterfactual_forecast : DataFrame with forecasts
    """
    print(f"Fitting counterfactual model on pre-intervention data (before {intervention_date})...")
    
    # Fit model on pre-intervention data
    model, pre_intervention_data = fit_pre_intervention_sarima(
        train_data,
        intervention_date,
        seasonal_periods=seasonal_periods
    )
    
    # Generate counterfactual forecast
    counterfactual_forecast = generate_counterfactual_forecast(
        model,
        post_intervention_dates,
        alpha=0.05
    )
    
    results = {
        'model': model,
        'pre_intervention_data': pre_intervention_data,
        'counterfactual_forecast': counterfactual_forecast,
        'intervention_date': pd.to_datetime(intervention_date)
    }
    
    return results


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=200, freq='W')
    data = pd.Series(
        np.random.poisson(100, size=200) + np.sin(np.arange(200) * 2 * np.pi / 52) * 20,
        index=dates
    )
    
    intervention_date = '2021-06-01'
    post_dates = pd.date_range('2021-06-01', periods=20, freq='W')
    
    results = counterfactual_analysis(data, intervention_date, post_dates)
    print(f"Counterfactual forecast shape: {results['counterfactual_forecast'].shape}")

