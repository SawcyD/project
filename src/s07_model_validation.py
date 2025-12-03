"""
Model validation metrics computation.
"""
import numpy as np
import pandas as pd


def rmse(y_true, y_pred):
    """
    Calculate Root Mean Squared Error.
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
        
    Returns:
    --------
    rmse : float
        Root Mean Squared Error
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Remove NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return np.nan
    
    mse = np.mean((y_true - y_pred) ** 2)
    return np.sqrt(mse)


def mae(y_true, y_pred):
    """
    Calculate Mean Absolute Error.
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
        
    Returns:
    --------
    mae : float
        Mean Absolute Error
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Remove NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return np.nan
    
    return np.mean(np.abs(y_true - y_pred))


def mape(y_true, y_pred):
    """
    Calculate Mean Absolute Percentage Error.
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
        
    Returns:
    --------
    mape : float
        Mean Absolute Percentage Error (as percentage)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Remove NaN values and zero values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred) | (y_true == 0))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return np.nan
    
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def compute_all_metrics(y_true, y_pred):
    """
    Compute all validation metrics.
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
        
    Returns:
    --------
    metrics : dict
        Dictionary containing RMSE, MAE, and MAPE
    """
    metrics = {
        'RMSE': rmse(y_true, y_pred),
        'MAE': mae(y_true, y_pred),
        'MAPE': mape(y_true, y_pred)
    }
    
    return metrics


def print_metrics(metrics, model_name="Model"):
    """
    Print validation metrics in a formatted way.
    
    Parameters:
    -----------
    metrics : dict
        Dictionary containing metrics
    model_name : str
        Name of the model
    """
    print(f"\n{model_name} Validation Metrics:")
    print("-" * 40)
    for metric_name, value in metrics.items():
        if not np.isnan(value):
            if metric_name == 'MAPE':
                print(f"{metric_name}: {value:.2f}%")
            else:
                print(f"{metric_name}: {value:.2f}")
        else:
            print(f"{metric_name}: NaN")
    print("-" * 40)


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    y_true = np.random.poisson(100, size=50)
    y_pred = y_true + np.random.normal(0, 10, size=50)
    
    metrics = compute_all_metrics(y_true, y_pred)
    print_metrics(metrics, "Test Model")

