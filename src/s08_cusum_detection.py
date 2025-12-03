"""
CUSUM (Cumulative Sum) change detection algorithm.
"""
import numpy as np
import pandas as pd


def compute_residuals(y_true, y_pred):
    """
    Compute residuals from predictions.
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
        
    Returns:
    --------
    residuals : array
        Residual values
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    return y_true - y_pred


def standardize_residuals(residuals):
    """
    Standardize residuals to have zero mean and unit variance.
    
    Parameters:
    -----------
    residuals : array-like
        Residual values
        
    Returns:
    --------
    standardized : array
        Standardized residuals
    """
    residuals = np.array(residuals)
    
    # Remove NaN values
    valid_mask = ~np.isnan(residuals)
    valid_residuals = residuals[valid_mask]
    
    if len(valid_residuals) == 0:
        return residuals
    
    mean_res = np.mean(valid_residuals)
    std_res = np.std(valid_residuals)
    
    if std_res == 0:
        return residuals - mean_res
    
    standardized = (residuals - mean_res) / std_res
    standardized[~valid_mask] = np.nan
    
    return standardized


def cusum_detection(residuals, threshold=3.0, drift=0.5):
    """
    Standard residual CUSUM algorithm for change detection.
    
    Parameters:
    -----------
    residuals : array-like
        Residual values (preferably standardized)
    threshold : float
        Detection threshold (default 3.0)
    drift : float
        Expected drift magnitude (default 0.5)
        
    Returns:
    --------
    cusum_positive : array
        Positive CUSUM statistic
    cusum_negative : array
        Negative CUSUM statistic
    change_points : array
        Indices where change points are detected
    """
    residuals = np.array(residuals)
    
    # Remove NaN values
    valid_mask = ~np.isnan(residuals)
    valid_residuals = residuals[valid_mask]
    
    if len(valid_residuals) == 0:
        return np.array([]), np.array([]), np.array([])
    
    n = len(valid_residuals)
    cusum_positive = np.zeros(n)
    cusum_negative = np.zeros(n)
    
    # Compute CUSUM statistics
    for i in range(1, n):
        # Positive CUSUM (detecting upward shift)
        cusum_positive[i] = max(0, cusum_positive[i-1] + valid_residuals[i] - drift)
        
        # Negative CUSUM (detecting downward shift)
        cusum_negative[i] = max(0, cusum_negative[i-1] - valid_residuals[i] - drift)
    
    # Detect change points where CUSUM exceeds threshold
    change_points = np.where((cusum_positive > threshold) | (cusum_negative > threshold))[0]
    
    # Map back to original indices if needed
    if len(change_points) > 0:
        original_indices = np.where(valid_mask)[0]
        change_points = original_indices[change_points]
    
    return cusum_positive, cusum_negative, change_points


def detect_changes(y_true, y_pred, threshold=3.0, drift=0.5, standardize=True):
    """
    Complete CUSUM change detection pipeline.
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    threshold : float
        Detection threshold
    drift : float
        Expected drift magnitude
    standardize : bool
        Whether to standardize residuals before CUSUM
        
    Returns:
    --------
    results : dict
        Dictionary containing CUSUM statistics and change points
    """
    # Compute residuals
    residuals = compute_residuals(y_true, y_pred)
    
    # Standardize if requested
    if standardize:
        residuals = standardize_residuals(residuals)
    
    # Run CUSUM detection
    cusum_pos, cusum_neg, change_points = cusum_detection(
        residuals, threshold=threshold, drift=drift
    )
    
    results = {
        'residuals': residuals,
        'cusum_positive': cusum_pos,
        'cusum_negative': cusum_neg,
        'change_points': change_points,
        'threshold': threshold
    }
    
    return results


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    n = 100
    
    # Create data with a change point at index 50
    y_true = np.concatenate([
        np.random.normal(100, 10, 50),
        np.random.normal(150, 10, 50)
    ])
    
    # Simple predictions (just lagged values)
    y_pred = np.concatenate([
        np.random.normal(100, 10, 50),
        np.random.normal(100, 10, 50)  # Model doesn't know about change
    ])
    
    results = detect_changes(y_true, y_pred, threshold=3.0)
    print(f"Change points detected at indices: {results['change_points']}")

