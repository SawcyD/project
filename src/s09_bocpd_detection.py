"""
Bayesian Online Change Point Detection (BOCPD).
"""
import numpy as np
import pandas as pd
try:
    from bayesian_changepoint_detection import online_changepoint_detection
    from bayesian_changepoint_detection.bocpd import ConstantHazard, StudentT
    BOCPD_AVAILABLE = True
except ImportError:
    BOCPD_AVAILABLE = False
    print("Warning: bayesian-changepoint-detection not available. Install with: pip install bayesian-changepoint-detection")


def bocpd_detection(data, hazard=250, alpha=0.1, beta=1.0, kappa=1.0, mu=0.0):
    """
    Bayesian Online Change Point Detection using the bayesian_changepoint_detection library.
    
    Parameters:
    -----------
    data : array-like
        Time series data
    hazard : float
        Hazard parameter (expected run length)
    alpha : float
        Student-t prior parameter
    beta : float
        Student-t prior parameter
    kappa : float
        Student-t prior parameter
    mu : float
        Student-t prior parameter
        
    Returns:
    --------
    results : dict
        Dictionary containing:
        - R : matrix of run length probabilities
        - maxes : most likely run lengths at each time point
        - change_points : detected change points
    """
    if not BOCPD_AVAILABLE:
        raise ImportError(
            "bayesian-changepoint-detection library not available. "
            "Install with: pip install bayesian-changepoint-detection"
        )
    
    data = np.array(data)
    
    # Remove NaN values
    valid_mask = ~np.isnan(data)
    valid_data = data[valid_mask]
    
    if len(valid_data) == 0:
        raise ValueError("No valid data points")
    
    # Create hazard function
    hazard_func = ConstantHazard(hazard)
    
    # Create prior distribution (Student-t)
    prior = StudentT(alpha=alpha, beta=beta, kappa=kappa, mu=mu)
    
    # Run online change point detection
    R, maxes = online_changepoint_detection(
        valid_data,
        hazard_func,
        prior
    )
    
    # Detect change points (where run length resets to 0 or very low)
    # Change points occur when maxes decreases significantly
    change_points = []
    for i in range(1, len(maxes)):
        if maxes[i] < maxes[i-1] * 0.5:  # Significant drop in run length
            change_points.append(i)
    
    # Map back to original indices if needed
    if len(change_points) > 0:
        original_indices = np.where(valid_mask)[0]
        change_points = [original_indices[cp] for cp in change_points if cp < len(original_indices)]
    
    results = {
        'R': R,
        'maxes': maxes,
        'change_points': np.array(change_points),
        'data': valid_data
    }
    
    return results


def detect_changes_bocpd(data, hazard=250, **kwargs):
    """
    Convenience function for BOCPD change detection.
    
    Parameters:
    -----------
    data : array-like
        Time series data
    hazard : float
        Hazard parameter
    **kwargs : dict
        Additional parameters for bocpd_detection
        
    Returns:
    --------
    results : dict
        BOCPD results dictionary
    """
    return bocpd_detection(data, hazard=hazard, **kwargs)


if __name__ == "__main__":
    if BOCPD_AVAILABLE:
        # Example usage
        np.random.seed(42)
        n = 100
        
        # Create data with a change point at index 50
        data = np.concatenate([
            np.random.normal(100, 10, 50),
            np.random.normal(150, 10, 50)
        ])
        
        results = detect_changes_bocpd(data, hazard=250)
        print(f"Change points detected at indices: {results['change_points']}")
    else:
        print("BOCPD library not available. Install with: pip install bayesian-changepoint-detection")

