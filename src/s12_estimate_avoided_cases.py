"""
Estimate avoided cases using counterfactual forecasts.
"""
import pandas as pd
import numpy as np


def compute_avoided_cases(observed_cases, counterfactual_forecast):
    """
    Compute weekly avoided cases by comparing observed to counterfactual.
    
    Parameters:
    -----------
    observed_cases : array-like
        Observed case counts
    counterfactual_forecast : DataFrame
        Counterfactual forecast with 'counterfactual_forecast' column
        
    Returns:
    --------
    avoided_df : DataFrame
        DataFrame with weekly avoided cases and confidence intervals
    """
    observed_cases = np.array(observed_cases)
    counterfactual = np.array(counterfactual_forecast['counterfactual_forecast'])
    
    # Ensure same length
    min_len = min(len(observed_cases), len(counterfactual))
    observed_cases = observed_cases[:min_len]
    counterfactual = counterfactual[:min_len]
    
    # Compute avoided cases (counterfactual - observed)
    weekly_avoided = counterfactual - observed_cases
    
    # Get confidence intervals for avoided cases
    if 'counterfactual_lower' in counterfactual_forecast.columns:
        counterfactual_lower = np.array(counterfactual_forecast['counterfactual_lower'])[:min_len]
        counterfactual_upper = np.array(counterfactual_forecast['counterfactual_upper'])[:min_len]
        
        # Avoided cases CI (conservative: use lower bound of counterfactual)
        avoided_lower = counterfactual_lower - observed_cases
        avoided_upper = counterfactual_upper - observed_cases
    else:
        # If no CI available, use point estimate with some uncertainty
        std_estimate = np.sqrt(counterfactual)  # Poisson-like uncertainty
        avoided_lower = weekly_avoided - 1.96 * std_estimate
        avoided_upper = weekly_avoided + 1.96 * std_estimate
    
    # Create DataFrame
    avoided_df = pd.DataFrame({
        'date': counterfactual_forecast['date'].iloc[:min_len],
        'observed_cases': observed_cases,
        'counterfactual_forecast': counterfactual,
        'weekly_avoided': weekly_avoided,
        'avoided_lower': avoided_lower,
        'avoided_upper': avoided_upper
    })
    
    return avoided_df


def compute_total_avoided(avoided_df):
    """
    Compute total avoided cases and confidence interval.
    
    Parameters:
    -----------
    avoided_df : DataFrame
        DataFrame with weekly avoided cases
        
    Returns:
    --------
    total_stats : dict
        Dictionary with total avoided cases and CI
    """
    total_avoided = avoided_df['weekly_avoided'].sum()
    
    # Sum of lower and upper bounds for total CI
    total_lower = avoided_df['avoided_lower'].sum()
    total_upper = avoided_df['avoided_upper'].sum()
    
    # Ensure non-negative (can't have negative avoided cases)
    total_avoided = max(0, total_avoided)
    total_lower = max(0, total_lower)
    
    total_stats = {
        'total_avoided': total_avoided,
        'total_lower': total_lower,
        'total_upper': total_upper,
        'n_weeks': len(avoided_df)
    }
    
    return total_stats


def estimate_avoided_cases(observed_cases, counterfactual_forecast):
    """
    Complete pipeline to estimate avoided cases.
    
    Parameters:
    -----------
    observed_cases : array-like
        Observed case counts
    counterfactual_forecast : DataFrame
        Counterfactual forecast DataFrame
        
    Returns:
    --------
    results : dict
        Dictionary containing:
        - weekly_avoided : DataFrame with weekly avoided cases
        - total_stats : dictionary with total avoided cases
    """
    print("Computing avoided cases...")
    
    # Compute weekly avoided cases
    weekly_avoided = compute_avoided_cases(observed_cases, counterfactual_forecast)
    
    # Compute total avoided cases
    total_stats = compute_total_avoided(weekly_avoided)
    
    print(f"Total avoided cases: {total_stats['total_avoided']:.0f} "
          f"(95% CI: {total_stats['total_lower']:.0f} - {total_stats['total_upper']:.0f})")
    
    results = {
        'weekly_avoided': weekly_avoided,
        'total_stats': total_stats
    }
    
    return results


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    n = 20
    
    # Simulated observed cases (lower than counterfactual)
    observed = np.random.poisson(80, size=n)
    
    # Simulated counterfactual forecast
    counterfactual_df = pd.DataFrame({
        'date': pd.date_range('2021-06-01', periods=n, freq='W'),
        'counterfactual_forecast': np.random.poisson(120, size=n),
        'counterfactual_lower': np.random.poisson(100, size=n),
        'counterfactual_upper': np.random.poisson(140, size=n)
    })
    
    results = estimate_avoided_cases(observed, counterfactual_df)
    print(f"Weekly avoided cases:\n{results['weekly_avoided'].head()}")

