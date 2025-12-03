"""
Delayed lockdown scenario simulation using growth extrapolation.
"""
import pandas as pd
import numpy as np
from pathlib import Path


def load_stringency_data(filepath="data/raw/oxcgrt.csv"):
    """Load Oxford Stringency Index data."""
    df = pd.read_csv(filepath)
    return df


def compute_growth_rate(cases, window=3):
    """
    Compute growth rate from case data.
    
    Parameters:
    -----------
    cases : array-like
        Case counts
    window : int
        Window size for computing growth rate
        
    Returns:
    --------
    growth_rate : array
        Growth rates
    """
    cases = np.array(cases)
    growth_rate = np.zeros(len(cases))
    
    for i in range(window, len(cases)):
        if cases[i-window] > 0:
            growth_rate[i] = (cases[i] - cases[i-window]) / cases[i-window]
        else:
            growth_rate[i] = 0
    
    return growth_rate


def extrapolate_cases_with_growth(cases, growth_rate, n_periods):
    """
    Extrapolate cases using growth rate.
    
    Parameters:
    -----------
    cases : array-like
        Current case counts
    growth_rate : float or array-like
        Growth rate(s) to use for extrapolation
    n_periods : int
        Number of periods to extrapolate
        
    Returns:
    --------
    extrapolated : array
        Extrapolated case counts
    """
    cases = np.array(cases)
    
    if isinstance(growth_rate, (int, float)):
        growth_rate = np.full(n_periods, growth_rate)
    else:
        growth_rate = np.array(growth_rate)
        if len(growth_rate) < n_periods:
            # Use average growth rate if not enough values
            avg_growth = np.mean(growth_rate[growth_rate != 0])
            growth_rate = np.full(n_periods, avg_growth)
        else:
            growth_rate = growth_rate[:n_periods]
    
    # Start from last observed case count
    last_case = cases[-1] if len(cases) > 0 else 0
    extrapolated = np.zeros(n_periods)
    
    for i in range(n_periods):
        last_case = last_case * (1 + growth_rate[i])
        extrapolated[i] = max(0, last_case)  # Ensure non-negative
    
    return extrapolated


def simulate_delayed_lockdown(cases_data, stringency_data, delay_weeks=2, 
                               lockdown_date=None, country='United States'):
    """
    Simulate delayed lockdown scenario using growth extrapolation.
    
    Parameters:
    -----------
    cases_data : DataFrame
        Cases data with 'date' and case count column
    stringency_data : DataFrame
        Stringency index data
    delay_weeks : int
        Number of weeks to delay lockdown
    lockdown_date : str or datetime, optional
        Actual lockdown date (if None, uses first high stringency date)
    country : str
        Country name
        
    Returns:
    --------
    scenario_df : DataFrame
        DataFrame with delayed lockdown scenario cases
    """
    print(f"Simulating {delay_weeks} weeks delayed lockdown scenario...")
    
    # Prepare cases data
    if isinstance(cases_data, pd.Series):
        cases_df = pd.DataFrame({'date': cases_data.index, 'cases': cases_data.values})
    else:
        cases_df = cases_data.copy()
    
    if 'date' in cases_df.columns:
        cases_df['date'] = pd.to_datetime(cases_df['date'])
    else:
        raise ValueError("Cases data must have 'date' column")
    
    # Identify cases column
    cases_col = None
    for col in ['weekly_cases', 'cases', 'confirmed_cases']:
        if col in cases_df.columns:
            cases_col = col
            break
    
    if cases_col is None and len(cases_df.columns) == 2:
        cases_col = cases_df.columns[1]  # Assume second column is cases
    elif cases_col is None:
        raise ValueError("Could not identify cases column")
    
    cases_df = cases_df.sort_values('date').reset_index(drop=True)
    
    # Find lockdown date from stringency data
    if lockdown_date is None:
        # Filter stringency data for country
        if 'CountryName' in stringency_data.columns:
            str_df = stringency_data[stringency_data['CountryName'] == country].copy()
        else:
            str_df = stringency_data.copy()
        
        if 'Date' in str_df.columns:
            str_df['Date'] = pd.to_datetime(str_df['Date'], format='%Y%m%d', errors='coerce')
        elif 'date' in str_df.columns:
            str_df['date'] = pd.to_datetime(str_df['date'])
            str_df['Date'] = str_df['date']
        
        str_df = str_df.sort_values('Date')
        
        # Find first date with high stringency (>50)
        if 'StringencyIndex' in str_df.columns:
            high_str = str_df[str_df['StringencyIndex'] > 50]
            if not high_str.empty:
                lockdown_date = high_str['Date'].iloc[0]
            else:
                # Use median date as fallback
                lockdown_date = cases_df['date'].iloc[len(cases_df) // 2]
        else:
            lockdown_date = cases_df['date'].iloc[len(cases_df) // 2]
    else:
        lockdown_date = pd.to_datetime(lockdown_date)
    
    # Find index of lockdown date in cases data
    lockdown_idx = cases_df[cases_df['date'] <= lockdown_date].index
    if len(lockdown_idx) > 0:
        lockdown_idx = lockdown_idx[-1]
    else:
        lockdown_idx = len(cases_df) // 2
    
    # Get pre-lockdown cases and compute growth rate
    pre_lockdown_cases = cases_df[cases_col].iloc[:lockdown_idx+1].values
    growth_rate = compute_growth_rate(pre_lockdown_cases)
    avg_growth = np.mean(growth_rate[growth_rate != 0]) if np.any(growth_rate != 0) else 0.1
    
    # Extrapolate cases for delay period
    delay_periods = delay_weeks
    extrapolated_cases = extrapolate_cases_with_growth(
        pre_lockdown_cases,
        avg_growth,
        delay_periods
    )
    
    # Create scenario DataFrame
    scenario_dates = pd.date_range(
        start=cases_df['date'].iloc[lockdown_idx],
        periods=delay_periods,
        freq='W'
    )
    
    scenario_df = pd.DataFrame({
        'date': scenario_dates,
        'delayed_scenario_cases': extrapolated_cases,
        'original_cases': cases_df[cases_col].iloc[lockdown_idx:lockdown_idx+delay_periods].values 
                          if lockdown_idx+delay_periods <= len(cases_df) 
                          else cases_df[cases_col].iloc[lockdown_idx:].values
    })
    
    # Save scenario
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"delayed_lockdown_{delay_weeks}weeks.csv"
    scenario_df.to_csv(output_path, index=False)
    print(f"Delayed lockdown scenario saved to {output_path}")
    
    return scenario_df


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=100, freq='W')
    cases = pd.DataFrame({
        'date': dates,
        'weekly_cases': np.random.poisson(100, size=100)
    })
    
    # Mock stringency data
    str_data = pd.DataFrame({
        'CountryName': ['United States'] * 100,
        'Date': dates[:100],
        'StringencyIndex': np.random.uniform(0, 100, 100)
    })
    
    scenario = simulate_delayed_lockdown(cases, str_data, delay_weeks=2)
    print(f"Scenario shape: {scenario.shape}")

