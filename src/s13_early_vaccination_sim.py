"""
Early vaccination scenario simulation.
"""
import pandas as pd
import numpy as np
from pathlib import Path


def load_vaccination_data(filepath="data/raw/vaccinations.csv"):
    """Load OWID vaccination data."""
    df = pd.read_csv(filepath)
    return df


def shift_vaccination_coverage_backward(df, weeks_earlier=4):
    """
    Simulate earlier vaccination by shifting coverage backwards in time.
    
    Parameters:
    -----------
    df : DataFrame
        Vaccination data with 'date' and coverage columns
    weeks_earlier : int
        Number of weeks to shift vaccination earlier
        
    Returns:
    --------
    shifted_df : DataFrame
        DataFrame with shifted vaccination coverage
    """
    df = df.copy()
    
    # Ensure date column is datetime
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    else:
        raise ValueError("DataFrame must have 'date' column")
    
    # Identify coverage column
    coverage_col = None
    for col in ['people_vaccinated_per_hundred', 'total_vaccinations_per_hundred', 
                'vaccination_coverage']:
        if col in df.columns:
            coverage_col = col
            break
    
    if coverage_col is None:
        raise ValueError("No vaccination coverage column found")
    
    # Sort by date
    df = df.sort_values('date').reset_index(drop=True)
    
    # Shift dates backward (earlier)
    df['date'] = df['date'] - pd.Timedelta(weeks=weeks_earlier)
    
    # Interpolate/extrapolate coverage to fill gaps
    # For dates before original start, assume linear ramp-up from 0
    min_original_date = df['date'].min()
    
    # Create shifted DataFrame
    shifted_df = df[['date', coverage_col]].copy()
    shifted_df.columns = ['date', 'vaccination_coverage']
    
    # Fill any missing values with forward fill
    shifted_df = shifted_df.sort_values('date').reset_index(drop=True)
    shifted_df['vaccination_coverage'] = shifted_df['vaccination_coverage'].ffill().fillna(0)
    
    return shifted_df


def simulate_early_vaccination(filepath="data/raw/vaccinations.csv", 
                               weeks_earlier=4, country='United States'):
    """
    Simulate earlier vaccination scenario.
    
    Parameters:
    -----------
    filepath : str
        Path to vaccinations CSV file
    weeks_earlier : int
        Number of weeks to shift vaccination earlier
    country : str
        Country to simulate (default 'United States')
        
    Returns:
    --------
    scenario_df : DataFrame
        DataFrame with shifted vaccination coverage scenario
    """
    print(f"Simulating {weeks_earlier} weeks earlier vaccination scenario...")
    
    # Load vaccination data
    df = load_vaccination_data(filepath)
    
    # Filter for specified country
    if 'location' in df.columns:
        df = df[df['location'] == country].copy()
    elif 'country' in df.columns:
        df = df[df['country'] == country].copy()
    else:
        raise ValueError("No location/country column found")
    
    if df.empty:
        raise ValueError(f"No data found for {country}")
    
    # Shift vaccination coverage backward
    scenario_df = shift_vaccination_coverage_backward(df, weeks_earlier=weeks_earlier)
    
    # Save scenario
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"early_vaccination_{weeks_earlier}weeks.csv"
    scenario_df.to_csv(output_path, index=False)
    print(f"Early vaccination scenario saved to {output_path}")
    
    return scenario_df


if __name__ == "__main__":
    # Example usage
    try:
        scenario = simulate_early_vaccination(weeks_earlier=4)
        print(f"Scenario shape: {scenario.shape}")
        print(f"Date range: {scenario['date'].min()} to {scenario['date'].max()}")
    except FileNotFoundError:
        print("Vaccination data file not found. Run s03_download_owid_vaccinations.py first.")

