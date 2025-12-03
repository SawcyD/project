"""
Preprocess COVID-19 data into weekly aggregated series.
"""
import pandas as pd
import numpy as np
from pathlib import Path


def load_covid_data(filepath="data/raw/time_series_covid19_confirmed_US.csv"):
    """Load JHU COVID-19 confirmed cases data."""
    df = pd.read_csv(filepath)
    return df


def load_oxcgrt_data(filepath="data/raw/oxcgrt.csv"):
    """Load Oxford Stringency Index data."""
    df = pd.read_csv(filepath)
    return df


def load_vaccination_data(filepath="data/raw/vaccinations.csv"):
    """Load OWID vaccination data."""
    df = pd.read_csv(filepath)
    return df


def aggregate_weekly_cases(df):
    """
    Aggregate daily COVID cases into weekly totals for USA.
    Returns DataFrame with weekly cases.
    """
    # Get date columns (columns that look like dates)
    date_cols = [col for col in df.columns if '/' in col]
    
    # Sum across all US states/regions for each date
    daily_totals = df[date_cols].sum(axis=0)
    
    # Convert to datetime
    daily_totals.index = pd.to_datetime(daily_totals.index, format='%m/%d/%y')
    daily_totals = daily_totals.sort_index()
    
    # Calculate daily new cases (difference)
    daily_new = daily_totals.diff().fillna(0)
    daily_new[daily_new < 0] = 0  # Remove negative values
    
    # Aggregate to weekly
    weekly_cases = daily_new.resample('W-SUN').sum()
    
    result_df = pd.DataFrame({
        'date': weekly_cases.index,
        'weekly_cases': weekly_cases.values
    })
    
    return result_df


def extract_weekly_vaccination_coverage(filepath="data/raw/vaccinations.csv"):
    """
    Extract weekly vaccination coverage for US only.
    Returns DataFrame with weekly vaccination coverage percentage.
    """
    df = load_vaccination_data(filepath)
    
    # Filter for US only
    us_df = df[df['location'] == 'United States'].copy()
    
    if us_df.empty:
        raise ValueError("No US data found in vaccinations file")
    
    # Convert date column
    us_df['date'] = pd.to_datetime(us_df['date'])
    us_df = us_df.sort_values('date')
    
    # Use people_vaccinated_per_hundred or total_vaccinations_per_hundred
    # If not available, calculate from total_vaccinations and population
    if 'people_vaccinated_per_hundred' in us_df.columns:
        coverage_col = 'people_vaccinated_per_hundred'
    elif 'total_vaccinations_per_hundred' in us_df.columns:
        coverage_col = 'total_vaccinations_per_hundred'
    else:
        # Fallback: estimate from total_vaccinations
        if 'total_vaccinations' in us_df.columns and 'population' in us_df.columns:
            us_df['coverage'] = (us_df['total_vaccinations'] / us_df['population']) * 100
            coverage_col = 'coverage'
        else:
            raise ValueError("No vaccination coverage column found")
    
    # Resample to weekly (take last value of each week)
    weekly_vacc = us_df.set_index('date')[coverage_col].resample('W-SUN').last()
    
    result_df = pd.DataFrame({
        'date': weekly_vacc.index,
        'vaccination_coverage': weekly_vacc.values
    })
    
    return result_df


def extract_weekly_stringency_index(filepath="data/raw/oxcgrt.csv"):
    """
    Extract weekly stringency index for US.
    Returns DataFrame with weekly stringency index.
    """
    df = load_oxcgrt_data(filepath)
    
    # Filter for US
    us_df = df[df['CountryName'] == 'United States'].copy()
    
    if us_df.empty:
        raise ValueError("No US data found in OxCGRT file")
    
    # Convert date column
    us_df['Date'] = pd.to_datetime(us_df['Date'], format='%Y%m%d')
    us_df = us_df.sort_values('Date')
    
    # Get stringency index column
    if 'StringencyIndex' not in us_df.columns:
        raise ValueError("StringencyIndex column not found")
    
    # Resample to weekly (take mean of each week)
    weekly_stringency = us_df.set_index('Date')['StringencyIndex'].resample('W-SUN').mean()
    
    result_df = pd.DataFrame({
        'date': weekly_stringency.index,
        'stringency_index': weekly_stringency.values
    })
    
    return result_df


def preprocess_all_data():
    """
    Main preprocessing function that combines all data sources.
    Returns merged DataFrame with weekly cases, vaccination coverage, and stringency index.
    """
    print("Loading and preprocessing data...")
    
    # Load and aggregate each dataset
    covid_df = load_covid_data()
    weekly_cases = aggregate_weekly_cases(covid_df)
    weekly_vacc = extract_weekly_vaccination_coverage()
    weekly_stringency = extract_weekly_stringency_index()
    
    # Merge on date
    merged = weekly_cases.merge(weekly_vacc, on='date', how='outer')
    merged = merged.merge(weekly_stringency, on='date', how='outer')
    merged = merged.sort_values('date').reset_index(drop=True)
    
    # Fill missing values forward
    merged = merged.ffill().fillna(0)
    
    # Save processed data
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "weekly_merged_data.csv"
    merged.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")
    
    return merged


if __name__ == "__main__":
    preprocess_all_data()

