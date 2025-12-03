"""
Download JHU USA confirmed cases time-series data.
"""
import os
import requests
from pathlib import Path


def download_covid_data():
    """
    Downloads JHU USA confirmed cases time-series from GitHub.
    Saves to data/raw/ and caches for subsequent runs.
    """
    url = (
        "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
        "csse_covid_19_data/csse_covid_19_time_series/"
        "time_series_covid19_confirmed_US.csv"
    )
    
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "time_series_covid19_confirmed_US.csv"
    
    # Check if file already exists (caching)
    if output_path.exists():
        print(f"Data already cached at {output_path}")
        return str(output_path)
    
    print(f"Downloading COVID-19 data from {url}...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        output_path.write_text(response.text, encoding='utf-8')
        print(f"Successfully saved to {output_path}")
        return str(output_path)
    except Exception as e:
        print(f"Error downloading data: {e}")
        raise


if __name__ == "__main__":
    download_covid_data()

