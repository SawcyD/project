"""
Download OWID vaccination data.
"""
import os
import requests
from pathlib import Path


def download_owid_vaccinations():
    """
    Downloads the OWID vaccination dataset from GitHub.
    Saves to data/raw/vaccinations.csv
    """
    url = (
        "https://raw.githubusercontent.com/owid/covid-19-data/master/"
        "public/data/vaccinations/vaccinations.csv"
    )
    
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "vaccinations.csv"
    
    # Check if file already exists (caching)
    if output_path.exists():
        print(f"Data already cached at {output_path}")
        return str(output_path)
    
    print(f"Downloading OWID vaccination data from {url}...")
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
    download_owid_vaccinations()

