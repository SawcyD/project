"""
Download Oxford Stringency Index data.
"""
import os
import requests
from pathlib import Path


def download_oxcgrt():
    """
    Downloads the Oxford Stringency Index CSV from GitHub.
    Saves to data/raw/oxcgrt.csv
    """
    url = (
        "https://raw.githubusercontent.com/OxCGRT/covid-policy-tracker/master/"
        "data/OxCGRT_latest.csv"
    )
    
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "oxcgrt.csv"
    
    # Check if file already exists (caching)
    if output_path.exists():
        print(f"Data already cached at {output_path}")
        return str(output_path)
    
    print(f"Downloading Oxford Stringency Index data from {url}...")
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
    download_oxcgrt()

