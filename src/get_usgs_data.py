import requests
import pandas as pd
import io
import datetime
import sys

# CONFIGURATION
# Extended Range: 1990 to Present (2026)
START_DATE = "1990-01-01"
END_DATE = datetime.datetime.now().strftime("%Y-%m-%d") 
OUTPUT_FILE = "data/raw/nepal_earthquakes_1990_2026.csv"

# Nepal Region Bounding Box (Roughly 26-31N, 80-89E)
BASE_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
PARAMS = {
    "format": "csv",
    "starttime": START_DATE,
    "endtime": END_DATE,
    "minlatitude": "26.0",
    "maxlatitude": "31.0",
    "minlongitude": "80.0",
    "maxlongitude": "89.0",
    "minmagnitude": "2.5",  # Capture smaller events (foreshocks/aftershocks)
    "orderby": "time"
}

def fetch_data():
    """
    Fetch earthquake data from USGS API for Nepal region and save to CSV.
    
    Fetches data from 1990 to present day within the Nepal bounding box
    and saves it as a static CSV file for use in the machine learning pipeline.
    """
    print(f"[INFO] Fetching USGS Data from {START_DATE} to {END_DATE}...")
    print(f"[INFO] Target file: {OUTPUT_FILE}")
    
    try:
        response = requests.get(BASE_URL, params=PARAMS, timeout=60)
        
        if response.status_code == 200:
            # Parse CSV content
            df = pd.read_csv(io.StringIO(response.text))
            
            # Save to disk
            df.to_csv(OUTPUT_FILE, index=False)
            
            print(f"[SUCCESS] Acquired {len(df)} earthquake records.")
            print(f"[SUCCESS] Data saved to {OUTPUT_FILE}")
            
            # Basic validation stats
            if not df.empty:
                print(f"[DATA] Earliest event: {df['time'].min()}")
                print(f"[DATA] Latest event:   {df['time'].max()}")
        else:
            print(f"[ERROR] Failed to fetch data. Status Code: {response.status_code}")
            print(f"[ERROR] Response: {response.text}")
            sys.exit(1)

    except Exception as e:
        print(f"[CRITICAL] An error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    fetch_data()


