"""
Data Processing Pipeline for Nepal Earthquake Prediction
=========================================================
Version 2.0 - Incorporates best practices from reference notebook:
- Log transform for depth (reduces skewness)
- Lat/Lon offset features (center around mean epicenter)
- Temporal causality with lagged rolling features
"""

import pandas as pd
import numpy as np
import os
import sys

# INPUT FILES
USGS_PATH = 'data/raw/nepal_earthquakes_1990_2026.csv'
NSC_PATH = 'data/raw/nsc_nepal_earthquakes_raw.csv'
# OUTPUT FILE
OUTPUT_PATH = 'data/processed/nepal_seismicity_master.csv'

# Minimum lag (in days) to prevent target leakage
MIN_LAG_DAYS = 1.0


def main():
    print("=" * 60)
    print("DATA PROCESSING PIPELINE v2.0 (Best Practices Edition)")
    print("=" * 60)

    # --- 1. Load USGS Data ---
    if not os.path.exists(USGS_PATH):
        print(f"[ERROR] USGS file not found: {USGS_PATH}")
        sys.exit(1)
    
    usgs = pd.read_csv(USGS_PATH)
    usgs = usgs.rename(columns={'time': 'dt', 'latitude': 'lat', 'longitude': 'lon', 'mag': 'mag', 'depth': 'depth', 'place': 'place'})
    usgs['source'] = 'usgs'
    usgs['dt'] = pd.to_datetime(usgs['dt'], utc=True)
    print(f"[LOAD] USGS Data: {len(usgs)} events")

    # --- 2. Load NSC Data (Optional) ---
    nsc = pd.DataFrame()
    if os.path.exists(NSC_PATH):
        nsc = pd.read_csv(NSC_PATH)
        nsc = nsc.rename(columns={'time_utc': 'dt', 'latitude': 'lat', 'longitude': 'lon', 'magnitude': 'mag', 'epicenter': 'place'})
        nsc['source'] = 'nsc'
        nsc['depth'] = np.nan
        nsc['dt'] = pd.to_datetime(nsc['date'] + ' ' + nsc['dt'], errors='coerce', utc=True)
        nsc = nsc.dropna(subset=['dt'])
        print(f"[LOAD] NSC Data: {len(nsc)} events")
    else:
        print(f"[WARN] NSC file not found ({NSC_PATH}). Skipping merger.")

    # --- 3. Merge & Deduplicate ---
    cols = ['dt', 'lat', 'lon', 'depth', 'mag', 'place', 'source']
    if not nsc.empty:
        master = pd.concat([usgs[cols], nsc[cols]], ignore_index=True)
        master = master.sort_values(by=['dt', 'source'], ascending=[True, False])
        master['time_round'] = master['dt'].dt.round('1min')
        before = len(master)
        master = master.drop_duplicates(subset=['time_round', 'lat'], keep='first')
        print(f"[DEDUP] Merged {before} -> {len(master)} events.")
        master = master.drop(columns=['time_round'])
    else:
        master = usgs[cols]

    # --- 4. Clean lat/lon ---
    master['lat'] = pd.to_numeric(master['lat'], errors='coerce')
    master['lon'] = pd.to_numeric(master['lon'], errors='coerce')
    master = master.dropna(subset=['lat', 'lon'])
    print(f"[CLEAN] After removing invalid lat/lon: {len(master)} events")
    
    # Count missing depths
    missing_depth_count = master['depth'].isna().sum()
    print(f"[INFO] Missing depths: {missing_depth_count} (imputed in training pipeline)")

    # =====================================================
    # NEW: BEST PRACTICES FROM REFERENCE NOTEBOOK
    # =====================================================
    
    # --- 5. Log Transform for Depth (reduces skewness) ---
    print("\n[FEAT] Applying depth log transform...")
    depth_valid = master['depth'].dropna()
    skewness_before = depth_valid.skew()
    print(f"       Depth skewness before: {skewness_before:.2f}")
    
    # Apply log1p transform (log(1+x) handles depth=0)
    master['depth_log'] = np.log1p(master['depth'])
    
    if not depth_valid.empty:
        skewness_after = np.log1p(depth_valid).skew()
        print(f"       Depth skewness after:  {skewness_after:.2f}")
        if skewness_before > 1 and skewness_after < skewness_before:
            print("       ✓ Log transform reduced skewness")
        else:
            print("       → Skewness acceptable, transform still applied for consistency")
    
    # --- 6. Lat/Lon Offset Features (center around mean epicenter) ---
    print("\n[FEAT] Computing lat/lon offset from mean epicenter...")
    mean_lat = master['lat'].mean()
    mean_lon = master['lon'].mean()
    
    master['lat_offset'] = master['lat'] - mean_lat
    master['lon_offset'] = master['lon'] - mean_lon
    
    print(f"       Mean epicenter: ({mean_lat:.4f}°N, {mean_lon:.4f}°E)")
    print(f"       Lat offset range: [{master['lat_offset'].min():.4f}, {master['lat_offset'].max():.4f}]")
    print(f"       Lon offset range: [{master['lon_offset'].min():.4f}, {master['lon_offset'].max():.4f}]")
    
    # Save mean epicenter for use in prediction (needed to transform new data)
    epicenter_path = 'data/processed/mean_epicenter.csv'
    pd.DataFrame({'mean_lat': [mean_lat], 'mean_lon': [mean_lon]}).to_csv(epicenter_path, index=False)
    print(f"       Mean epicenter saved to: {epicenter_path}")

    # --- 7. Cyclic Time Features ---
    print("\n[FEAT] Adding cyclic time features...")
    master['year'] = master['dt'].dt.year  # For temporal splitting
    master['month_sin'] = np.sin(2 * np.pi * master['dt'].dt.month / 12)
    master['month_cos'] = np.cos(2 * np.pi * master['dt'].dt.month / 12)
    master['hour_sin'] = np.sin(2 * np.pi * master['dt'].dt.hour / 24)
    master['hour_cos'] = np.cos(2 * np.pi * master['dt'].dt.hour / 24)
    
    # --- 8. Rolling Time-Series Features (with lag for temporal causality) ---
    print("\n[FEAT] Adding rolling time-series features (with 1-day lag)...")
    master = master.sort_values('dt').reset_index(drop=True)
    
    master['rolling_count_7d'] = 0
    master['rolling_count_30d'] = 0
    master['rolling_mean_mag_30d'] = 0.0
    master['days_since_last_major'] = np.nan
    
    times = master['dt'].values
    mags = master['mag'].values
    
    for i in range(len(master)):
        if i == 0:
            continue
            
        current_time = times[i]
        past_times = times[:i]
        past_mags = mags[:i]
        
        time_diffs = (current_time - past_times) / np.timedelta64(1, 'D')
        lagged_mask = time_diffs >= MIN_LAG_DAYS
        
        mask_7d = lagged_mask & (time_diffs <= 7)
        master.loc[i, 'rolling_count_7d'] = mask_7d.sum()
        
        mask_30d = lagged_mask & (time_diffs <= 30)
        master.loc[i, 'rolling_count_30d'] = mask_30d.sum()
        
        if mask_30d.sum() > 0:
            master.loc[i, 'rolling_mean_mag_30d'] = past_mags[mask_30d].mean()
        
        major_mask = (past_mags >= 5.0) & lagged_mask
        if major_mask.sum() > 0:
            master.loc[i, 'days_since_last_major'] = time_diffs[major_mask].min()
    
    master['days_since_last_major'] = master['days_since_last_major'].fillna(3650)
    
    # --- 9. Target Variable ---
    master['is_major'] = (master['mag'] >= 5.0).astype(int)
    
    # --- 10. Summary Statistics ---
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"Total events: {len(master)}")
    print(f"Date range: {master['dt'].min()} to {master['dt'].max()}")
    print(f"Major events (mag >= 5.0): {master['is_major'].sum()} ({master['is_major'].mean()*100:.1f}%)")
    print(f"Year distribution:")
    for year in sorted(master['year'].unique()):
        count = len(master[master['year'] == year])
        major = master[master['year'] == year]['is_major'].sum()
        print(f"  {year}: {count:4d} events ({major} major)")

    # Save
    os.makedirs('data/processed', exist_ok=True)
    master.to_csv(OUTPUT_PATH, index=False)
    print(f"\n[DONE] Processed data saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
