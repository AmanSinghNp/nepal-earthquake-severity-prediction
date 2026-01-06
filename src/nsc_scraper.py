import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import math
import urllib3

# Disable SSL warnings (site has expired certificate)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# CONFIGURATION
BASE_URL = "https://www.seismonepal.gov.np/earthquakes/index"
OUTPUT_FILE = "data/raw/nsc_nepal_earthquakes_raw.csv"

def parse_nsc_row(row):
    """
    Parses a single <tr> element from the NSC table.
    """
    cols = row.find_all('td')
    if not cols or len(cols) < 7:
        return None
    
    # Column Indices based on your HTML file:
    # 0: Index (#)
    # 1: Date (Mixed BS/AD)
    # 2: Time (Mixed Local/UTC)
    # 3: Latitude
    # 4: Longitude
    # 5: Magnitude
    # 6: Epicenter
    
    # --- 1. Extract Date (Target: A.D.) ---
    # Example text: "B.S.: 2082-05-06\nA.D.: 2025-08-22"
    raw_date = cols[1].get_text(separator="|").strip()
    try:
        # Split by pipe or newline, look for part containing "A.D."
        date_part = [p for p in raw_date.split('|') if 'A.D.' in p][0]
        date_ad = date_part.replace('A.D.:', '').strip()
    except (IndexError, ValueError):
        date_ad = raw_date  # Fallback: keep raw if parse fails

    # --- 2. Extract Time (Target: UTC) ---
    # Example text: "Local: 23:15\nUTC: 17:30"
    raw_time = cols[2].get_text(separator="|").strip()
    try:
        time_part = [p for p in raw_time.split('|') if 'UTC' in p][0]
        time_utc = time_part.replace('UTC:', '').strip()
    except (IndexError, ValueError):
        time_utc = raw_time # Fallback

    # --- 3. Clean Epicenter ---
    # The epicenter text often has an <a> tag inside, just get text
    epicenter = cols[6].text.strip().replace('*', '')

    return {
        'date': date_ad,
        'time_utc': time_utc,
        'latitude': cols[3].text.strip(),
        'longitude': cols[4].text.strip(),
        'magnitude': cols[5].text.strip(),
        'epicenter': epicenter
    }

def get_total_pages(soup):
    """
    Finds the total items (e.g., 1,256) and calculates pages.
    HTML: <div class="summary">Showing <b>1-20</b> of <b>1,256</b> items.</div>
    """
    try:
        summary_div = soup.find('div', class_='summary')
        if summary_div:
            # Get the '1,256' string. It's usually the last bold tag.
            b_tags = summary_div.find_all('b')
            if b_tags:
                total_items_str = b_tags[-1].text.replace(',', '')
                total_items = int(total_items_str)
                # 20 items per page is standard for this framework (Yii)
                pages = math.ceil(total_items / 20)
                print(f"Found {total_items} total items, calculating {pages} pages.")
                return pages
    except Exception as e:
        print(f"Warning: Could not auto-detect page count ({e}). Defaulting to 65.")
    return 65 # Fallback safety

def run_scraper():
    print("--- 🇳🇵 Starting NSC Nepal Scraper ---")
    print("⚠️  Note: SSL verification disabled (site has expired certificate)")
    
    # 1. Get Initial Page to determine count
    print("Fetching Page 1 to calculate total pages...")
    first_page = requests.get(f"{BASE_URL}?page=1", verify=False, timeout=15)
    soup_init = BeautifulSoup(first_page.content, 'html.parser')
    total_pages = get_total_pages(soup_init)
    
    # Debug: Print summary div to see what we're detecting
    summary_div = soup_init.find('div', class_='summary')
    if summary_div:
        print(f"Summary text found: {summary_div.text.strip()}")
    
    print(f"Detected {total_pages} total pages to scrape.")
    
    # Safety check: if we detect fewer than 50 pages but expect ~1200 rows, something's wrong
    if total_pages < 50:
        print(f"⚠️  Warning: Only {total_pages} pages detected. Expected ~63 pages for 1200+ rows.")
        print("   Will try to scrape up to page 70 as a safety measure...")
        max_pages = 70
    else:
        max_pages = total_pages
    
    all_quakes = []
    pages_with_errors = []
    pages_with_no_data = []
    consecutive_empty = 0
    
    # 2. Loop through all pages
    for page in range(1, max_pages + 1):
        print(f"Scraping Page {page}/{max_pages}... (Found {len(all_quakes)} so far)", end="\r")
        
        try:
            url = f"{BASE_URL}?page={page}"
            response = requests.get(url, verify=False, timeout=15)
            
            if response.status_code != 200:
                print(f"\nError: Failed to load page {page} (Status {response.status_code})")
                pages_with_errors.append(page)
                consecutive_empty += 1
                if consecutive_empty >= 3:
                    print(f"\n⚠️  Stopping early: {consecutive_empty} consecutive pages failed.")
                    break
                continue

            soup = BeautifulSoup(response.content, 'html.parser')
            table = soup.find('table', class_='table table-striped table-bordered')
            
            if not table:
                print(f"\nWarning: No table found on page {page}. Skipping.")
                pages_with_no_data.append(page)
                consecutive_empty += 1
                if consecutive_empty >= 3:
                    print(f"\n⚠️  Stopping early: {consecutive_empty} consecutive pages had no data.")
                    break
                continue

            # Parse rows
            tbody = table.find('tbody')
            if not tbody:
                print(f"\nWarning: No tbody found on page {page}. Skipping.")
                pages_with_no_data.append(page)
                consecutive_empty += 1
                if consecutive_empty >= 3:
                    print(f"\n⚠️  Stopping early: {consecutive_empty} consecutive pages had no data.")
                    break
                continue
                
            rows = tbody.find_all('tr')
            page_count = 0
            for row in rows:
                data = parse_nsc_row(row)
                if data:
                    all_quakes.append(data)
                    page_count += 1
            
            if page_count == 0:
                pages_with_no_data.append(page)
                consecutive_empty += 1
                if consecutive_empty >= 3:
                    print(f"\n⚠️  Stopping early: {consecutive_empty} consecutive pages had no data.")
                    break
            else:
                consecutive_empty = 0  # Reset counter if we got data
            
            # Rate Limiting (Don't crash their server)
            time.sleep(random.uniform(0.5, 1.5))
            
        except Exception as e:
            print(f"\nCritical Error on page {page}: {e}")
            pages_with_errors.append(page)
            import traceback
            traceback.print_exc()

    # 3. Save Data
    print(f"\n\n--- Scrape Complete ---")
    print(f"Extracted {len(all_quakes)} earthquakes.")
    
    if pages_with_errors:
        print(f"⚠️  {len(pages_with_errors)} pages had errors: {pages_with_errors[:10]}...")
    if pages_with_no_data:
        print(f"⚠️  {len(pages_with_no_data)} pages had no data: {pages_with_no_data[:10]}...")
    
    df = pd.DataFrame(all_quakes)
    
    # Basic cleanup before saving
    initial_count = len(df)
    df.drop_duplicates(inplace=True)
    final_count = len(df)
    if initial_count != final_count:
        print(f"Removed {initial_count - final_count} duplicate rows.")
    
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Data saved to: {OUTPUT_FILE}")
    print(f"📊 Total unique earthquakes: {final_count}")

if __name__ == "__main__":
    run_scraper()

