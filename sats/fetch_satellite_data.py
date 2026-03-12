import os
import sys
import logging
import json
import time
from catalogue_search import SpaceTrackFetcher

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    fetcher = SpaceTrackFetcher()
    
    # Target satellites (mix of low and high eccentricity for interesting regression)
    # We'll use a mix of names that should be in the catalogue
    target_names = [
        'ZARYA',
        'STARLINK-1007',
        'MOLNIYA',
        'GPS',
        'GOES 16',
        'NOAA 19',
        'HST',
        'ENVISAT',
        'XMM',
        'INTEGRAL'
    ]
    
    dataset = []
    
    for name in target_names:
        logging.info(f"Searching for satellite: {name}")
        # Search for the name to get NORAD ID
        results = fetcher.get_catalogue_by_pattern(name)
        if not results:
            logging.warning(f"No results for {name}")
            continue
            
        # Take the first match
        sat = results[0]
        norad_id = sat['NORAD_CAT_ID']
        sat_name = sat['SATNAME']
        
        logging.info(f"Fetching 40 orbits for {sat_name} (NORAD {norad_id})")
        
        # Modify query to get 200 entries of GP history
        url = f'https://www.space-track.org/basicspacedata/query/class/gp_history/NORAD_CAT_ID/{norad_id}/orderby/EPOCH%20desc/limit/200/format/json'
        
        try:
            response = fetcher.rate_limited_request('GET', url)
            history = response.json()
            
            if history:
                for entry in history:
                    # Keep more fields for orbit visualization
                    sample = {
                        'SATNAME': sat_name,
                        'NORAD_CAT_ID': norad_id,
                        'EPOCH': entry.get('EPOCH'),
                        'ECCENTRICITY': float(entry.get('ECCENTRICITY', 0)),
                        'MEAN_MOTION': float(entry.get('MEAN_MOTION', 0)),
                        'INCLINATION': float(entry.get('INCLINATION', 0))
                    }
                    dataset.append(sample)
                logging.info(f"Gathered {len(history)} samples for {sat_name}")
            else:
                logging.warning(f"No history found for {sat_name}")
        except Exception as e:
            logging.error(f"Failed to fetch history for {sat_name}: {e}")
            
    # Save to data directory
    os.makedirs(os.path.join(script_dir, 'data'), exist_ok=True)
    output_file = os.path.join(script_dir, 'data/satellite_orbits.json')
    with open(output_file, 'w') as f:
        json.dump(dataset, f, indent=2)
        
    logging.info(f"Saved {len(dataset)} samples to {output_file}")

if __name__ == "__main__":
    fetch_data()
