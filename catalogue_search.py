import os
import sys
import logging
import time
import requests
import json
from datetime import datetime, timedelta
from ratelimit import limits, sleep_and_retry, RateLimitException

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_constant(filename, constant_name):
    """Find and read constant from login.py in parent directories"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    while current_dir != '/':
        filepath = os.path.join(current_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r') as file:
                for line in file:
                    if line.startswith(constant_name + ' ='):
                        return line.split('=')[1].strip().strip("'\"")
        current_dir = os.path.dirname(current_dir)
    raise ValueError(f"Constant {constant_name} not found in {filename}")

USERNAME = get_constant('login.py', 'USERNAME')
PASSWORD = get_constant('login.py', 'PASSWORD')

BASE_URL = 'https://www.space-track.org'
LOGIN_URL = f'{BASE_URL}/ajaxauth/login'
QUERY_URL = f'{BASE_URL}/basicspacedata/query'

class SpaceTrackFetcher:
    def __init__(self):
        self.session = requests.Session()
        self.request_count = 0
        self.last_login = datetime.now()
        self.backoff_multiplier = 1
        self.login()

    def login(self):
        """Login to Space Track"""
        data = {'identity': USERNAME, 'password': PASSWORD}
        response = self.session.post(LOGIN_URL, data=data)
        response.raise_for_status()
        logging.info("Logged in successfully to Space Track")
        self.last_login = datetime.now()

    @sleep_and_retry
    @limits(calls=20, period=60)  # Conservative: 20 requests per minute (was 30)
    @limits(calls=200, period=3600)  # 200 per hour (was 300)
    def rate_limited_request(self, method, url, **kwargs):
        """Make rate-limited request with exponential backoff"""
        # Re-login every hour to keep session fresh
        if (datetime.now() - self.last_login).total_seconds() > 3600:
            logging.info("Re-logging in to refresh session...")
            self.login()
        
        # Set default timeout if not provided
        if 'timeout' not in kwargs:
            kwargs['timeout'] = 15
        
        try:
            # Add slight delay between requests to be extra conservative
            time.sleep(0.5)
            
            response = self.session.request(method, url, **kwargs)
            self.request_count += 1
            
            # Check for rate limit error in response
            if response.status_code == 429:
                logging.warning("Rate limit 429 response - backing off aggressively")
                wait_time = min(60, 10 * self.backoff_multiplier)
                self.backoff_multiplier = min(5, self.backoff_multiplier + 1)
                logging.warning(f"Backing off for {wait_time} seconds...")
                time.sleep(wait_time)
                return self.rate_limited_request(method, url, **kwargs)
            
            response.raise_for_status()
            
            # Reset backoff on success
            self.backoff_multiplier = 1
            return response
            
        except RateLimitException as e:
            wait_time = getattr(e, 'period_remaining', 30)
            logging.warning(f"Rate limit exception. Waiting {wait_time:.2f} seconds...")
            time.sleep(wait_time + 5)  # Add extra 5 second buffer
            return self.rate_limited_request(method, url, **kwargs)
        except requests.exceptions.Timeout:
            logging.warning("Request timeout - waiting before retry...")
            time.sleep(10)
            return self.rate_limited_request(method, url, **kwargs)
        except requests.exceptions.RequestException as e:
            if '403' in str(e) or 'rate' in str(e).lower():
                logging.warning(f"Rate limit or auth error: {e} - waiting...")
                time.sleep(30)
                return self.rate_limited_request(method, url, **kwargs)
            raise

    def get_catalogue_by_pattern(self, pattern):
        """Query satcat to get all satellites matching a pattern"""
        url = f'{QUERY_URL}/class/satcat/SATNAME/~~{pattern}/orderby/NORAD_CAT_ID%20asc/format/json'
        logging.info(f"Fetching catalogue for pattern: {pattern}")
        
        response = self.rate_limited_request('GET', url)
        data = response.json()
        
        logging.info(f"Found {len(data)} satellites matching '{pattern}'")
        return data

    def get_gp_history(self, norad_id):
        """Get latest GP history entry for a NORAD ID"""
        url = f'{QUERY_URL}/class/gp_history/NORAD_CAT_ID/{norad_id}/orderby/EPOCH%20desc/limit/1/format/json'
        
        try:
            response = self.rate_limited_request('GET', url)
            data = response.json()
            return data[0] if data else None
        except Exception as e:
            logging.warning(f"Failed to get GP history for NORAD {norad_id}: {e}")
            return None

def main(itl_pattern='HAWK', output_file='itl_orbits.json'):
    """
    Main function to fetch ITL designators and their orbital data
    
    Args:
        itl_pattern: Satellite name pattern to search (e.g., 'HAWK', 'STARLINK')
        output_file: Where to save the combined JSON data
    """
    
    fetcher = SpaceTrackFetcher()
    
    # Step 1: Get catalogue data for all matching satellites
    catalogue = fetcher.get_catalogue_by_pattern(itl_pattern)
    
    if not catalogue:
        logging.error(f"No satellites found matching pattern '{itl_pattern}'")
        return
    
    # Step 2: Fetch GP history for each satellite
    combined_data = []
    
    print(f"\n{'NORAD':<10} {'Satellite Name':<25} {'Status':<20}")
    print("-" * 60)
    
    for i, sat in enumerate(catalogue):
        norad_id = sat['NORAD_CAT_ID']
        sat_name = sat['SATNAME']
        
        # Get orbital data
        gp = fetcher.get_gp_history(norad_id)
        
        if gp:
            # Combine catalogue and GP history data
            combined = {**sat, **gp}
            combined_data.append(combined)
            epoch = gp.get('EPOCH', 'N/A')
            print(f"{norad_id:<10} {sat_name:<25} ✓ {epoch}")
        else:
            print(f"{norad_id:<10} {sat_name:<25} ✗ No orbit data")
        
        # Progress indicator
        if (i + 1) % 10 == 0:
            logging.info(f"Processed {i + 1}/{len(catalogue)} satellites")
    
    # Step 3: Save combined data
    print(f"\n{'-' * 60}")
    logging.info(f"Successfully fetched data for {len(combined_data)} satellites")
    logging.info(f"Total API requests made: {fetcher.request_count}")
    
    with open(output_file, 'w') as f:
        json.dump(combined_data, f, indent=2)
    
    logging.info(f"Saved to {output_file}")
    
    return combined_data

if __name__ == "__main__":
    pattern = sys.argv[1] if len(sys.argv) > 1 else 'HAWK'
    output = sys.argv[2] if len(sys.argv) > 2 else 'itl_orbits.json'
    
    t0 = time.perf_counter()
    main(pattern, output)
    t1 = time.perf_counter()
    
    elapsed_minutes = (t1 - t0) / 60
    print(f'\nTotal time: {elapsed_minutes:.2f} minutes')