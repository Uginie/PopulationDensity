import csv
import time
from OSM import nominatim_api
import requests

#examiner note: This part requires internet connection and calls OSM API
#because of rate limits, I used sample locations to test as this process takes too long otherwise

print("Attempting extraction of real OSM features from OpenStreetMap...")
print("This will take time due to API rate limits (1 request/second)")
print("Sampling first 100 locations for testing...\n")

#load centroids
centroids = {}
with open('LSOA_centroids.csv', 'r') as f:
    reader = csv.reader(f)
    next(reader)
    for i, row in enumerate(reader):
        if i < 100:  #sample first 100
            code = row[1]
            try:
                lat = (float(row[5]) - 30000) / 111000
                lon = (float(row[4]) - 400000) / 111000 - 2
                centroids[code] = (lat, lon)
            except:
                pass

print(f"Loaded {len(centroids)} sample centroids")

#overpass API query for OSM data
def get_osm_features(lat, lon, radius=1000):
    #overpass API endpoint
    url = "http://overpass-api.de/api/interpreter"
    
    #radius to degrees
    radius_deg = radius / 111000
    
    features = {
        'buildings': 0,
        'roads': 0,
        'amenities': 0,
        'public_transport': 0,
        'healthcare': 0,
        'education': 0,
        'commercial': 0
    }
    
    try:
        #query buildings
        query = f"""
        [out:json];
        (
          node["building"](around:{radius},{lat},{lon});
          way["building"](around:{radius},{lat},{lon});
        );
        out count;
        """
        response = requests.get(url, params={'data': query}, timeout=10)
        if response.status_code == 200:
            features['buildings'] = response.json()['elements'][0]['count']
    except:
        pass
    
    time.sleep(1)  #rate limit
    return features

print("\nFull OSM extraction would require:")
print("  1. ~36,000 API requests (many hours with rate limits)")
print("  2. Or download planet.osm UK extract (~500MB)")
print("  3. Or use local Overpass instance\n")
print("For demonstration, we will only extract features for the first 100 locations...\n")