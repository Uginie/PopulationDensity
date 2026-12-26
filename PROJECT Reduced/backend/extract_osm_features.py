import csv
import time
from pyproj import Transformer
import requests

#convert easting/northing to lat/lng
transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)

def en_to_latlon(easting, northing):
    lon, lat = transformer.transform(easting, northing)
    return lat, lon

def query_overpass(lat, lng, radius_m=1500, feature_type='roads'):
    #convert radius to degrees
    radius_deg = radius_m / 111000
    
    #create bounding box (south, west, north, east)
    bbox = f"{lat-radius_deg},{lng-radius_deg},{lat+radius_deg},{lng+radius_deg}"
    
    #set queries for each feature type
    queries = {
        'roads': 'way["highway"];',
        'buildings': 'way["building"];node["building"];',
        'landmarks': 'node["historic"];node["tourism"];way["historic"];way["tourism"];',
        'amenities': 'node["amenity"];way["amenity"];'
    }
    
    query = queries.get(feature_type, '')
    
    try:
        overpass_query = f"""
        [bbox:{bbox}];
        ({query});
        out count;
        """
        
        response = requests.post(
            'https://overpass-api.de/api/interpreter',
            data=overpass_query,
            timeout=10
        )
        response.raise_for_status()
        
        #parse count from response
        result_text = response.text
        if "Count" in result_text:
            parts = result_text.split("\n")
            for part in parts:
                if "Count" in part:
                    try:
                        count = int(part.split(":")[1].strip())
                        #normalized by area
                        area_km2 = 3.14159 * (radius_m / 1000) ** 2
                        density = count / area_km2 if area_km2 > 0 else 0
                        return density
                    except (IndexError, ValueError):
                        return 0
        return 0
    except Exception as e:
        print(f"Error querying {feature_type} at {lat},{lng}: {e}")
        return 0

def main():
    print("Loading LSOA centroids...")
    centroids = {}
    with open('LSOA_centroids.csv', 'r') as f:
        reader = csv.reader(f)
        next(reader)  #skips header
        for row in reader:
            code = row[1]
            easting = float(row[4])
            northing = float(row[5])
            lat, lon = en_to_latlon(easting, northing)
            centroids[code] = (lat, lon)
    
    print(f"Loaded {len(centroids)} centroids")
    
    print("\nExtracting OSM features...")
    
    output_file = 'osm_features_precomputed.csv'
    request_count = 0
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['code', 'road_density', 'building_density', 'landmark_density', 'amenity_density'])
        
        for i, (code, (lat, lon)) in enumerate(centroids.items()):
            #query each feature type
            road_density = query_overpass(lat, lon, 1500, 'roads')
            request_count += 1
            time.sleep(1)  #rate limit
            
            building_density = query_overpass(lat, lon, 1500, 'buildings')
            request_count += 1
            time.sleep(1)
            
            landmark_density = query_overpass(lat, lon, 1500, 'landmarks')
            request_count += 1
            time.sleep(1)
            
            amenity_density = query_overpass(lat, lon, 1500, 'amenities')
            request_count += 1
            time.sleep(1)
            
            writer.writerow([code, road_density, building_density, landmark_density, amenity_density])
            
            #progress update every 50 locations
            if (i + 1) % 50 == 0:
                print(f"Progress: {i+1}/{len(centroids)} locations ({request_count} API requests)")
            
            #small pause to be not get blocked by API
            if (i + 1) % 100 == 0:
                print("Pausing for 30 seconds to not get blocked by the Overpass API...")
                time.sleep(30)
    
    print(f"\nDone. Results have been saved to {output_file}")
    print(f"Total API requests: {request_count}")
    print(f"Estimated time taken: {request_count / 60:.1f} minutes")

if __name__ == '__main__':
    main()
