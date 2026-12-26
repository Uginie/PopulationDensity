import csv
import time
import random
from pyproj import Transformer
import requests

#convert easting/northing to lat/lng
transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)

def en_to_latlon(easting, northing):
    lon, lat = transformer.transform(easting, northing)
    return lat, lon

def query_overpass(lat, lng, radius_m=1500, feature_type='roads'):
    time.sleep(0.5)  #rate limiting between queries
    radius_deg = radius_m / 111000
    bbox = f"{lat-radius_deg},{lng-radius_deg},{lat+radius_deg},{lng+radius_deg}"
    
    queries = {
        'residential': 'way["building"~"residential|apartments|house"];node["building"~"residential|apartments|house"];',
        'roads': 'way["highway"];',
        'amenities': 'node["amenity"];way["amenity"];',
        'transport': 'node["amenity"~"bus_station|train_station|taxi"];way["railway"];node["railway"~"station|halt"];',
        'healthcare': 'node["amenity"~"hospital|clinic|doctors|dentist|pharmacy"];way["amenity"~"hospital|clinic"];',
        'education': 'node["amenity"~"school|university|college|kindergarten"];way["amenity"~"school|university"];',
        'commercial': 'node["shop"];way["shop"];node["office"];way["office"];node["amenity"~"marketplace|supermarket"];way["amenity"~"marketplace|supermarket"];'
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
        
        result_text = response.text
        if "Count" in result_text:
            parts = result_text.split("\n")
            for part in parts:
                if "Count" in part:
                    try:
                        count = int(part.split(":")[1].strip())
                        area_km2 = 3.14159 * (radius_m / 1000) ** 2
                        return count / area_km2 if area_km2 > 0 else 0
                    except (IndexError, ValueError):
                        return 0
        return 0
        
    except Exception as e:
        print(f"  Error querying {feature_type}: {e}")
        return 0

# Load LSOA centroids
print("Loading LSOA centroids...")
centroids = []
with open('LSOA_centroids.csv', 'r') as f:
    reader = csv.reader(f)
    next(reader)  #skips header
    for row in reader:
        code = row[1]
        easting = float(row[4])
        northing = float(row[5])
        lat, lon = en_to_latlon(easting, northing)
        centroids.append((code, lat, lon))

print(f"Loaded {len(centroids)} centroids")

#select 100 random locations
random.seed(42)
sample_lsoas = random.sample(centroids, min(100, len(centroids)))
print(f"\nExtracting features for {len(sample_lsoas)} random locations...")

#extract features
features_data = []
radius = 1500

for i, (code, lat, lon) in enumerate(sample_lsoas):
    if i % 10 == 0:
        print(f"  Progress: {i}/{len(sample_lsoas)}")
    
    residential = query_overpass(lat, lon, radius, 'residential')
    roads = query_overpass(lat, lon, radius, 'roads')
    amenities = query_overpass(lat, lon, radius, 'amenities')
    transport = query_overpass(lat, lon, radius, 'transport')
    healthcare = query_overpass(lat, lon, radius, 'healthcare')
    education = query_overpass(lat, lon, radius, 'education')
    commercial = query_overpass(lat, lon, radius, 'commercial')
    
    features_data.append([
        code, residential, roads, amenities, transport, healthcare, education, commercial
    ])
    
    time.sleep(2)  #rate limiting

#write to CSV
print("\nWriting features to osm_features_sample.csv...")
with open('osm_features_sample.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['LSOA_Code', 'Residential_Building_Density', 'Road_Density', 'Amenity_Density', 
                     'Public_Transport_Density', 'Healthcare_Density', 'Educational_Facility_Density', 'Commercial_Building_Density'])
    writer.writerows(features_data)

print(f"Extracted features for {len(features_data)} locations")
print("Features saved to osm_features_sample.csv")
