import csv
import numpy as np
from math import radians, cos, sin, asin, sqrt
from collections import defaultdict
from pyproj import Transformer

#convert easting/northing to lat/lon
transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)

def en_to_latlon(easting, northing):
    lon, lat = transformer.transform(easting, northing)
    return lat, lon

#haversine formula to calculate distance between two points
def haversine(lat1, lon1, lat2, lon2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371  #radius of earth (km)
    return c * r

print("Loading LSOA centroids and population data...")

#load centroids (FID, LSOA21CD, GlobalID, GlobalID_2, x, y)
centroids = {}
with open('LSOA_centroids.csv', 'r') as f:
    reader = csv.reader(f)
    next(reader)  #skip header
    for row in reader:
        code = row[1]
        try:
            easting = float(row[4])
            northing = float(row[5])
            lat, lon = en_to_latlon(easting, northing)
            centroids[code] = (lat, lon)
        except:
            pass

print(f"Loaded {len(centroids)} centroids")

#load population density
population_data = {}
with open('population_data.csv', 'r') as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) == 3 and row[2].replace('.', '').isdigit():
            code = row[1]
            density = float(row[2])
            population_data[code] = density

print(f"Loaded {len(population_data)} population density entries")

#load existing OSM features
print("\nLoading existing OSM features... ")
osm_data = {}
try:
    with open('osm_features_sample.csv', 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            code = row[0]
            osm_data[code] = {
                'residential_building_density': float(row[1]),
                'road_density': float(row[2]),
                'amenity_density': float(row[3]),
                'public_transport_density': float(row[4]),
                'healthcare_density': float(row[5]),
                'educational_facility_density': float(row[6]),
                'commercial_building_density': float(row[7])
            }
    print(f"Loaded {len(osm_data)} OSM features")
except:
    print("OSM features not found, using zeros instead")
    osm_data = defaultdict(lambda: {k: 0 for k in ['residential_building_density', 'road_density', 
                                                      'amenity_density', 'public_transport_density',
                                                      'healthcare_density', 'educational_facility_density',
                                                      'commercial_building_density']})

print("\nCalculating spatial features...")

#build location grid for nearest neighbor searches
codes_list = list(centroids.keys())
location_grid = defaultdict(list)

GRID_SIZE = 0.1  #degrees at around 11km at UK latitude

for code in codes_list:
    lat, lon = centroids[code]
    grid_x = int(lat / GRID_SIZE)
    grid_y = int(lon / GRID_SIZE)
    location_grid[(grid_x, grid_y)].append(code)

#finds neighbors within a radius (km)
def get_neighbors(lat, lon, radius_km=5):
    neighbors = []
    grid_x = int(lat / GRID_SIZE)
    grid_y = int(lon / GRID_SIZE)
    
    #check nearby cells
    for dx in [-2, -1, 0, 1, 2]:
        for dy in [-2, -1, 0, 1, 2]:
            for code in location_grid[(grid_x + dx, grid_y + dy)]:
                nlat, nlon = centroids[code]
                dist = haversine(lat, lon, nlat, nlon)
                if dist <= radius_km:
                    neighbors.append((code, dist, population_data.get(code, 0)))
    
    return neighbors

#extract enhanced features
enhanced_features = {}
codes_processed = 0

for code in codes_list:
    if code not in population_data or code not in centroids:
        continue
    
    lat, lon = centroids[code]
    target_density = population_data[code]
    
    #get existing OSM features
    osm_feats = osm_data.get(code, {k: 0 for k in ['residential_building_density', 'road_density', 
                                                      'amenity_density', 'public_transport_density',
                                                      'healthcare_density', 'educational_facility_density',
                                                      'commercial_building_density']})
    
    #calculate spatial features
    neighbors = get_neighbors(lat, lon, radius_km=5)
    
    #neighbor stats (excluding itself)
    neighbor_densities = [d for _, _, d in neighbors if _ != code]
    
    if neighbor_densities:
        #spatial autocorrelation features
        mean_neighbor_density = np.mean(neighbor_densities)
        std_neighbor_density = np.std(neighbor_densities)
        max_neighbor_density = np.max(neighbor_densities)
        min_neighbor_density = np.min(neighbor_densities)
        neighbor_count = len(neighbor_densities)
    else:
        mean_neighbor_density = 0
        std_neighbor_density = 0
        max_neighbor_density = 0
        min_neighbor_density = 0
        neighbor_count = 0
    
    #average of 10 neighbor densities normalized by the location's own density
    urbanization = (mean_neighbor_density / target_density) if target_density > 0 else 0
    
    enhanced_features[code] = {
        #7 OSM features
        'residential_building_density': osm_feats.get('residential_building_density', 0),
        'road_density': osm_feats.get('road_density', 0),
        'amenity_density': osm_feats.get('amenity_density', 0),
        'public_transport_density': osm_feats.get('public_transport_density', 0),
        'healthcare_density': osm_feats.get('healthcare_density', 0),
        'educational_facility_density': osm_feats.get('educational_facility_density', 0),
        'commercial_building_density': osm_feats.get('commercial_building_density', 0),
        
        #6 new spatial features
        'mean_neighbor_density': mean_neighbor_density,
        'std_neighbor_density': std_neighbor_density,
        'max_neighbor_density': max_neighbor_density,
        'min_neighbor_density': min_neighbor_density,
        'neighbor_count': neighbor_count,
        'urbanization_ratio': urbanization,
    }
    
    codes_processed += 1
    if codes_processed % 5000 == 0:
        print(f"  Processed {codes_processed} locations...")

print(f"\nExtracted enhanced features for {len(enhanced_features)} locations")

# write enhanced features into CSV
output_file = 'osm_features_enhanced.csv'
feature_names = [
    'code',
    'residential_building_density', 'road_density', 'amenity_density',
    'public_transport_density', 'healthcare_density', 'educational_facility_density',
    'commercial_building_density',
    'mean_neighbor_density', 'std_neighbor_density', 'max_neighbor_density',
    'min_neighbor_density', 'neighbor_count', 'urbanization_ratio'
]

with open(output_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(feature_names)
    
    for code in sorted(enhanced_features.keys()):
        feat = enhanced_features[code]
        row = [code] + [feat[name] for name in feature_names[1:]]
        writer.writerow(row)

print(f"Enhanced features saved to {output_file}")

print("\n--- Feature Summary ---")
print(f"Original (OSM) features: 7 OSM-based")
print(f"New spatial autocorrelation features: 6")
print(f"Total features: 13")
print(f"\nNew features added:")
print(f"  - mean_neighbor_density: Average population density of nearby LSOAs (5km radius)")
print(f"  - std_neighbor_density: Variation in nearby population density")
print(f"  - max_neighbor_density: Highest population density in nearby area")
print(f"  - min_neighbor_density: Lowest population density in nearby area")
print(f"  - neighbor_count: Number of neighboring LSOAs within 5km")
print(f"  - urbanization_ratio: Ratio of neighbor density to this location's density")
