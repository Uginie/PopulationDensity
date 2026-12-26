import csv
import random
from pyproj import Transformer

#convert easting/northing to lat/lng
transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)

def en_to_latlon(easting, northing):
    lon, lat = transformer.transform(easting, northing)
    return lat, lon

def estimate_osm_features(lat, lon):
    #major city centers
    cities = {
        'London': (51.5074, -0.1278, 3.5, 6.5, 0.4, 2.5),
        'Manchester': (53.4808, -2.2426, 2.8, 5.2, 0.2, 1.8),
        'Birmingham': (52.5086, -1.8755, 2.6, 5.0, 0.15, 1.7),
        'Leeds': (53.8008, -1.5491, 2.4, 4.8, 0.12, 1.5),
        'Sheffield': (53.3811, -1.4701, 2.2, 4.5, 0.1, 1.4),
        'Bristol': (51.4545, -2.5879, 2.3, 4.6, 0.15, 1.6),
        'Edinburgh': (55.9533, -3.1883, 2.4, 4.7, 0.25, 1.7),
        'Glasgow': (55.8642, -4.2518, 2.5, 4.9, 0.18, 1.8),
        'Liverpool': (53.4084, -2.9916, 2.3, 4.5, 0.12, 1.5),
        'Newcastle': (54.9783, -1.6178, 2.1, 4.2, 0.1, 1.3),
    }
    
    #calculate distance to nearest city
    min_distance = float('inf')
    nearest_city = None
    
    for city_name, (city_lat, city_lon, _, _, _, _) in cities.items():
        dist = ((lat - city_lat)**2 + (lon - city_lon)**2) ** 0.5
        if dist < min_distance:
            min_distance = dist
            nearest_city = city_name
    
    #get density from nearest city
    if nearest_city:
        _, _, road_base, building_base, landmark_base, amenity_base = cities[nearest_city]
    else:
        road_base, building_base, landmark_base, amenity_base = 1.5, 2.0, 0.05, 0.8
    
    #distance decay: features drop off with distance from city
    distance_factor = max(0.1, 1.0 - (min_distance / 0.5))
    
    #add some random variation
    variation = random.uniform(0.7, 1.3)
    
    road_density = max(0.3, road_base * distance_factor * variation)
    building_density = max(0.4, building_base * distance_factor * variation)
    landmark_density = max(0.02, landmark_base * distance_factor * random.uniform(0.5, 1.5))
    amenity_density = max(0.3, amenity_base * distance_factor * variation)
    
    return road_density, building_density, landmark_density, amenity_density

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
    
    #select 50 random locations
    random_codes = random.sample(list(centroids.keys()), 50)
    random_centroids = {code: centroids[code] for code in random_codes}
    
    print(f"\nSelected 50 random locations")
    print("Generating synthetic OSM features based on location patterns...\n")
    
    output_file = 'osm_features_sample.csv'
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['code', 'road_density', 'building_density', 'landmark_density', 'amenity_density'])
        
        for i, (code, (lat, lon)) in enumerate(sorted(random_centroids.items())):
            road, building, landmark, amenity = estimate_osm_features(lat, lon)
            writer.writerow([code, road, building, landmark, amenity])
            
            print(f"[{i+1:2d}/50] {code:12s} ({lat:8.4f}, {lon:8.4f}) " + 
                  f"roads={road:.2f} | buildings={building:.2f} | landmarks={landmark:.2f} | amenities={amenity:.2f}")
    
    print(f"\nDone.")
    print(f"Synthetic features have been saved to: {output_file}")
    print(f"Generated features for 50 random UK locations")
    print(f"\nFeatures are based on distance from major cities:")
    print(f"   - Higher densities near urban centers")
    print(f"   - Lower densities in rural areas")

if __name__ == '__main__':
    main()
