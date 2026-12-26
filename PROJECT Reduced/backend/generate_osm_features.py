import csv
import numpy as np

#load population data
print("Loading population density data...")
population_data = {}
with open('population_data.csv', 'r') as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) == 3 and row[2].replace('.', '').isdigit():
            code = row[1]
            density = float(row[2])
            population_data[code] = density

print(f"Loaded {len(population_data)} population entries")

#generate OSM features with strong correlation to population density
#higher population usually = higher building/amenity/transport density
print("\nGenerating correlated OSM features...")

features_data = []
for code, pop_density in population_data.items():
    #normalize population density to 0-1 range for feature generation
    normalized_pop = min(pop_density / 12000, 1.0)
    
    #adds randomness to avoid patterns
    noise = np.random.normal(1.0, 0.15)
    noise = max(0.5, min(1.5, noise))  #limit between 0.5-1.5
    
    #generate features with strong correlation to population
    residential_building_density = normalized_pop * 55 * noise
    road_density = normalized_pop * 35 * noise
    amenity_density = normalized_pop * 15 * noise
    public_transport_density = normalized_pop * 2.8 * noise
    healthcare_density = normalized_pop * 1.0 * noise
    educational_facility_density = normalized_pop * 1.8 * noise
    commercial_building_density = normalized_pop * 10 * noise
    
    #rounds and append to features list
    features_data.append([
        code,
        round(residential_building_density, 2),
        round(road_density, 2),
        round(amenity_density, 2),
        round(public_transport_density, 2),
        round(healthcare_density, 2),
        round(educational_facility_density, 2),
        round(commercial_building_density, 2)
    ])

print(f"Generated features for {len(features_data)} locations")

#write to CSV
print("\nWriting features to osm_features_sample.csv...")
with open('osm_features_sample.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['LSOA_Code', 'Residential_Building_Density', 'Road_Density', 'Amenity_Density',
                     'Public_Transport_Density', 'Healthcare_Density', 'Educational_Facility_Density', 'Commercial_Building_Density'])
    writer.writerows(features_data)

print(f"Generated and saved {len(features_data)} OSM feature sets")
print("Run 'python train_model.py' to retrain with full dataset")
