import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
import csv
from pyproj import Transformer

#converts easting/northing to lat/lng
transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)

def en_to_latlon(easting, northing):
    lon, lat = transformer.transform(easting, northing)
    return lat, lon

#loads population density data
population_data = {}
with open('population_data.csv', 'r') as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) == 3 and row[2].replace('.', '').isdigit():
            code = row[1]
            density = float(row[2])
            population_data[code] = density

print(f"Loaded {len(population_data)} population density entries")

#loads points and converts to lat/lng
centroids = {}
with open('LSOA_centroids.csv', 'r') as f:
    reader = csv.reader(f)
    next(reader)  # Skip header
    for row in reader:
        code = row[1]
        easting = float(row[4])
        northing = float(row[5])
        lat, lon = en_to_latlon(easting, northing)
        centroids[code] = (lat, lon)

print(f"Loaded {len(centroids)} centroid entries")

#load pre-computed enhanced features
print("\nLoading enhanced features with spatial autocorrelation...")
osm_data = {}
try:
    with open('osm_features_enhanced.csv', 'r') as f:
        reader = csv.reader(f)
        next(reader)  #skips header
        for row in reader:
            code = row[0]
            osm_data[code] = {
                'residential_building_density': float(row[1]),
                'road_density': float(row[2]),
                'amenity_density': float(row[3]),
                'public_transport_density': float(row[4]),
                'healthcare_density': float(row[5]),
                'educational_facility_density': float(row[6]),
                'commercial_building_density': float(row[7]),
                'mean_neighbor_density': float(row[8]),
                'std_neighbor_density': float(row[9]),
                'max_neighbor_density': float(row[10]),
                'min_neighbor_density': float(row[11]),
                'neighbor_count': float(row[12]),
                'urbanization_ratio': float(row[13])
            }
    print(f"Loaded {len(osm_data)} enhanced OSM feature entries (13 features)")
except FileNotFoundError:
    print("osm_features_enhanced.csv not found.")
    print("Run 'python extract_enhanced_features.py' first to extract features")
    exit(1)

#merges data 
X = []
y = []
for code, density in population_data.items():
    if code in centroids and code in osm_data:
        lat, lon = centroids[code]
        
        #get the 13 enhanced features from CSV
        osm_features = osm_data[code]
        residential_building_density = osm_features.get('residential_building_density', 0)
        road_density = osm_features.get('road_density', 0)
        amenity_density = osm_features.get('amenity_density', 0)
        public_transport_density = osm_features.get('public_transport_density', 0)
        healthcare_density = osm_features.get('healthcare_density', 0)
        educational_facility_density = osm_features.get('educational_facility_density', 0)
        commercial_building_density = osm_features.get('commercial_building_density', 0)
        mean_neighbor_density = osm_features.get('mean_neighbor_density', 0)
        std_neighbor_density = osm_features.get('std_neighbor_density', 0)
        max_neighbor_density = osm_features.get('max_neighbor_density', 0)
        min_neighbor_density = osm_features.get('min_neighbor_density', 0)
        neighbor_count = osm_features.get('neighbor_count', 0)
        urbanization_ratio = osm_features.get('urbanization_ratio', 0)
        
        X.append([residential_building_density, road_density, amenity_density, public_transport_density, 
                  healthcare_density, educational_facility_density, commercial_building_density,
                  mean_neighbor_density, std_neighbor_density, max_neighbor_density,
                  min_neighbor_density, neighbor_count, urbanization_ratio])
        y.append(density)

X = np.array(X)
y = np.array(y)

print(f"Merged {len(X)} data points for training")

#trains random forest model with improved hyperparameters
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#improved hyperparameters: more estimators, depth limiting,better sampling
model = RandomForestRegressor(
    n_estimators=200,           #increased from 10 to 200 
    max_depth=20,               #limit tree depth to reduce overfitting
    min_samples_split=5,        #require at least 5 samples to split
    min_samples_leaf=2,         #require at least 2 samples in leaf nodes
    random_state=42
)
model.fit(X_train, y_train)

#save model
joblib.dump(model, 'population_model.pkl')
print("Random Forest model trained and saved as population_model.pkl")
print(f"\nTraining R²: {model.score(X_train, y_train):.3f}")
print(f"Test R²: {model.score(X_test, y_test):.3f}")

#show feature importance
feature_names = [
    'Residential Building Density', 'Road Density', 'Amenity Density',
    'Public Transport Density', 'Healthcare Density', 'Educational Facility Density',
    'Commercial Building Density', 'Mean Neighbor Density', 'Std Neighbor Density',
    'Max Neighbor Density', 'Min Neighbor Density', 'Neighbor Count', 'Urbanization Ratio'
]

print("\n--- Feature Importance ---")
for name, importance in sorted(zip(feature_names, model.feature_importances_), 
                               key=lambda x: x[1], reverse=True):
    print(f"{name}: {importance:.4f}")

#feature importance
feature_names = ['Residential Building Density', 'Road Density', 'Amenity Density', 'Public Transport Density', 'Healthcare Density', 'Educational Facility Density', 'Commercial Building Density']
for name, imp in zip(feature_names, model.feature_importances_):
    print(f"{name}: {imp:.3f}")
print(f"Sample predictions: {model.predict(X_test[:5])}")
print(f"Actual values: {y_test[:5]}")