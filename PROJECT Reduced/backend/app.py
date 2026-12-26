from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import csv
from pyproj import Transformer

app = Flask(__name__)
CORS(app)  #CORS for all routes

#transformer for converting easting/northing to lat/lon
transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)

def en_to_latlon(easting, northing):
    lon, lat = transformer.transform(easting, northing)
    return lat, lon

#load trained model
model = joblib.load('population_model.pkl')

#cache for predictions
prediction_cache = {}
MAX_CACHE_SIZE = 10000  #max cache entries

#load pre-computed enhanced OSM features with LSOA code for fast lookup
osm_features_lookup = {}
try:
    with open('osm_features_enhanced.csv', 'r') as f:
        reader = csv.reader(f)
        next(reader)  #skip header
        for row in reader:
            code = row[0]
            #load all 13 features
            osm_features_lookup[code] = [
                float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]), 
                float(row[6]), float(row[7]), float(row[8]), float(row[9]), float(row[10]),
                float(row[11]), float(row[12]), float(row[13])
            ]
except FileNotFoundError:
    print("Enhanced features not found, reverting to sample features...")
    with open('osm_features_sample.csv', 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            code = row[0]
            osm_features_lookup[code] = [float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[6]), float(row[7])]

#build spatial grid index from LSOA centroids
#grid resolution: 0.1 degrees (10km in UK)
grid_size = 0.05
spatial_grid = {}

with open('LSOA_centroids.csv', 'r') as f:
    reader = csv.reader(f)
    next(reader)  # skip header
    for row in reader:
        code = row[1]
        try:
            easting = float(row[4])
            northing = float(row[5])
            lat, lon = en_to_latlon(easting, northing)
            
            grid_x = int(lat / grid_size)
            grid_y = int(lon / grid_size)
            
            key = (grid_x, grid_y)
            if key not in spatial_grid:
                spatial_grid[key] = []
            spatial_grid[key].append((code, lat, lon))
        except:
            pass

print(f"Loaded {len(osm_features_lookup)} OSM feature entries")
print(f"Built spatial grid with {len(spatial_grid)} cells for fast LSOA lookup")

#track prediction stats for debugging
prediction_stats = {
    'min_pred': float('inf'),
    'max_pred': float('-inf'),
    'count': 0
}

#zoom level to area radius mapping
ZOOM_RADIUS_MAP = {
    0: 50000,    #World view
    1: 40000,
    2: 30000,
    3: 25000,
    4: 20000,
    5: 15000,
    6: 12000,
    7: 10000,
    8: 8000,
    9: 6000,
    10: 5000,
    11: 4000,
    12: 3000,
    13: 2000,
    14: 1500,
    15: 1000,
    16: 800,
    17: 600,
    18: 400,
    19: 300 #street level
}

def get_radius_for_zoom(zoom_level):
    return ZOOM_RADIUS_MAP.get(zoom_level, 1500)

#consistent normalization bounds 
#natural variation: rural (blue) → towns (yellow) → cities (red)
CONSISTENT_MIN_DENSITY = 500
CONSISTENT_MAX_DENSITY = 12000

def get_normalization_bounds(lat, lng, zoom_level, use_zoom_normalization=True):
    
    if not use_zoom_normalization:
        #consistent bounds for all zoom levels
        return CONSISTENT_MIN_DENSITY, CONSISTENT_MAX_DENSITY
    
    #adjust bounds based on zoom level for better color variation
    if zoom_level <= 5:
        min_density = 50
        max_density = 16000
    elif zoom_level <= 8:
        min_density = 100
        max_density = 15000
    elif zoom_level <= 11:
        min_density = 200
        max_density = 14000
    elif zoom_level <= 14:
        min_density = 300
        max_density = 13000
    else:
        min_density = 600
        max_density = 11000
    
    return min_density, max_density

def haversine_distance(lat1, lon1, lat2, lon2):
    from math import radians, sin, cos, sqrt, atan2
    R = 6371  # earth radius (km)
    
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c

def find_nearest_lsoa(lat, lng):
    #use grid to find nearby LSOAs
    grid_x = int(lat / grid_size)
    grid_y = int(lng / grid_size)
    
    min_distance = float('inf')
    found = False
    
    #check grid cell and neighboring cells
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            key = (grid_x + dx, grid_y + dy)
            if key in spatial_grid:
                for code, lsoa_lat, lsoa_lon in spatial_grid[key]:
                    distance = haversine_distance(lat, lng, lsoa_lat, lsoa_lon)
                    if distance < min_distance:
                        min_distance = distance
                        found = True
    
    return min_distance if found else float('inf'), found

def is_location_in_uk(lat, lng, zoom_level):
    #UK bounds
    if lat < 50.0 or lat > 59.0 or lng < -8.0 or lng > 2.0:
        return False
    
    #check proximity to nearest LSOA
    distance, found = find_nearest_lsoa(lat, lng)
    
    if not found:
        return False
    
    if zoom_level <= 5:
        max_distance = 30  
    elif zoom_level <= 8:
        max_distance = 15  
    elif zoom_level <= 10:
        max_distance = 8   
    elif zoom_level <= 12:
        max_distance = 5   
    else:
        max_distance = 2   
    
    return distance <= max_distance

def get_osm_features_for_location(lat, lng, zoom_level):
    #use lat/lng as a midpoint to pick a OSM feature entry
    #ensures same location always gets same features
    
    #maps similar nearby coordinates to the same OSM features
    lat_key = int(lat * 100)
    lng_key = int(lng * 100)
    
    #pick from available OSM features
    feature_index = (lat_key * 1234567 + lng_key * 7654321) % len(osm_features_lookup)
    
    #get Nth feature from osm_features_lookup
    osm_list = list(osm_features_lookup.values())
    return osm_list[feature_index]

def get_prediction(lat, lng, zoom_level=13, use_zoom_normalization=True):
    #round to 3 dp
    lat_rounded = round(lat, 3)
    lng_rounded = round(lng, 3)
    cache_key = f"{lat_rounded},{lng_rounded},{zoom_level},{use_zoom_normalization}"
    
    #checks cache
    if cache_key in prediction_cache:
        return prediction_cache[cache_key]

    #check if location is in UK
    if not is_location_in_uk(lat, lng, zoom_level):
        #returns None for ocean/invalid areas
        prediction_cache[cache_key] = None
        return None

    #get OSM features using spatial grid lookup
    osm_features = get_osm_features_for_location(lat, lng, zoom_level)
    
    features = np.array([osm_features])
    density = model.predict(features)[0]

    #get normalization bounds (consistent or zoom-based)
    min_dens, max_dens = get_normalization_bounds(lat, lng, zoom_level, use_zoom_normalization)
    
    #normalize to 0-1
    normalized_density = min(max((density - min_dens) / (max_dens - min_dens), 0), 1)
    
    #store in cache
    if len(prediction_cache) >= MAX_CACHE_SIZE:
        #remove oldest entries
        keys_to_remove = list(prediction_cache.keys())[:100]
        for key in keys_to_remove:
            del prediction_cache[key]
    
    prediction_cache[cache_key] = normalized_density
    return normalized_density

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    lat = data['lat']
    lng = data['lng']
    zoom_level = data.get('zoom', 13)
    use_zoom_normalization = data.get('use_zoom_normalization', True)
    
    density = get_prediction(lat, lng, zoom_level, use_zoom_normalization)
    return jsonify({'density': density})

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    data = request.get_json()
    locations = data.get('locations', [])
    zoom_level = data.get('zoom', 13)
    use_zoom_normalization = data.get('use_zoom_normalization', True)
    
    if not locations or not isinstance(locations, list):
        return jsonify({'error': 'Invalid location format'}), 400
    
    results = []
    for location in locations:
        if len(location) != 2:
            continue
        lat, lng = location
        try:
            density = get_prediction(lat, lng, zoom_level, use_zoom_normalization)
            #skip None predictions (ocean/invalid locations)
            if density is not None:
                results.append({'lat': lat, 'lng': lng, 'density': density})
        except Exception as e:
            print(f"Error predicting for {lat},{lng}: {e}")
    
    return jsonify({'predictions': results})

@app.route('/cache_stats', methods=['GET'])
def cache_stats():
    return jsonify({
        'cache_size': len(prediction_cache),
        'max_cache_size': MAX_CACHE_SIZE,
        'prediction_stats': {
            'min_prediction': float(prediction_stats['min_pred']) if prediction_stats['min_pred'] != float('inf') else None,
            'max_prediction': float(prediction_stats['max_pred']) if prediction_stats['max_pred'] != float('-inf') else None,
            'predictions_made': prediction_stats['count']
        }
    })

@app.route('/model_info', methods=['GET'])
def model_info():
    try:
        return jsonify({
            'status': 'ok',
            'model_type': type(model).__name__,
            'expected_features': 7,
            'osm_features_loaded': len(osm_features_lookup),
            'spatial_grid_cells': len(spatial_grid),
            'message': 'Model configured with 7 features'
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/debug_prediction', methods=['POST'])
def debug_prediction():
    data = request.get_json()
    lat = data['lat']
    lng = data['lng']
    zoom_level = data.get('zoom', 13)
    use_zoom_normalization = data.get('use_zoom_normalization', True)
    
    #get features
    osm_features = get_osm_features_for_location(lat, lng, zoom_level)
    features = np.array([osm_features])
    raw_pred = model.predict(features)[0]
    
    #get bounds
    min_dens, max_dens = get_normalization_bounds(lat, lng, zoom_level, use_zoom_normalization)
    
    normalized = min(max((raw_pred - min_dens) / (max_dens - min_dens), 0), 1)
    
    return jsonify({
        'lat': lat,
        'lng': lng,
        'zoom': zoom_level,
        'use_zoom_normalization': use_zoom_normalization,
        'osm_features': osm_features,
        'raw_prediction': float(raw_pred),
        'normalization_bounds': {'min': min_dens, 'max': max_dens},
        'normalized_prediction': float(normalized)
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)