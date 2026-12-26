import requests
import time
from typing import Dict

class OSMFeatureExtractor:
    
    def __init__(self, cache_size=1000):
        self.cache = {}
        self.cache_size = cache_size
        self.overpass_url = "https://overpass-api.de/api/interpreter"
        self.rate_limit_delay = 1  #seconds between requests
        self.last_request_time = 0
    
    def _rate_limit(self):
        elapsed = time.time() - self.last_request_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self.last_request_time = time.time()
    
    def _make_cache_key(self, lat: float, lng: float, radius: float) -> str:
        return f"{lat:.4f},{lng:.4f},{radius:.0f}"
    
    #query the Overpass API and return count of features
    def _query_overpass(self, bbox: str, query: str) -> int:
        try:
            self._rate_limit()
            overpass_query = f"""
            [bbox:{bbox}];
            ({query});
            out count;
            """
            response = requests.post(
                self.overpass_url,
                data=overpass_query,
                timeout=10
            )
            response.raise_for_status()
            
            #parse response to get count
            result_text = response.text
            if "Count" in result_text:
                parts = result_text.split("\n")
                for part in parts:
                    if "Count" in part:
                        try:
                            count = int(part.split(":")[1].strip())
                            return count
                        except (IndexError, ValueError):
                            return 0
            return 0
        except Exception as e:
            print(f"Overpass API error: {e}")
            return 0
    
    def get_features(self, lat: float, lng: float, radius_m: float = 1000) -> Dict:
        cache_key = self._make_cache_key(lat, lng, radius_m)
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        #radius to degrees
        radius_deg = radius_m / 111000
        bbox = f"{lat-radius_deg},{lng-radius_deg},{lat+radius_deg},{lng+radius_deg}"
        
        #area in km²
        area_km2 = 3.14159 * (radius_m / 1000) ** 2 if radius_m > 0 else 1
        
        features = {}
        
        #Residential buildings 
        residential_query = 'way["building"~"residential|apartments|house"];node["building"~"residential|apartments|house"];'
        residential_count = self._query_overpass(bbox, residential_query)
        features['residential_building_density'] = residential_count / area_km2
        
        #Roads 
        roads_query = 'way["highway"];'
        roads_count = self._query_overpass(bbox, roads_query)
        features['road_density'] = roads_count / area_km2
        
        #Amenities (shops, restaurants, banks, etc.)
        amenities_query = 'node["amenity"];way["amenity"];'
        amenities_count = self._query_overpass(bbox, amenities_query)
        features['amenity_density'] = amenities_count / area_km2
        
        #Public transport (bus stations, train stations, metro)
        transport_query = 'node["amenity"~"bus_station|train_station|taxi"];way["railway"];node["railway"~"station|halt"];'
        transport_count = self._query_overpass(bbox, transport_query)
        features['public_transport_density'] = transport_count / area_km2
        
        #Healthcare facilities 
        healthcare_query = 'node["amenity"~"hospital|clinic|doctors|dentist|pharmacy"];way["amenity"~"hospital|clinic"];'
        healthcare_count = self._query_overpass(bbox, healthcare_query)
        features['healthcare_density'] = healthcare_count / area_km2
        
        #Educational facilities (schools, universities, colleges)
        education_query = 'node["amenity"~"school|university|college|kindergarten"];way["amenity"~"school|university"];'
        education_count = self._query_overpass(bbox, education_query)
        features['educational_facility_density'] = education_count / area_km2
        
        #Commercial buildings
        commercial_query = 'node["shop"];way["shop"];node["office"];way["office"];node["amenity"~"marketplace|supermarket"];way["amenity"~"marketplace|supermarket"];'
        commercial_count = self._query_overpass(bbox, commercial_query)
        features['commercial_building_density'] = commercial_count / area_km2
        
        #manage cache
        if len(self.cache) >= self.cache_size:
            keys_to_remove = list(self.cache.keys())[:self.cache_size // 4]
            for key in keys_to_remove:
                del self.cache[key]
        
        self.cache[cache_key] = features
        return features


#global extractor
osm_extractor = OSMFeatureExtractor()

def get_osm_features(lat: float, lng: float, radius_m: float = 1000) -> Dict:
    return osm_extractor.get_features(lat, lng, radius_m)
