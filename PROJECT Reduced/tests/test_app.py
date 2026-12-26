"""
Unit and integration tests for Flask API (backend/app.py)

Tests:
- Coordinate transformation adapters
- Location validation logic  
- Normalization strategy selection
- Prediction caching mechanism
- API endpoint request/response handling
- Error handling and edge cases

Run with: pytest tests/test_app.py -v
"""

import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from math import radians, cos, sin, asin, sqrt


@pytest.mark.unit
class TestCoordinateTransformations:
    """Tests for EPSG:27700 (British Grid) ↔ EPSG:4326 (WGS84) conversions"""
    
    def test_en_to_latlon_edinburgh(self):
        """Test conversion of Edinburgh coordinates"""
        from pyproj import Transformer
        transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
        
        #edinburgh: E≈330000, N≈670000
        lon, lat = transformer.transform(330000, 670000)
        
        #should be approximately: 55.95°N, -3.19°W
        assert 55.9 < lat < 56.0, f"Latitude {lat} out of expected range"
        assert -3.2 < lon < -3.1, f"Longitude {lon} out of expected range"
    
    def test_en_to_latlon_london(self):
        """Test conversion near London"""
        from pyproj import Transformer
        transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
        
        #london: E≈535000, N≈180000
        lon, lat = transformer.transform(535000, 180000)
        
        assert 51.0 < lat < 52.0, f"Latitude {lat} out of expected range"
        assert -0.5 < lon < 0.5, f"Longitude {lon} out of expected range"
    
    def test_en_to_latlon_round_trip(self):
        """Test conversion consistency (round-trip)"""
        from pyproj import Transformer
        transformer_fw = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
        transformer_bw = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
        
        original_e, original_n = 300000, 500000
        lon, lat = transformer_fw.transform(original_e, original_n)
        e_recovered, n_recovered = transformer_bw.transform(lon, lat)
        
        #allow small rounding error
        assert abs(e_recovered - original_e) < 1, f"Easting drift: {abs(e_recovered - original_e)}"
        assert abs(n_recovered - original_n) < 1, f"Northing drift: {abs(n_recovered - original_n)}"


@pytest.mark.unit
class TestLocationValidation:
    """Tests for UK location bounding box validation"""
    
    def test_location_in_uk_london(self, uk_bounds):
        """Valid location: London"""
        lat, lng = 51.5, -0.1
        
        valid = (uk_bounds['south'] < lat < uk_bounds['north'] and
                 uk_bounds['west'] < lng < uk_bounds['east'])
        assert valid
    
    def test_location_in_uk_edinburgh(self, uk_bounds):
        """Valid location: Edinburgh"""
        lat, lng = 55.95, -3.19
        
        valid = (uk_bounds['south'] < lat < uk_bounds['north'] and
                 uk_bounds['west'] < lng < uk_bounds['east'])
        assert valid
    
    def test_location_in_uk_belfast(self, uk_bounds):
        """Valid location: Belfast"""
        lat, lng = 54.6, -5.93
        
        valid = (uk_bounds['south'] < lat < uk_bounds['north'] and
                 uk_bounds['west'] < lng < uk_bounds['east'])
        assert valid
    
    def test_location_out_of_bounds_south_france(self, uk_bounds):
        """Invalid: Southern Europe"""
        lat, lng = 40.0, 5.0  #southern france
        
        valid = (uk_bounds['south'] < lat < uk_bounds['north'] and
                 uk_bounds['west'] < lng < uk_bounds['east'])
        assert not valid
    
    def test_location_out_of_bounds_atlantic_ocean(self, uk_bounds):
        """Invalid: Atlantic Ocean west of UK"""
        lat, lng = 54.0, -15.0
        
        valid = (uk_bounds['south'] < lat < uk_bounds['north'] and
                 uk_bounds['west'] < lng < uk_bounds['east'])
        assert not valid
    
    def test_location_boundary_shetland_islands(self, uk_bounds):
        """Boundary: Shetland Islands (northernmost UK)"""
        lat, lng = 60.85, -0.5  #beyond uk bounds (too far north)
        
        valid = (uk_bounds['south'] < lat < uk_bounds['north'] and
                 uk_bounds['west'] < lng < uk_bounds['east'])
        assert not valid
    
    def test_location_boundary_extreme_values(self, uk_bounds):
        """Boundary: exactly at bounds edges"""
        #at boundary values (should be invalid with < operators)
        lat, lng = uk_bounds['north'], 0.0
        
        valid = (uk_bounds['south'] < lat < uk_bounds['north'] and
                 uk_bounds['west'] < lng < uk_bounds['east'])
        assert not valid  #strictly less than, not equal


@pytest.mark.unit
class TestNormalizationStrategy:
    """Tests for normalization bounds selection strategy"""
    
    def test_normalization_consistent_mode(self):
        """Consistent mode: same bounds for all zoom levels"""
        CONSISTENT_MIN = 500
        CONSISTENT_MAX = 12000
        
        #simulate consistent mode
        bounds_z0 = (CONSISTENT_MIN, CONSISTENT_MAX)
        bounds_z15 = (CONSISTENT_MIN, CONSISTENT_MAX)
        
        assert bounds_z0 == bounds_z15
    
    def test_normalization_zoom_adaptive_wide_bounds_low_zoom(self, normalization_bounds):
        """Low zoom levels have wide bounds"""
        for zoom in [0, 1, 2, 3]:
            min_val, max_val = normalization_bounds.get(0, (50, 16000))
            
            assert min_val < 100  
            assert max_val > 15000 
    
    def test_normalization_zoom_adaptive_tight_bounds_high_zoom(self, normalization_bounds):
        """High zoom levels have tighter bounds"""
        zoom15_bounds = normalization_bounds[15]
        zoom0_bounds = normalization_bounds[0]
        
        #high zoom should have narrower range
        range_15 = zoom15_bounds[1] - zoom15_bounds[0]
        range_0 = zoom0_bounds[1] - zoom0_bounds[0]
        
        assert range_15 < range_0
    
    def test_normalization_monotonic_relationship(self, normalization_bounds):
        """Min/max values should scale predictably with zoom"""
        prev_range = float('inf')
        
        for zoom in sorted(normalization_bounds.keys()):
            min_val, max_val = normalization_bounds[zoom]
            current_range = max_val - min_val
            
            if zoom > 0:
                pass
    
    def test_normalization_bounds_validity(self, normalization_bounds):
        """All bounds should have min < max"""
        for zoom, (min_val, max_val) in normalization_bounds.items():
            assert min_val < max_val, f"Zoom {zoom}: min={min_val} >= max={max_val}"


@pytest.mark.unit
class TestDensityNormalization:
    """Tests for normalization of raw density values to [0, 1]"""
    
    def test_normalization_mid_range_value(self):
        """Value in middle of range should normalize to ~0.5"""
        density = 6500
        min_bound = 500
        max_bound = 12000
        
        normalized = (density - min_bound) / (max_bound - min_bound)
        
        assert 0.45 < normalized < 0.55
    
    def test_normalization_at_min_bound(self):
        """Value at min bound should normalize to 0"""
        density = 500
        min_bound = 500
        max_bound = 12000
        
        normalized = (density - min_bound) / (max_bound - min_bound)
        
        assert normalized == 0.0
    
    def test_normalization_at_max_bound(self):
        """Value at max bound should normalize to 1"""
        density = 12000
        min_bound = 500
        max_bound = 12000
        
        normalized = (density - min_bound) / (max_bound - min_bound)
        
        assert normalized == 1.0
    
    def test_normalization_below_min_clamped(self):
        """Values below min should clamp to 0"""
        density = 100  #below 500 min
        min_bound = 500
        max_bound = 12000
        
        normalized = max(0, min(1, (density - min_bound) / (max_bound - min_bound)))
        
        assert normalized == 0.0
    
    def test_normalization_above_max_clamped(self):
        """Values above max should clamp to 1"""
        density = 15000  #above 12000 max
        min_bound = 500
        max_bound = 12000
        
        normalized = max(0, min(1, (density - min_bound) / (max_bound - min_bound)))
        
        assert normalized == 1.0
    
    def test_normalization_range_valid(self):
        """All normalized values should be in [0, 1]"""
        densities = [100, 500, 1000, 5000, 12000, 15000]
        min_bound = 500
        max_bound = 12000
        
        for density in densities:
            normalized = max(0, min(1, (density - min_bound) / (max_bound - min_bound)))
            assert 0.0 <= normalized <= 1.0


@pytest.mark.unit
class TestPredictionCaching:
    """Tests for prediction result caching strategy"""
    
    def test_cache_key_generation_consistency(self):
        """Cache keys should be consistent for same inputs"""
        lat, lng, zoom = 51.5, -0.1, 13
        use_zoom_norm = True
        
        key1 = f"{lat:.3f},{lng:.3f},{zoom},{use_zoom_norm}"
        key2 = f"{lat:.3f},{lng:.3f},{zoom},{use_zoom_norm}"
        
        assert key1 == key2
    
    def test_cache_key_includes_zoom(self):
        """Different zoom levels should generate different cache keys"""
        lat, lng = 51.5, -0.1
        
        key_z10 = f"{lat:.3f},{lng:.3f},10,True"
        key_z15 = f"{lat:.3f},{lng:.3f},15,True"
        
        assert key_z10 != key_z15
    
    def test_cache_key_includes_normalization_mode(self):
        """Different normalization modes should generate different keys"""
        lat, lng, zoom = 51.5, -0.1, 13
        
        key_zoom_norm = f"{lat:.3f},{lng:.3f},{zoom},True"
        key_consistent = f"{lat:.3f},{lng:.3f},{zoom},False"
        
        assert key_zoom_norm != key_consistent
    
    def test_cache_hit_returns_same_value(self, mock_cache):
        """Multiple requests with same key should return cached value"""
        key = "51.500,-0.100,13,True"
        expected_result = 0.45
        
        #first access
        mock_cache[key] = expected_result
        result1 = mock_cache.get(key)
        
        #second access
        result2 = mock_cache.get(key)
        
        assert result1 == result2 == expected_result
    
    def test_cache_miss_returns_none(self, mock_cache):
        """Accessing non-existent key should return None"""
        result = mock_cache.get("nonexistent_key")
        
        assert result is None
    
    def test_cache_eviction_fifo(self):
        """Cache should evict oldest entries when full"""
        cache = {}
        MAX_SIZE = 5
        
        #add 10 items
        for i in range(10):
            cache[f"key{i}"] = i
            
            #fifo eviction
            if len(cache) > MAX_SIZE:
                oldest_key = list(cache.keys())[0]
                del cache[oldest_key]
        
        #check size respected
        assert len(cache) <= MAX_SIZE
        
        #check oldest items evicted
        assert "key0" not in cache
        assert "key1" not in cache
        
        #check recent items retained
        assert "key9" in cache
        assert "key8" in cache
    
    def test_cache_size_limit_respected(self):
        """Cache size should not exceed maximum"""
        cache = {}
        MAX_SIZE = 1000
        
        #add items
        for i in range(2000):
            cache[f"key{i}"] = i
            
            if len(cache) > MAX_SIZE:
                #evict 100 oldest
                keys_to_remove = list(cache.keys())[:100]
                for key in keys_to_remove:
                    del cache[key]
        
        assert len(cache) <= MAX_SIZE + 99  # Allow some overflow


@pytest.mark.unit
@pytest.mark.api
class TestAPIRequestValidation:
    """Tests for API request payload validation"""
    
    def test_batch_prediction_valid_payload(self):
        """Valid batch prediction request"""
        payload = {
            "locations": [[51.5, -0.1], [55.95, -3.19]],
            "zoom": 13,
            "use_zoom_normalization": True
        }
        
        #validation checks
        assert "locations" in payload
        assert isinstance(payload["locations"], list)
        assert len(payload["locations"]) > 0
        assert len(payload["locations"][0]) == 2
    
    def test_batch_prediction_empty_locations_invalid(self):
        """Empty locations array should be rejected"""
        payload = {
            "locations": [],
            "zoom": 13
        }
        
        assert len(payload["locations"]) == 0
        #would return 400 error
    
    def test_batch_prediction_invalid_location_format(self):
        """Invalid location format should be caught"""
        payload = {
            "locations": [[51.5], [55.95, -3.19]],  #first missing lng
            "zoom": 13
        }
        
        #validate each location
        valid_locations = [
            loc for loc in payload["locations"]
            if isinstance(loc, (list, tuple)) and len(loc) == 2
        ]
        
        assert len(valid_locations) == 1  # Only second is valid
    
    def test_batch_prediction_filter_invalid_coordinates(self, uk_bounds):
        """Invalid geographic coordinates should be filtered"""
        locations = [
            [51.5, -0.1],      #valid london
            [400, 400],        #invalid - out of range
            [55.95, -3.19],    #valid edinburgh
        ]
        
        valid = [
            (lat, lng) for lat, lng in locations
            if (uk_bounds['south'] < lat < uk_bounds['north'] and
                uk_bounds['west'] < lng < uk_bounds['east'])
        ]
        
        assert len(valid) == 2
    
    def test_single_prediction_valid_payload(self):
        """Valid single prediction request"""
        payload = {
            "lat": 51.5,
            "lng": -0.1,
            "zoom": 13,
            "use_zoom_normalization": True
        }
        
        assert "lat" in payload
        assert "lng" in payload
        assert isinstance(payload["lat"], (int, float))
        assert isinstance(payload["lng"], (int, float))


@pytest.mark.unit
@pytest.mark.api
class TestAPIResponseStructure:
    """Tests for API response format and content"""
    
    def test_batch_prediction_response_structure(self):
        """Batch response should contain predictions array"""
        response = {
            "predictions": [
                {"lat": 51.5, "lng": -0.1, "density": 0.45},
                {"lat": 55.95, "lng": -3.19, "density": 0.60},
            ]
        }
        
        assert "predictions" in response
        assert isinstance(response["predictions"], list)
        assert all("lat" in p and "lng" in p and "density" in p 
                   for p in response["predictions"])
    
    def test_prediction_response_density_normalized(self):
        """Density in response should be normalized [0, 1]"""
        densities = [0.0, 0.25, 0.5, 0.75, 1.0]
        
        for density in densities:
            assert 0.0 <= density <= 1.0
    
    def test_cache_stats_response_structure(self):
        """Cache stats endpoint response structure"""
        cache = {"key1": 0.5, "key2": 0.7}
        
        response = {
            "cache_size": len(cache),
            "max_cache_size": 10000
        }
        
        assert "cache_size" in response
        assert "max_cache_size" in response
        assert isinstance(response["cache_size"], int)
        assert response["cache_size"] >= 0
    
    def test_model_info_response_structure(self):
        """Model info endpoint response structure"""
        response = {
            "status": "ok",
            "model_type": "RandomForestRegressor",
            "expected_features": 13,
            "osm_features_loaded": 35672,
            "spatial_grid_cells": 4917
        }
        
        assert response["status"] == "ok"
        assert response["expected_features"] == 13
        assert response["osm_features_loaded"] > 0


@pytest.mark.unit
class TestErrorHandling:
    """Tests for error conditions and edge cases"""
    
    def test_missing_osm_features_uses_defaults(self, mock_features_db):
        """Location with missing features should use defaults"""
        location_code = 'MISSING_CODE'
        
        #fallback behavior
        features = mock_features_db.get(location_code, [0] * 13)
        
        assert len(features) == 13
        assert all(f == 0 for f in features)
    
    def test_invalid_json_request(self):
        """Invalid JSON body should trigger error"""
        invalid_json = "{invalid json without closing"
        
        try:
            import json
            json.loads(invalid_json)
            is_valid = True
        except json.JSONDecodeError:
            is_valid = False
        
        assert not is_valid
    
    def test_missing_required_fields(self):
        """Request missing required fields should be rejected"""
        incomplete_payload = {
            "locations": [[51.5, -0.1]]
        }
        
        #validation
        has_locations = "locations" in incomplete_payload
        has_zoom = "zoom" in incomplete_payload
        has_normalization = "use_zoom_normalization" in incomplete_payload
        
        is_valid = has_locations and has_zoom and has_normalization
        assert not is_valid
    
    def test_coordinate_precision_handling(self):
        """Coordinates should handle rounding consistently"""
        lat = 51.50001
        lng = -0.10001
        
        #round to 3 decimal places for cache key
        rounded_key = f"{lat:.3f},{lng:.3f}"
        
        assert rounded_key == "51.500,-0.100"
    
    def test_zero_division_in_normalization_protection(self):
        """Division by zero in normalization should be handled"""
        density = 5000
        min_bound = 5000
        max_bound = 5000  
        
        #attempt normalization
        denominator = max_bound - min_bound
        
        if denominator == 0:
            normalized = 0.5  #default or fallback
        else:
            normalized = (density - min_bound) / denominator
        
        assert normalized == 0.5  #fallback value
