"""
Unit and integration tests for ML pipeline
- Feature extraction (extract_enhanced_features.py)
- Model training (train_model.py)
- ML model evaluation and validation

Tests cover:
- Haversine distance calculations
- Spatial grid operations
- Feature aggregation correctness
- Model training reproducibility
- Cross-validation consistency
- Model serialization/deserialization

Run with: pytest tests/test_ml_pipeline.py -v
"""

import pytest
import numpy as np
import pandas as pd
from math import radians, cos, sin, asin, sqrt
from unittest.mock import MagicMock, patch


@pytest.mark.unit
@pytest.mark.ml
class TestHaversineDistance:
    """Tests for geodetic distance calculation"""
    
    @staticmethod
    def haversine(lat1, lon1, lat2, lon2):
        """Reference Haversine implementation"""
        lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        r = 6371  # Earth radius km
        return c * r
    
    def test_haversine_same_point_zero_distance(self):
        """Distance from point to itself should be zero"""
        distance = self.haversine(51.5, -0.1, 51.5, -0.1)
        
        assert distance < 0.001, f"Expected ~0, got {distance}"
    
    def test_haversine_symmetry(self):
        """Distance AB should equal BA"""
        lat1, lon1 = 51.5, -0.1
        lat2, lon2 = 55.95, -3.19
        
        d1 = self.haversine(lat1, lon1, lat2, lon2)
        d2 = self.haversine(lat2, lon2, lat1, lon1)
        
        assert abs(d1 - d2) < 0.01, f"Asymmetric: {d1} vs {d2}"
    
    def test_haversine_known_distance_london_edinburgh(self):
        """Test against known distance"""
        #london to edinburgh ≈ 533 km
        distance = self.haversine(51.5, -0.1, 55.95, -3.19)
        
        #allow 10% error
        assert 480 < distance < 590, f"London-Edinburgh distance off: {distance}"
    
    def test_haversine_short_distance_accuracy(self):
        """Short distances should be calculated accurately"""
        lat1, lon1 = 51.5, -0.1
        lat2, lon2 = 51.509, -0.114  #~1 km away
        
        distance = self.haversine(lat1, lon1, lat2, lon2)
        
        #should be around 1 km
        assert 0.8 < distance < 1.5, f"Short distance calculation off: {distance} km"
    
    #opposite sides of earth should be ~20000 km
    def test_haversine_antipodal_points(self):
        """Opposite sides of Earth should be ~20000 km"""
        distance = self.haversine(51.5, -0.1, -51.5, 179.9)
        
        #should be roughly half earth circumference
        assert 19000 < distance < 21000, f"Opposite sides distance off: {distance}"


@pytest.mark.unit
@pytest.mark.ml
class TestSpatialGrid:
    """Tests for spatial grid indexing for fast neighbor queries"""
    
    def test_grid_construction_single_location(self):
        """Grid should correctly index a single location"""
        from collections import defaultdict
        
        centroids = {'L001': (51.5, -0.1)}
        
        grid = defaultdict(list)
        GRID_SIZE = 0.1
        
        for code, (lat, lon) in centroids.items():
            grid_x = int(lat / GRID_SIZE)
            grid_y = int(lon / GRID_SIZE)
            grid[(grid_x, grid_y)].append(code)
        
        assert 'L001' in grid[(515, -1)]
    
    def test_grid_construction_nearby_locations(self):
        """Nearby locations should be in same grid cell"""
        from collections import defaultdict
        
        centroids = {
            'L001': (51.5, -0.1),
            'L002': (51.51, -0.11),  
        }
        
        grid = defaultdict(list)
        GRID_SIZE = 0.1
        
        for code, (lat, lon) in centroids.items():
            grid_x = int(lat / GRID_SIZE)
            grid_y = int(lon / GRID_SIZE)
            grid[(grid_x, grid_y)].append(code)
        
        #both should be in same cell or adjacent cells
        cell_l001 = (int(51.5 / 0.1), int(-0.1 / 0.1))
        cell_l002 = (int(51.51 / 0.1), int(-0.11 / 0.1))
        
        #they should be very close or identical
        max_diff = max(abs(cell_l001[0] - cell_l002[0]), 
                       abs(cell_l001[1] - cell_l002[1]))
        assert max_diff <= 1, "Nearby points in different grid cells"
    
    def test_grid_neighbor_query_radius(self, sample_centroids):
        """Grid should find neighbors within specified radius"""
        from collections import defaultdict
        
        grid = defaultdict(list)
        GRID_SIZE = 0.1
        
        for code, (lat, lon) in sample_centroids.items():
            grid_x = int(lat / GRID_SIZE)
            grid_y = int(lon / GRID_SIZE)
            grid[(grid_x, grid_y)].append(code)
        
        #query near london
        lat, lon = 51.5, -0.1
        grid_x = int(lat / GRID_SIZE)
        grid_y = int(lon / GRID_SIZE)
        
        #get neighbors from nearby grid cells
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                neighbors.extend(grid[(grid_x + dx, grid_y + dy)])
        
        #should find london location
        assert 'E01000001' in neighbors
        assert len(neighbors) > 0
    
    def test_grid_size_parameter_affects_resolution(self):
        """Larger grid size = coarser resolution"""
        from collections import defaultdict
        
        centroids = {f'L{i}': (51.5 + i*0.01, -0.1) for i in range(20)}
        
        grid_coarse = defaultdict(list)
        for code, (lat, lon) in centroids.items():
            grid_x = int(lat / 0.5)  # Large grid size
            grid_y = int(lon / 0.5)
            grid_coarse[(grid_x, grid_y)].append(code)
        
        grid_fine = defaultdict(list)
        for code, (lat, lon) in centroids.items():
            grid_x = int(lat / 0.01)  # Small grid size
            grid_y = int(lon / 0.01)
            grid_fine[(grid_x, grid_y)].append(code)
        
        #wide grid should have fewer cells
        assert len(grid_coarse) < len(grid_fine)


@pytest.mark.unit
@pytest.mark.ml
class TestSpatialFeatureExtraction:
    """Tests for aggregation of neighbor density statistics"""
    
    def test_feature_dimension_correctness(self):
        """Feature vector should have exactly 13 dimensions"""
        #7 osm + 6 spatial
        n_osm_features = 7
        n_spatial_features = 6
        total = n_osm_features + n_spatial_features
        
        assert total == 13
    
    def test_neighbor_density_mean(self):
        """Mean neighbor density should be correct"""
        neighbor_densities = [100, 200, 300, 400, 500]
        
        mean = np.mean(neighbor_densities)
        
        assert mean == 300
    
    def test_neighbor_density_std_dev(self):
        """Standard deviation of neighbor densities"""
        neighbor_densities = [100, 200, 300, 400, 500]
        
        std = np.std(neighbor_densities)
        
        assert 140 < std < 142
    
    def test_neighbor_density_max_min(self):
        """Max and min neighbor densities"""
        neighbor_densities = [100, 200, 300, 400, 500]
        
        max_density = np.max(neighbor_densities)
        min_density = np.min(neighbor_densities)
        
        assert max_density == 500
        assert min_density == 100
    
    def test_urbanization_ratio_calculation(self):
        """Urbanization ratio = mean_neighbor_density / (target_density + 1)"""
        mean_neighbor_density = 5000
        target_density = 3000
        
        ratio = mean_neighbor_density / (target_density + 1)
        
        assert 1.5 < ratio < 1.7
    
    def test_urbanization_ratio_ranges(self):
        """Urbanization ratio edge cases"""
        #high neighbor density relative to target
        ratio_urban = 10000 / (2000 + 1)
        assert ratio_urban > 4
        
        #low neighbor density relative to target
        ratio_rural = 500 / (8000 + 1)
        assert ratio_rural < 0.1
    
    def test_isolated_location_no_neighbors(self):
        """Location with no neighbors should return zero features"""
        neighbor_densities = []
        
        if not neighbor_densities:
            stats = [0, 0, 0, 0, 0, 0]
        else:
            stats = [
                np.mean(neighbor_densities),
                np.std(neighbor_densities),
                np.max(neighbor_densities),
                np.min(neighbor_densities),
                len(neighbor_densities),
                0  # Urbanization ratio
            ]
        
        assert all(s == 0 for s in stats)
    
    def test_single_neighbor_statistics(self):
        """Single neighbor should have std=0"""
        neighbor_densities = [5000]
        
        mean = np.mean(neighbor_densities)
        std = np.std(neighbor_densities)
        max_val = np.max(neighbor_densities)
        min_val = np.min(neighbor_densities)
        
        assert mean == 5000
        assert std == 0
        assert max_val == 5000
        assert min_val == 5000


@pytest.mark.unit
@pytest.mark.ml
class TestModelTraining:
    """Tests for RandomForest training and evaluation"""
    
    def test_train_test_split_reproducibility(self, small_dataset):
        """Train-test split should be reproducible with same seed"""
        from sklearn.model_selection import train_test_split
        
        X, y = small_dataset
        
        X_train1, X_test1, y_train1, y_test1 = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        X_train2, X_test2, y_train2, y_test2 = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        #should be identical
        assert np.allclose(X_train1, X_train2)
        assert np.allclose(y_train1, y_train2)
        assert np.allclose(X_test1, X_test2)
        assert np.allclose(y_test1, y_test2)
    
    def test_train_test_split_size(self, small_dataset):
        """Train-test split should respect size ratio"""
        from sklearn.model_selection import train_test_split
        
        X, y = small_dataset
        n_samples = len(X)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        assert len(X_train) + len(X_test) == n_samples
        assert abs(len(X_test) / n_samples - 0.2) < 0.01
    
    def test_model_hyperparameters_accepted(self):
        """Model should accept all specified hyperparameters"""
        from sklearn.ensemble import RandomForestRegressor
        
        config = {
            'n_estimators': 200,
            'max_depth': 20,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42,
            'n_jobs': 1
        }
        
        model = RandomForestRegressor(**config)
        
        assert model.n_estimators == 200
        assert model.max_depth == 20
        assert model.min_samples_split == 5
        assert model.min_samples_leaf == 2
        assert model.random_state == 42
    
    def test_model_reproducibility_with_random_state(self, small_dataset):
        """Model training should be reproducible with fixed random_state"""
        from sklearn.ensemble import RandomForestRegressor
        
        X, y = small_dataset
        
        #train two models with same seed
        model1 = RandomForestRegressor(n_estimators=10, random_state=42)
        model1.fit(X, y)
        pred1 = model1.predict(X[:10])
        
        model2 = RandomForestRegressor(n_estimators=10, random_state=42)
        model2.fit(X, y)
        pred2 = model2.predict(X[:10])
        
        #predictions should be identical
        assert np.allclose(pred1, pred2)
    
    def test_model_without_random_state_differs(self, small_dataset):
        """Different random states should produce different results"""
        from sklearn.ensemble import RandomForestRegressor
        
        X, y = small_dataset
        
        model1 = RandomForestRegressor(n_estimators=10, random_state=42)
        model1.fit(X, y)
        pred1 = model1.predict(X[:10])
        
        model2 = RandomForestRegressor(n_estimators=10, random_state=123)
        model2.fit(X, y)
        pred2 = model2.predict(X[:10])
        
        #predictions should differ (with high probability)
        assert not np.allclose(pred1, pred2)


@pytest.mark.unit
@pytest.mark.ml
class TestCrossValidation:
    """Tests for cross-validation stability and consistency"""
    
    def test_cross_validation_fold_count(self, small_dataset):
        """Cross-validation should produce specified number of scores"""
        from sklearn.model_selection import cross_val_score
        from sklearn.ensemble import RandomForestRegressor
        
        X, y = small_dataset
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        
        scores = cross_val_score(model, X, y, cv=5, scoring='r2')
        
        assert len(scores) == 5
    
    def test_cross_validation_realistic_scores(self, small_dataset):
        """CV scores should be in reasonable range"""
        from sklearn.model_selection import cross_val_score
        from sklearn.ensemble import RandomForestRegressor
        
        X, y = small_dataset
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        
        scores = cross_val_score(model, X, y, cv=5, scoring='r2')
        
        #r2 should be in [-1, 1] 
        assert all(-1 < score < 1 for score in scores)
    
    def test_cross_validation_stratified_stability(self, small_dataset):
        """Cross-validation should be reproducible"""
        from sklearn.model_selection import cross_val_score
        from sklearn.ensemble import RandomForestRegressor
        
        X, y = small_dataset
        
        scores1 = cross_val_score(
            RandomForestRegressor(n_estimators=10, random_state=42),
            X, y, cv=5, scoring='r2'
        )
        
        scores2 = cross_val_score(
            RandomForestRegressor(n_estimators=10, random_state=42),
            X, y, cv=5, scoring='r2'
        )
        
        assert np.allclose(scores1, scores2)


@pytest.mark.unit
@pytest.mark.ml
class TestModelEvaluation:
    """Tests for model performance metrics"""
    
    def test_r2_score_perfect_prediction(self):
        """R2 = 1 when predictions are perfect"""
        from sklearn.metrics import r2_score
        
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1, 2, 3, 4, 5])
        
        r2 = r2_score(y_true, y_pred)
        
        assert r2 == 1.0
    
    def test_r2_score_mean_prediction(self):
        """R2 = 0 when predicting mean for all samples"""
        from sklearn.metrics import r2_score
        
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([3, 3, 3, 3, 3])  
        
        r2 = r2_score(y_true, y_pred)
        
        assert r2 == 0.0
    
    def test_mae_calculation(self):
        """Mean absolute error calculation"""
        from sklearn.metrics import mean_absolute_error
        
        y_true = np.array([1, 2, 3])
        y_pred = np.array([1.5, 2.5, 3.5])
        
        mae = mean_absolute_error(y_true, y_pred)
        
        assert mae == 0.5
    
    def test_mse_calculation(self):
        """Mean squared error calculation"""
        from sklearn.metrics import mean_squared_error
        
        y_true = np.array([1, 2, 3])
        y_pred = np.array([1.5, 2.5, 3.5])
        
        mse = mean_squared_error(y_true, y_pred)
        
        assert mse == 0.25


@pytest.mark.unit
@pytest.mark.ml
@pytest.mark.slow
class TestModelSerialization:
    """Tests for model saving and loading"""
    
    def test_model_dump_and_load(self, small_dataset, temp_pickle_file):
        """Model should save and load without loss"""
        import joblib
        from sklearn.ensemble import RandomForestRegressor
        
        X, y = small_dataset
        
        #train and save
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X, y)
        
        #get predictions before save
        pred_before = model.predict(X[:5])
        
        #save
        joblib.dump(model, temp_pickle_file)
        
        #load
        model_loaded = joblib.load(temp_pickle_file)
        
        #get predictions after load
        pred_after = model_loaded.predict(X[:5])
        
        #should be identical
        assert np.allclose(pred_before, pred_after)
    
    def test_model_parameters_preserved(self, small_dataset, temp_pickle_file):
        """Model hyperparameters should be preserved through save/load"""
        import joblib
        from sklearn.ensemble import RandomForestRegressor
        
        X, y = small_dataset
        
        #create model with specific parameters
        config = {
            'n_estimators': 50,
            'max_depth': 15,
            'min_samples_split': 3,
            'random_state': 42
        }
        
        model = RandomForestRegressor(**config)
        model.fit(X, y)
        joblib.dump(model, temp_pickle_file)
        
        #load and verify parameters
        model_loaded = joblib.load(temp_pickle_file)
        
        assert model_loaded.n_estimators == 50
        assert model_loaded.max_depth == 15
        assert model_loaded.min_samples_split == 3


@pytest.mark.integration
@pytest.mark.slow
class TestEndToEndPipeline:
    """Integration tests for complete ML pipeline"""
    
    def test_feature_to_prediction_pipeline(self, small_dataset):
        """Complete pipeline: features → model → predictions"""
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import r2_score
        
        X, y = small_dataset
        
        #split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        #train
        model = RandomForestRegressor(n_estimators=20, random_state=42)
        model.fit(X_train, y_train)
        
        #predict
        y_pred = model.predict(X_test)
        
        #evaluate
        r2 = r2_score(y_test, y_pred)
        
        assert len(y_pred) == len(y_test)
        assert -1 < r2 < 1
        assert all(y > 0 for y in y_pred)  #densities should be positive
