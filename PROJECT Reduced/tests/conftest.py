"""
Pytest configuration and shared fixtures for all tests

Provides:
- Sample datasets (features, centroids, labels)
- Temporary file/directory handling
- Mock objects for external dependencies
- Test utilities
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import os
from unittest.mock import MagicMock


#data fixtures - features
@pytest.fixture
def sample_osm_features():
    """Sample OSM features (7 dimensions)
    
    Represents:
    - Residential buildings count
    - Road segment count
    - Amenity locations
    - Transit stations
    - Healthcare facilities
    - Education facilities
    - Commercial locations
    """
    return [10.0, 20.0, 30.0, 5.0, 8.0, 3.0, 2.0]


@pytest.fixture
def sample_spatial_features():
    """Sample spatial autocorrelation features (6 dimensions)
    
    Represents:
    - Mean neighbor density
    - Std dev neighbor density
    - Max neighbor density
    - Min neighbor density
    - Neighbor count within 5km
    - Urbanization ratio
    """
    return [100.0, 50.0, 200.0, 30.0, 5.0, 0.8]


@pytest.fixture
def sample_all_features():
    """Complete 13-dimensional feature vector"""
    osm = [10.0, 20.0, 30.0, 5.0, 8.0, 3.0, 2.0]  # 7 OSM features
    spatial = [100.0, 50.0, 200.0, 30.0, 5.0, 0.8]  # 6 spatial features
    return osm + spatial


#data fixtures - geographic
@pytest.fixture
def sample_lsoa_codes():
    """Sample LSOA codes representing different UK regions"""
    return [
        'E01000001',  #England
        'E01000002',  #England
        'W01000001',  #Wales
        'S01000001',  #Scotland
        'N01000001',  #Northern Ireland
    ]


@pytest.fixture
def sample_centroids():
    """Sample LSOA centroids (latitude, longitude)
    
    Covers:
    - London 
    - Wales 
    - Scotland 
    - Northern Ireland
    """
    return {
        'E01000001': (51.5, -0.1),       #London
        'E01000002': (51.6, -0.2),       #Greater London
        'W01000001': (51.48, -3.18),     #Cardiff, Wales
        'S01000001': (55.95, -3.19),     #Edinburgh, Scotland
        'N01000001': (54.6, -5.93),      #Belfast, Northern Ireland
    }


@pytest.fixture
def london_bounds():
    """Bounding box for central london tests"""
    return {
        'north': 51.6,
        'south': 51.4,
        'east': 0.1,
        'west': -0.3,
    }


#data fixtures - population data
@pytest.fixture
def sample_population_data():
    """Sample population density data (people/km²)
    
    Values represent realistic UK population density ranges:
    - Urban: 3000-8000 people/km²
    - Suburban: 1000-3000 people/km²
    - Rural: <1000 people/km²
    """
    return {
        'E01000001': 5000.0,      #Urban london
        'E01000002': 4500.0,      #Urban greater london
        'W01000001': 2000.0,      #Suburban cardiff
        'S01000001': 3500.0,      #Urban edinburgh
        'N01000001': 1500.0,      #Suburban belfast
    }


@pytest.fixture
def sample_population_array():
    return np.array([5000.0, 4500.0, 2000.0, 3500.0, 1500.0])


#data fixtures - DataFrames
@pytest.fixture
def sample_features_dataframe():
    """Complete feature matrix with all 13 dimensions.

    Represents features for 3 different LSOA locations.
    """
    np.random.seed(42)
    data = {
        'LSOA_CODE': ['E01000001', 'E01000002', 'W01000001'],
        # OSM features (7)
        'Residential': [10, 15, 8],
        'Road': [20, 25, 18],
        'Amenity': [30, 35, 28],
        'Transit': [5, 6, 4],
        'Healthcare': [8, 9, 7],
        'Education': [3, 4, 2],
        'Commercial': [2, 3, 1],
        # Spatial features (6)
        'MeanNeighbor': [100, 110, 95],
        'StdNeighbor': [50, 55, 48],
        'MaxNeighbor': [200, 210, 195],
        'MinNeighbor': [30, 35, 28],
        'NeighborCount': [5, 6, 4],
        'UrbanizationRatio': [0.8, 0.85, 0.75],
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_labels_dataframe():
    """Population density labels as DataFrame"""
    return pd.DataFrame({
        'LSOA_CODE': ['E01000001', 'E01000002', 'W01000001'],
        'density': [5000.0, 4500.0, 2000.0],
    })


#dataset fixtures
@pytest.fixture
def small_dataset():
    """Small synthetic dataset for pipeline testing
    
    100 samples, 13 features, realistic density values
    """
    np.random.seed(42)
    n_samples = 100
    n_features = 13
    
    #features - mix of small and large values
    X = np.random.RandomState(42).uniform(0, 100, (n_samples, n_features))
    
    #labels - realistic UK population density (500-12000 people/km²)
    y = np.random.RandomState(42).uniform(500, 12000, n_samples)
    
    return X, y


@pytest.fixture
def medium_dataset():
    """Medium synthetic dataset (1000 samples)"""
    np.random.seed(42)
    n_samples = 1000
    n_features = 13
    
    X = np.random.RandomState(42).uniform(0, 100, (n_samples, n_features))
    y = np.random.RandomState(42).uniform(500, 12000, n_samples)
    
    return X, y


#mock fixtures
@pytest.fixture
def mock_model():
    """Mock scikit-learn RandomForest model"""
    model = MagicMock()
    
    #default prediction - constant 5000
    model.predict.return_value = np.array([5000.0])
    
    #feature importances
    model.feature_importances_ = np.array([
        0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05,  #OSM features
        0.20, 0.08, 0.05, 0.03, 0.03, 0.02          #Spatial features
    ])
    
    return model


@pytest.fixture
def mock_features_db():
    """Mock feature lookup database"""
    return {
        'E01000001': [10, 20, 30, 5, 8, 3, 2, 100, 50, 200, 30, 5, 0.8],
        'E01000002': [12, 22, 32, 6, 9, 4, 3, 110, 55, 210, 35, 6, 0.85],
        'W01000001': [8, 18, 28, 4, 7, 2, 1, 95, 48, 195, 28, 4, 0.75],
    }


@pytest.fixture
def mock_cache():
    """Mock prediction cache (empty)"""
    return {}


#configuration fixtures
@pytest.fixture
def test_config():
    """Test configuration parameters"""
    return {
        'MAX_CACHE_SIZE': 10000,
        'CONSISTENT_MIN_DENSITY': 500,
        'CONSISTENT_MAX_DENSITY': 12000,
        'GRID_SIZE': 0.1,
        'NEIGHBOR_RADIUS_KM': 5.0,
        'MAX_DISTANCE_KM': 30.0,
    }


@pytest.fixture
def normalization_bounds():
    """Normalization bounds by zoom level"""
    return {
        0: (50, 16000),
        5: (50, 16000),
        6: (100, 15000),
        8: (100, 15000),
        9: (200, 14000),
        12: (500, 12000),
        15: (1000, 10000),
    }


@pytest.fixture
def uk_bounds():
    """UK geographic bounding box"""
    return {
        'north': 59.0,
        'south': 50.0,
        'east': 2.0,
        'west': -8.0,
    }


#file system fixtures
@pytest.fixture
def temp_data_dir():
    """Create temporary directory for test data files"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def temp_csv_file(temp_data_dir, sample_features_dataframe):
    """Create temporary CSV file with test data"""
    filepath = os.path.join(temp_data_dir, 'test_features.csv')
    sample_features_dataframe.to_csv(filepath, index=False)
    return filepath


@pytest.fixture
def temp_pickle_file(temp_data_dir, mock_model):
    """Create temporary pickle file with mock model"""
    import joblib
    filepath = os.path.join(temp_data_dir, 'test_model.pkl')
    joblib.dump(mock_model, filepath)
    return filepath


#u  tility functions
@pytest.fixture
def assert_predictions_in_range():
    """Asserting predictions are normalized [0, 1]"""
    def _assert(predictions):
        for pred in predictions:
            assert 0.0 <= pred <= 1.0, f"Prediction {pred} outside [0, 1]"
    return _assert


@pytest.fixture
def assert_features_shape():
    """Asserting correct feature dimensions"""
    def _assert(features, expected_dims=13):
        assert len(features) == expected_dims, f"Expected {expected_dims} features, got {len(features)}"
    return _assert


#pytest markers
def pytest_configure(config):
    """Register custom pytest markers"""
    config.addinivalue_line(
        "markers", "unit: unit tests (fast, isolated)"
    )
    config.addinivalue_line(
        "markers", "integration: integration tests (slower)"
    )
    config.addinivalue_line(
        "markers", "slow: slow tests (>1 second)"
    )
    config.addinivalue_line(
        "markers", "api: API endpoint tests"
    )
    config.addinivalue_line(
        "markers", "ml: ML pipeline tests"
    )
