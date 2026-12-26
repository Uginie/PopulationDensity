UK Population Density Heatmap

In bash
- Install dependencies
pip install -r requirements.txt

======================================================

Check if data files exist

- Train the Model

If data files are not present or you want to retrain:
Already trained model should be on the Gitlab

```bash
cd backend
python train_model.py
```

What it does:
- Loads 35,673 population density entries
- Loads 35,672 UK LSOA centroids
- Loads/generates 13 OSM features per location
- Trains Random Forest Regressor
- Saves `population_model.pkl`
- Saves `osm_features_enhanced.csv` 

==========================================================

Run the System - Two terminals required

Terminal 1 - Backend API:
```bash
cd backend
python app.py
```
- Prints: Running on http://127.0.0.1:5000

=========================================================

Terminal 2 - Frontend:
```bash
python -m http.server 8000 --directory src
```
- Prints: Serving HTTP on 0.0.0.0 port 8000

=========================================================

Browser: Open `http://localhost:8000`

Click "Toggle Heatmap" to see density predictions.

===========================================================

Run Tests

```bash
#All tests
python -m pytest tests/ -v

#Specific test file
python -m pytest tests/test_app.py -v
python -m pytest tests/test_ml_pipeline.py -v
```

- Expected Result: 72 passed, 2 errors (non-critical)

================================================================

Project Structure

PROJECT/
├── backend/
│   ├── app.py                    #Flask API 
│   ├── train_model.py            #Model training script
│   ├── population_model.pkl      #Trained model
│   ├── osm_features_enhanced.csv #Feature lookup 
│   ├── LSOA_centroids.csv        #UK coordinates
│   ├── population_data.csv       #Training data 
│   └── requirements.txt           #Dependencies
│
├── src/
│   ├── index.html                #Web page
│   ├── app.js                    #Frontend logic
│   └── styles.css                #CSS
│
├── leaflet/                      #Map library
├── tests/                        #Test suite 
└── pytest.ini                    #Test config

==================================================================

API Endpoints

```
GET  /model_info       # Model status & configuration
POST /predict          # Single location prediction
POST /predict_batch    # Batch predictions (28 locations)
GET  /cache_stats      # Prediction cache statistics
```
