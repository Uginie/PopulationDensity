# Population Density ML Backend

This backend provides machine learning predictions for population density based on geographical coordinates.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Train the model:
   ```bash
   python train_model.py
   ```

3. Run the Flask API:
   ```bash
   python app.py
   ```

The API will be available at http://localhost:5000/predict

## API Usage

POST /predict
Body: {"lat": number, "lng": number}
Response: {"density": number} (normalized 0-1 for heatmap intensity)

## Model Details

- Uses Linear Regression
- Features: latitude, longitude, distance to city center, land use
- Trained on synthetic data (replace with real census data for production)