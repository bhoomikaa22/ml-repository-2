# MineShield Rockfall Prediction API

This application hosts the MineShield Rockfall Prediction Machine Learning model via a Flask REST API, ready for deployment on Render.

## Repository Structure
- `app.py`: Flask API entry point.
- `mineshield_preprocessing_pipeline.joblib`: Preprocessing pipeline.
- `mineshield_rockfall_model.pkl`: Random Forest Classifier model binary.
- `requirements.txt`: Python package dependencies.
- `Procfile`: Gunicorn startup command for deployment.

## API Endpoints

### 1. Health Check
- **Method:** `GET`
- **Endpoint:** `/`
- **Response:** 
  ```json
  {
    "message": "MineShield Rockfall Prediction REST API is running.",
    "status": "healthy"
  }
  ```

### 2. Predict
- **Method:** `POST`
- **Endpoint:** `/predict`
- **Headers:** `Content-Type: application/json`
- **Payload Example:** Send a JSON payload containing the feature columns from the original dataset.
- **Response Example:**
  ```json
  {
    "predictions": [
      {
        "predicted_class": "High Risk",
        "probabilities": {
          "Low Risk": 0.1,
          "High Risk": 0.9
        }
      }
    ]
  }
  ```
