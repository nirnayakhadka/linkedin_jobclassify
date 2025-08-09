# Job Classification Pipeline

This project implements a job classification pipeline using FastAPI. It allows users to classify job descriptions into categories through a web interface or API endpoints.

## Project Structure

```
job_classification_pipeline
├── api.py                # FastAPI application for job classification
├── main_pipeline.py      # Contains the JobClassificationPipeline class
├── models                # Directory containing model files
│   └── best_model.pkl    # Serialized model used for predictions
├── requirements.txt       # Lists project dependencies
└── README.md             # Project documentation
```

## Setup Instructions

1. **Clone the repository**:
   ```
   git clone <repository-url>
   cd job_classification_pipeline
   ```

2. **Create a virtual environment** (optional but recommended):
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install dependencies**:
   ```
   pip install -r requirements.txt
   ```

4. **Ensure the model is trained**:
   Make sure to train your model and save it as `models/best_model.pkl`. This file is essential for the pipeline to function correctly.

## Usage

1. **Run the FastAPI application**:
   ```
   python api.py
   ```

2. **Access the web UI**:
   Open your browser and navigate to `http://localhost:8000` to use the job classification interface.

3. **API Endpoints**:
   - **Health Check**: `GET /health` - Check the status of the pipeline.
   - **Predict Job Category**: `POST /predict` - Submit a job description to get predictions.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any improvements or bug fixes.

## License

This project is licensed under the MIT License. See the LICENSE file for details.