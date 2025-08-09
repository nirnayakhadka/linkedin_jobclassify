from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import logging
import os
from typing import Dict, List, Optional
import traceback
import pickle
from contextlib import asynccontextmanager
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# Global variables to hold the pipeline
pipeline = None

try:
    from main_pipeline import JobClassificationPipeline
except ImportError as e:
    print(f"Import error: {e}")
    print("api.py")
    raise

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global pipeline
    logger.info("Initializing Job Classification Pipeline...")
    
    try:
        pipeline = JobClassificationPipeline()
        
        # Check if the pipeline has the required method
        predict_method = None
        if hasattr(pipeline, 'predict_Job_Ttl'):
            predict_method = 'predict_Job_Ttl'
        elif hasattr(pipeline, 'predict_job_category'):
            predict_method = 'predict_job_category'
        elif hasattr(pipeline, 'predict'):
            predict_method = 'predict'
        
        if not predict_method:
            logger.error("No prediction method found in pipeline")
            logger.info(f"Available methods: {[method for method in dir(pipeline) if callable(getattr(pipeline, method)) and not method.startswith('_')]}")
            raise Exception("No prediction method found")
        
        # Store the method name for later use
        pipeline._prediction_method = predict_method
        logger.info(f"Using prediction method: {predict_method}")
        
        # Check if models directory exists
        models_dir = "models"
        if not os.path.exists(models_dir):
            logger.error(f"Models directory '{models_dir}' not found!")
            logger.info("Please run the training pipeline first: python main.py --train")
            raise Exception("Models directory not found")
        
        # List all files in models directory for debugging
        model_files = os.listdir(models_dir)
        logger.info(f"Files in models directory: {model_files}")
        
        # Try to load model and preprocessors manually if needed
        try:
            # Load model
            model_path = os.path.join(models_dir, "best_model.pkl")
            if os.path.exists(model_path):
                if hasattr(pipeline, 'model_trainer') and hasattr(pipeline.model_trainer, 'load_model'):
                    pipeline.model_trainer.load_model(model_path)
                    logger.info("Model loaded successfully via model_trainer")
                else:
                    # Try to load model directly
                    with open(model_path, 'rb') as f:
                        model = pickle.load(f)
                    if hasattr(pipeline, 'model_trainer'):
                        pipeline.model_trainer.model = model
                    logger.info("Model loaded directly")
            else:
                logger.error(f"Model file not found: {model_path}")
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            # Load preprocessors
            preprocessor_files = {
                'vectorizer': os.path.join(models_dir, "vectorizer.pkl"),
                'label_encoder': os.path.join(models_dir, "label_encoder.pkl"),
                'tfidf_vectorizer': os.path.join(models_dir, "tfidf_vectorizer.pkl")  # Alternative name
            }
            
            # Check which preprocessor files exist
            existing_files = {name: path for name, path in preprocessor_files.items() if os.path.exists(path)}
            logger.info(f"Found preprocessor files: {list(existing_files.keys())}")
            
            if hasattr(pipeline, 'preprocessor'):
                # Try to load via preprocessor's method first
                if hasattr(pipeline.preprocessor, 'load_preprocessors'):
                    try:
                        pipeline.preprocessor.load_preprocessors()
                        logger.info("Preprocessors loaded via preprocessor.load_preprocessors()")
                    except Exception as e:
                        logger.warning(f"Failed to load via load_preprocessors(): {e}")
                        # Load manually
                        load_preprocessors_manually(pipeline, existing_files)
                else:
                    # Load manually
                    load_preprocessors_manually(pipeline, existing_files)
            else:
                logger.error("Pipeline has no preprocessor attribute")
                raise Exception("Pipeline preprocessor not found")
                
        except Exception as load_error:
            logger.error(f"Failed to load model/preprocessors: {load_error}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise
        
        logger.info("Pipeline initialized successfully with model and preprocessors")
        
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Job Classification Pipeline...")

def load_preprocessors_manually(pipeline, existing_files):
    """Manually load preprocessor files"""
    try:
        # Load vectorizer
        vectorizer_path = existing_files.get('vectorizer') or existing_files.get('tfidf_vectorizer')
        if vectorizer_path:
            with open(vectorizer_path, 'rb') as f:
                vectorizer = pickle.load(f)
            pipeline.preprocessor.vectorizer = vectorizer
            logger.info(f"Vectorizer loaded from {vectorizer_path}")
        else:
            logger.error("No vectorizer file found")
            raise FileNotFoundError("Vectorizer file not found")
        
        # Load label encoder
        if 'label_encoder' in existing_files:
            with open(existing_files['label_encoder'], 'rb') as f:
                label_encoder = pickle.load(f)
            pipeline.preprocessor.label_encoder = label_encoder
            logger.info("Label encoder loaded successfully")
        else:
            logger.warning("Label encoder file not found")
            
    except Exception as e:
        logger.error(f"Manual loading failed: {e}")
        raise

# Create FastAPI app with lifespan
app = FastAPI(
    title="Job Classification API",
    description="API for classifying job descriptions into categories",
    version="1.0.0",
    lifespan=lifespan
)

class JobDescription(BaseModel):
    job_description: str

class PredictionResponse(BaseModel):
    predicted_category: str
    confidence: float
    top_predictions: List[Dict[str, float]]

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    pipeline_status = "unknown"
    model_loaded = False
    preprocessor_loaded = False
    
    if pipeline is not None:
        pipeline_status = "loaded"
        
        # Check if prediction method is available
        predict_method = getattr(pipeline, '_prediction_method', None)
        if predict_method and hasattr(pipeline, predict_method):
            pipeline_status = "method_available"
            
            # Check if model is loaded
            if (hasattr(pipeline, 'model_trainer') and 
                pipeline.model_trainer is not None and 
                hasattr(pipeline.model_trainer, 'model') and 
                pipeline.model_trainer.model is not None):
                model_loaded = True
                
            # Check if preprocessors are loaded
            if (hasattr(pipeline, 'preprocessor') and 
                pipeline.preprocessor is not None):
                
                # Check vectorizer
                vectorizer_loaded = (
                    hasattr(pipeline.preprocessor, 'vectorizer') and 
                    pipeline.preprocessor.vectorizer is not None
                )
                
                # Check label encoder (optional)
                label_encoder_loaded = (
                    hasattr(pipeline.preprocessor, 'label_encoder') and 
                    pipeline.preprocessor.label_encoder is not None
                )
                
                preprocessor_loaded = vectorizer_loaded
                
            if model_loaded and preprocessor_loaded:
                pipeline_status = "fully_ready"
    
    return {
        "status": "healthy",
        "pipeline_status": pipeline_status,
        "pipeline_loaded": pipeline is not None,
        "model_loaded": model_loaded,
        "preprocessor_loaded": preprocessor_loaded,
        "vectorizer_loaded": preprocessor_loaded,
        "api_version": "1.0.0"
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_job_category(job_data: JobDescription):
    """Predict job category for a given job description"""
    try:
        # Check if pipeline is initialized
        if pipeline is None:
            raise HTTPException(status_code=500, detail="Pipeline not initialized. Please check server logs.")
        
        # Check if method exists
        predict_method = getattr(pipeline, '_prediction_method', None)
        if not predict_method or not hasattr(pipeline, predict_method):
            available_methods = [method for method in dir(pipeline) if callable(getattr(pipeline, method)) and not method.startswith('_')]
            raise HTTPException(
                status_code=500, 
                detail=f"No prediction method found. Available methods: {available_methods}"
            )
        
        # Validate input
        if not job_data.job_description.strip():
            raise HTTPException(status_code=400, detail="Job description cannot be empty")
        
        logger.info(f"Making prediction for job description: {job_data.job_description[:100]}...")
        
        # Make prediction using the correct method
        prediction_func = getattr(pipeline, predict_method)
        result = prediction_func(job_data.job_description)
        
        logger.info(f"Raw prediction result: {result}")
        
        # Handle different return formats
        if isinstance(result, str):
            # If the method returns just a string, convert to expected format
            result = {
                'predicted_category': result,
                'confidence': 1.0,
                'top_predictions': [{result: 1.0}]
            }
        elif isinstance(result, dict):
            # Check for errors in prediction result
            if 'error' in result:
                error_msg = result['error']
                if "not fitted" in error_msg.lower() or "vectorizer" in error_msg.lower():
                    raise HTTPException(
                        status_code=500, 
                        detail="Preprocessors not properly loaded. Please restart the API server or retrain the model."
                    )
                elif "No such file or directory" in error_msg or "FileNotFoundError" in error_msg:
                    raise HTTPException(
                        status_code=500, 
                        detail="Model files not found. Please train the model first by running the training pipeline."
                    )
                else:
                    raise HTTPException(status_code=500, detail=f"Prediction failed: {error_msg}")
            
            # Ensure required keys exist
            if 'predicted_category' not in result:
                raise HTTPException(status_code=500, detail="Invalid prediction result: missing predicted_category")
            
            # Set default values for missing keys
            if 'confidence' not in result:
                result['confidence'] = 1.0
            if 'top_predictions' not in result:
                result['top_predictions'] = [{result['predicted_category']: result['confidence']}]
        else:
            raise HTTPException(status_code=500, detail=f"Unexpected prediction result format: {type(result)}")
        
        # Format top predictions for consistent response
        if 'top_predictions' in result and isinstance(result['top_predictions'], list):
            formatted_predictions = []
            for pred in result['top_predictions']:
                if isinstance(pred, dict):
                    # Handle different dict formats
                    if 'category' in pred and 'probability' in pred:
                        formatted_predictions.append({pred['category']: pred['probability']})
                    else:
                        formatted_predictions.append(pred)
                else:
                    # Handle non-dict predictions
                    formatted_predictions.append({str(pred): 1.0})
            result['top_predictions'] = formatted_predictions
        
        logger.info(f"Prediction successful: {result['predicted_category']} with confidence {result['confidence']:.2f}")
        return PredictionResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected prediction error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/predict-batch")
async def predict_batch(job_descriptions: List[str]):
    """Predict job categories for multiple job descriptions"""
    try:
        if pipeline is None:
            raise HTTPException(status_code=500, detail="Pipeline not initialized")
        
        # Check if method exists
        predict_method = getattr(pipeline, '_prediction_method', None)
        if not predict_method or not hasattr(pipeline, predict_method):
            raise HTTPException(status_code=500, detail="No prediction method available")
            
        if not job_descriptions:
            raise HTTPException(status_code=400, detail="Job descriptions list cannot be empty")
        if len(job_descriptions) > 100:
            raise HTTPException(status_code=400, detail="Batch size cannot exceed 100 descriptions")
        
        results = []
        for i, desc in enumerate(job_descriptions):
            try:
                if not desc.strip():
                    results.append({"index": i, "error": "Empty job description"})
                    continue
                    
                # Use the correct prediction method
                prediction_func = getattr(pipeline, predict_method)
                result = prediction_func(desc)
                
                if isinstance(result, dict) and 'error' not in result:
                    result["index"] = i
                    results.append(result)
                elif isinstance(result, str):
                    results.append({
                        "index": i, 
                        "predicted_category": result,
                        "confidence": 1.0
                    })
                else:
                    error_msg = result.get('error', 'Unknown error') if isinstance(result, dict) else str(result)
                    results.append({"index": i, "error": error_msg})
            except Exception as e:
                logger.error(f"Error predicting job {i}: {e}")
                results.append({"index": i, "error": str(e)})
        
        return {"predictions": results}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/model-info")
async def get_model_info():
    """Get information about the loaded model and pipeline"""
    try:
        if pipeline is None:
            raise HTTPException(status_code=500, detail="Pipeline not initialized")
        
        model_info = {
            "pipeline_type": str(type(pipeline).__name__),
            "available_methods": [m for m in dir(pipeline) if callable(getattr(pipeline, m, None)) and not m.startswith('_')],
            "prediction_method": getattr(pipeline, '_prediction_method', 'Not determined'),
        }
        
        # Get model trainer info
        if hasattr(pipeline, 'model_trainer') and pipeline.model_trainer:
            model_info.update({
                "model_trainer_type": str(type(pipeline.model_trainer).__name__),
                "model_loaded": hasattr(pipeline.model_trainer, 'model') and pipeline.model_trainer.model is not None,
                "model_name": getattr(pipeline.model_trainer, 'model_name', 'Unknown'),
            })
            
        # Get preprocessor info
        if hasattr(pipeline, 'preprocessor') and pipeline.preprocessor:
            model_info.update({
                "preprocessor_type": str(type(pipeline.preprocessor).__name__),
                "vectorizer_loaded": hasattr(pipeline.preprocessor, 'vectorizer') and pipeline.preprocessor.vectorizer is not None,
                "label_encoder_loaded": hasattr(pipeline.preprocessor, 'label_encoder') and pipeline.preprocessor.label_encoder is not None,
            })
        
        # Check for model files
        models_dir = "models"
        if os.path.exists(models_dir):
            model_files = os.listdir(models_dir)
            model_info["model_files"] = model_files
            model_info["model_files_detail"] = {
                "best_model.pkl": os.path.exists(os.path.join(models_dir, "best_model.pkl")),
                "vectorizer.pkl": os.path.exists(os.path.join(models_dir, "vectorizer.pkl")),
                "tfidf_vectorizer.pkl": os.path.exists(os.path.join(models_dir, "tfidf_vectorizer.pkl")),
                "label_encoder.pkl": os.path.exists(os.path.join(models_dir, "label_encoder.pkl")),
            }
        else:
            model_info["model_files"] = []
            model_info["models_directory_exists"] = False
        
        return model_info
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Model info error: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/reload")
async def reload_pipeline():
    """Reload the pipeline and model files"""
    try:
        global pipeline
        logger.info("Reloading pipeline...")
        
        # Check if models exist
        models_dir = "models"
        if not os.path.exists(models_dir):
            raise HTTPException(status_code=400, detail="Models directory not found. Please train the model first.")
        
        # Reinitialize pipeline
        pipeline = JobClassificationPipeline()
        
        # Determine prediction method
        predict_method = None
        if hasattr(pipeline, 'predict_Job_Ttl'):
            predict_method = 'predict_Job_Ttl'
        elif hasattr(pipeline, 'predict_job_category'):
            predict_method = 'predict_job_category'
        elif hasattr(pipeline, 'predict'):
            predict_method = 'predict'
        
        if predict_method:
            pipeline._prediction_method = predict_method
            logger.info(f"Using prediction method: {predict_method}")
        
        # Load model and preprocessors
        model_path = os.path.join(models_dir, "best_model.pkl")
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            if hasattr(pipeline, 'model_trainer'):
                pipeline.model_trainer.model = model
            logger.info("Model reloaded successfully")
        
        # Load preprocessors
        preprocessor_files = {
            'vectorizer': os.path.join(models_dir, "vectorizer.pkl"),
            'tfidf_vectorizer': os.path.join(models_dir, "tfidf_vectorizer.pkl"),
            'label_encoder': os.path.join(models_dir, "label_encoder.pkl")
        }
        
        existing_files = {name: path for name, path in preprocessor_files.items() if os.path.exists(path)}
        
        if hasattr(pipeline, 'preprocessor'):
            load_preprocessors_manually(pipeline, existing_files)
        
        return {
            "message": "Pipeline reloaded successfully", 
            "status": "success",
            "prediction_method": predict_method,
            "loaded_files": list(existing_files.keys())
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Reload error: {e}")
        raise HTTPException(status_code=500, detail=f"Reload error: {str(e)}")

@app.get("/", response_class=HTMLResponse)
async def job_classifier_ui():
    """Web UI for job classification"""
    return HTMLResponse(content="""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Job Classification UI</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                background-color: #f8f9fa;
                margin: 0;
                padding: 0;
            }
            .container {
                max-width: 800px;
                margin: 40px auto;
                background-color: #fff;
                padding: 30px;
                border-radius: 12px;
                box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
            }
            h2 {
                text-align: center;
                color: #333;
                margin-bottom: 30px;
            }
            .status-check {
                margin-bottom: 20px;
                padding: 15px;
                border-radius: 8px;
                font-size: 14px;
                font-weight: 500;
            }
            .status-ready { background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
            .status-warning { background-color: #fff3cd; color: #856404; border: 1px solid #ffeaa7; }
            .status-error { background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
            .button-group {
                margin-bottom: 20px;
                display: flex;
                gap: 10px;
                flex-wrap: wrap;
            }
            textarea {
                width: 100%;
                height: 150px;
                padding: 15px;
                font-size: 16px;
                border: 2px solid #e9ecef;
                border-radius: 8px;
                margin-bottom: 20px;
                resize: vertical;
                box-sizing: border-box;
                font-family: inherit;
            }
            textarea:focus {
                outline: none;
                border-color: #007bff;
                box-shadow: 0 0 0 3px rgba(0, 123, 255, 0.1);
            }
            button {
                padding: 12px 20px;
                font-size: 14px;
                background-color: #007bff;
                color: white;
                border: none;
                border-radius: 6px;
                cursor: pointer;
                transition: background-color 0.3s ease;
                font-weight: 500;
            }
            button:hover:not(:disabled) {
                background-color: #0056b3;
            }
            button:disabled {
                background-color: #6c757d;
                cursor: not-allowed;
            }
            button.secondary {
                background-color: #6c757d;
            }
            button.secondary:hover:not(:disabled) {
                background-color: #545b62;
            }
            button.success {
                background-color: #28a745;
            }
            button.success:hover:not(:disabled) {
                background-color: #218838;
            }
            .result {
                margin-top: 25px;
                padding: 20px;
                background-color: #f8f9fa;
                border-radius: 8px;
                font-size: 16px;
                line-height: 1.6;
                color: #212529;
            }
            .error {
                color: #dc3545;
                background-color: #f8d7da;
                border: 1px solid #f5c6cb;
                padding: 15px;
                border-radius: 6px;
                margin-top: 20px;
            }
            .loading {
                color: #007bff;
                background-color: #cce7ff;
                border: 1px solid #b3d7ff;
                padding: 15px;
                border-radius: 6px;
                margin-top: 20px;
                text-align: center;
            }
            .prediction-details {
                margin-top: 15px;
            }
            .prediction-details strong {
                color: #495057;
            }
            .top-predictions {
                margin-top: 10px;
            }
            .top-predictions ul {
                margin: 5px 0;
                padding-left: 20px;
            }
            .top-predictions li {
                margin: 5px 0;
            }
            .help-text {
                font-size: 13px;
                color: #6c757d;
                margin-top: 10px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h2>🤖 Job Description Classifier</h2>
            <div id="statusCheck" class="status-check">Checking system status...</div>
            
            <div class="button-group">
                <button onclick="checkStatus()">🔄 Check Status</button>
                <button onclick="reloadPipeline()" class="success">🔁 Reload Pipeline</button>
                <button onclick="showModelInfo()" class="secondary">ℹ️ Model Info</button>
            </div>
            
            <textarea id="jobDescription" placeholder="Enter a job description here...
Example: Software Developer with Python experience required. Must have knowledge of Django, Flask, and REST APIs. Bachelor's degree in Computer Science preferred."></textarea>
            
            <button id="predictBtn" onclick="predict()">🎯 Predict Job Category</button>
            
            <div class="help-text">
                💡 Tip: Press Ctrl+Enter to predict quickly
            </div>
            
            <div class="result" id="result"></div>
        </div>

        <script>
            async function checkStatus() {
                const statusDiv = document.getElementById("statusCheck");
                statusDiv.innerHTML = "🔄 Checking status...";
                
                try {
                    const response = await fetch("/health");
                    const data = await response.json();
                    
                    let statusIcon = "";
                    let statusClass = "";
                    let statusText = "";
                    
                    if (data.pipeline_status === "fully_ready") {
                        statusIcon = "✅";
                        statusClass = "status-ready";
                        statusText = "System Ready - Model and preprocessors loaded successfully";
                    } else if (data.pipeline_status === "method_available") {
                        statusIcon = "⚠️";
                        statusClass = "status-warning";
                        statusText = "Pipeline loaded but some components may need reloading";
                    } else if (data.pipeline_status === "loaded") {
                        statusIcon = "⚠️";
                        statusClass = "status-warning";
                        statusText = "Pipeline loaded but prediction method not available";
                    } else {
                        statusIcon = "❌";
                        statusClass = "status-error";
                        statusText = "Pipeline not initialized properly";
                    }
                    
                    statusDiv.className = `status-check ${statusClass}`;
                    statusDiv.innerHTML = `${statusIcon} ${statusText}`;
                    
                } catch (err) {
                    statusDiv.className = "status-check status-error";
                    statusDiv.innerHTML = "❌ Error checking status - API may be down";
                }
            }

            async function reloadPipeline() {
                const resultDiv = document.getElementById("result");
                resultDiv.innerHTML = '<div class="loading">🔄 Reloading pipeline...</div>';
                
                try {
                    const response = await fetch("/reload", { method: "POST" });
                    const data = await response.json();
                    
                    if (response.ok) {
                        resultDiv.innerHTML = `
                            <div style="background-color: #d4edda; color: #155724; padding: 15px; border-radius: 6px;">
                                ✅ <strong>Pipeline reloaded successfully!</strong><br>
                                Prediction method: ${data.prediction_method || 'Unknown'}<br>
                                Loaded files: ${data.loaded_files ? data.loaded_files.join(', ') : 'None'}
                            </div>
                        `;
                        // Also update status
                        setTimeout(checkStatus, 1000);
                    } else {
                        resultDiv.innerHTML = `<div class="error">❌ Reload failed: ${data.detail || data.error || 'Unknown error'}</div>`;
                    }
                } catch (err) {
                    resultDiv.innerHTML = `<div class="error">❌ Error reloading pipeline: ${err.message}</div>`;
                }
            }

            async function showModelInfo() {
                const resultDiv = document.getElementById("result");
                resultDiv.innerHTML = '<div class="loading">📊 Loading model information...</div>';
                
                try {
                    const response = await fetch("/model-info");
                    const data = await response.json();
                    
                    if (response.ok) {
                        let info = `
                            <div class="prediction-details">
                                <strong>🔧 Pipeline Information:</strong><br>
                                • Type: ${data.pipeline_type}<br>
                                • Prediction Method: ${data.prediction_method}<br>
                                • Model Loaded: ${data.model_loaded ? '✅' : '❌'}<br>
                                • Vectorizer Loaded: ${data.vectorizer_loaded ? '✅' : '❌'}<br>
                                • Label Encoder Loaded: ${data.label_encoder_loaded ? '✅' : '❌'}<br>
                        `;
                        
                        if (data.model_files && data.model_files.length > 0) {
                            info += `<br><strong>📁 Model Files:</strong><br>`;
                            data.model_files.forEach(file => {
                                info += `• ${file}<br>`;
                            });
                        }
                        
                        if (data.available_methods && data.available_methods.length > 0) {
                            info += `<br><strong>🎯 Available Methods:</strong><br>`;
                            data.available_methods.slice(0, 10).forEach(method => {
                                info += `• ${method}<br>`;
                            });
                        }
                        
                        info += `</div>`;
                        resultDiv.innerHTML = info;
                    } else {
                        resultDiv.innerHTML = `<div class="error">❌ Failed to get model info: ${data.detail || 'Unknown error'}</div>`;
                    }
                } catch (err) {
                    resultDiv.innerHTML = `<div class="error">❌ Error getting model info: ${err.message}</div>`;
                }
            }

            async function predict() {
                const jobDescription = document.getElementById("jobDescription").value.trim();
                const resultDiv = document.getElementById("result");
                const predictBtn = document.getElementById("predictBtn");
                
                if (!jobDescription) {
                    resultDiv.innerHTML = '<div class="error">❌ Please enter a job description</div>';
                    return;
                }
                
                // Disable button and show loading
                predictBtn.disabled = true;
                predictBtn.innerHTML = "🔄 Predicting...";
                resultDiv.innerHTML = '<div class="loading">🤖 Analyzing job description...</div>';
                
                try {
                    const response = await fetch("/predict", {
                        method: "POST",
                        headers: {
                            "Content-Type": "application/json"
                        },
                        body: JSON.stringify({
                            job_description: jobDescription
                        })
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        let confidencePercent = (data.confidence * 100).toFixed(1);
                        let result = `
                            <div class="prediction-details">
                                <strong>🎯 Predicted Category:</strong> ${data.predicted_category}<br>
                                <strong>📊 Confidence:</strong> ${confidencePercent}%<br>
                        `;
                        
                        if (data.top_predictions && data.top_predictions.length > 0) {
                            result += `
                                <div class="top-predictions">
                                    <strong>🏆 Top Predictions:</strong>
                                    <ul>
                            `;
                            
                            data.top_predictions.slice(0, 5).forEach(pred => {
                                if (typeof pred === 'object') {
                                    Object.entries(pred).forEach(([category, prob]) => {
                                        let percentage = (prob * 100).toFixed(1);
                                        result += `<li>${category}: ${percentage}%</li>`;
                                    });
                                } else {
                                    result += `<li>${pred}</li>`;
                                }
                            });
                            
                            result += `
                                    </ul>
                                </div>
                            `;
                        }
                        
                        result += `</div>`;
                        resultDiv.innerHTML = result;
                        
                    } else {
                        let errorMsg = data.detail || data.error || 'Unknown error occurred';
                        
                        // Provide helpful error messages
                        if (errorMsg.includes('not fitted') || errorMsg.includes('vectorizer')) {
                            errorMsg += '<br><br>💡 <strong>Solution:</strong> Try clicking "Reload Pipeline" button above.';
                        } else if (errorMsg.includes('not found') || errorMsg.includes('FileNotFoundError')) {
                            errorMsg += '<br><br>💡 <strong>Solution:</strong> Please train the model first by running: <code>python main.py --train</code>';
                        }
                        
                        resultDiv.innerHTML = `<div class="error">❌ Prediction failed:<br>${errorMsg}</div>`;
                    }
                    
                } catch (err) {
                    resultDiv.innerHTML = `<div class="error">❌ Network error: ${err.message}<br><br>💡 Make sure the API server is running.</div>`;
                } finally {
                    // Re-enable button
                    predictBtn.disabled = false;
                    predictBtn.innerHTML = "🎯 Predict Job Category";
                }
            }
            
            // Keyboard shortcut for prediction
            document.addEventListener('keydown', function(e) {
                if (e.ctrlKey && e.key === 'Enter') {
                    e.preventDefault();
                    predict();
                }
            });
            
            // Auto-resize textarea
            document.getElementById('jobDescription').addEventListener('input', function() {
                this.style.height = 'auto';
                this.style.height = this.scrollHeight + 'px';
            });
            
            // Check status on page load
            window.addEventListener('load', function() {
                checkStatus();
            });
            
            // Example job descriptions for testing
            const examples = [
                "Software Developer with Python experience required. Must have knowledge of Django, Flask, and REST APIs. Bachelor's degree in Computer Science preferred.",
                "Marketing Manager needed to develop and execute marketing campaigns. Experience with digital marketing, social media, and analytics required.",
                "Registered Nurse position available in ICU. Must have current RN license and 2+ years critical care experience.",
                "Financial Analyst role focusing on budget planning and financial reporting. CPA certification preferred.",
                "Sales Representative needed for B2B software sales. Experience with CRM systems and cold calling required."
            ];
            
            // Add example buttons (optional enhancement)
            function addExamples() {
                const container = document.querySelector('.container');
                const textarea = document.getElementById('jobDescription');
                
                const exampleDiv = document.createElement('div');
                exampleDiv.innerHTML = `
                    <div style="margin-bottom: 15px;">
                        <strong>📝 Try these examples:</strong>
                        <div style="margin-top: 10px; display: flex; flex-wrap: wrap; gap: 5px;">
                            ${examples.map((example, index) => 
                                `<button onclick="useExample(${index})" style="padding: 5px 10px; font-size: 12px; background-color: #e9ecef; color: #495057; border: 1px solid #ced4da;">${example.substring(0, 30)}...</button>`
                            ).join('')}
                        </div>
                    </div>
                `;
                
                textarea.parentNode.insertBefore(exampleDiv, textarea);
            }
            
            function useExample(index) {
                document.getElementById('jobDescription').value = examples[index];
                // Auto-resize after setting value
                const textarea = document.getElementById('jobDescription');
                textarea.style.height = 'auto';
                textarea.style.height = textarea.scrollHeight + 'px';
            }
            
            // Add examples on load
            window.addEventListener('load', function() {
                setTimeout(addExamples, 100);
            });
        </script>
    </body>
    </html>
    """)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True,
        log_level="info"
    )