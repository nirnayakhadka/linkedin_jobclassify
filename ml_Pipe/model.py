import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
import logging
import numpy as np
import pickle
import os
from typing import Dict, Any, Tuple
from config import config
import json
import re  # for sanitizing metric names


def sanitize_mlflow_name(name: str) -> str:
    """Sanitize metric name to comply with MLflow naming rules."""
    return re.sub(r"[^\w\-.:/ ]", "", name)
import logging
import os
from datetime import datetime
from ingestion import DataIngestion
from preprocessing import DataPreprocessor
# from model import ModelTrainer
from config import config
import pandas as pd

class JobClassificationPipeline:
    def __init__(self):
        self.setup_logging()
        self.logger = logging.getLogger(__name__)
        
        self.data_ingestion = DataIngestion()
        self.preprocessor = DataPreprocessor()
        self.model_trainer = ModelTrainer()
    
    def setup_logging(self):
        """Setup logging configuration"""
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        
        # Create logs directory if it doesn't exist
        os.makedirs("logs", exist_ok=True)
        
        # Configure logging
        logging.basicConfig(
            level=getattr(logging, config.LOG_LEVEL),
            format=log_format,
            handlers=[
                logging.FileHandler(f"logs/pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
                logging.StreamHandler()
            ]
        )
    
    def analyze_dataset(self, data_path: str = None):
        """Analyze the dataset to understand class distribution"""
        self.logger.info("=" * 50)
        self.logger.info("Dataset Analysis")
        self.logger.info("=" * 50)
        
        try:
            # Load data
            data_path = data_path or config.DATA_PATH
            df = self.data_ingestion.load_data(data_path)
            
            print(f"\n📊 Dataset Overview:")
            print(f"Total records: {len(df):,}")
            print(f"Columns: {list(df.columns)}")
            
            # Check for missing values
            print(f"\n🔍 Missing Values:")
            missing = df.isnull().sum()
            for col, count in missing.items():
                if count > 0:
                    print(f"{col}: {count:,} ({count/len(df)*100:.1f}%)")
            
            # Analyze job categories
            if 'Job_Ttl' in df.columns:
                print(f"\n📈 Job Category Distribution:")
                category_counts = df['Job_Ttl'].value_counts()
                print(f"Total categories: {len(category_counts)}")
                print(f"Most common category: {category_counts.index[0]} ({category_counts.iloc[0]:,} jobs)")
                print(f"Least common category: {category_counts.index[-1]} ({category_counts.iloc[-1]:,} jobs)")
                
                # Show categories with very few samples
                min_samples = max(2, int(1 / config.TEST_SIZE) + 1)
                rare_categories = category_counts[category_counts < min_samples]
                
                if len(rare_categories) > 0:
                    print(f"\n⚠️  Categories with < {min_samples} samples (will be filtered):")
                    for cat, count in rare_categories.items():
                        print(f"  {cat}: {count}")
                    print(f"\nTotal categories to be removed: {len(rare_categories)}")
                    print(f"Records to be removed: {rare_categories.sum():,}")
                
                print(f"\n✅ Categories after filtering: {len(category_counts[category_counts >= min_samples])}")
                print(f"Records after filtering: {category_counts[category_counts >= min_samples].sum():,}")
                
                # Show top 10 categories
                print(f"\n🔝 Top 10 Categories:")
                for i, (cat, count) in enumerate(category_counts.head(10).items(), 1):
                    print(f"{i:2d}. {cat}: {count:,} ({count/len(df)*100:.1f}%)")
            
            # Analyze job descriptions
            if 'Job_Desc' in df.columns:
                descriptions = df['Job_Desc'].dropna()
                desc_lengths = descriptions.str.len()
                
                print(f"\n📝 Job Description Analysis:")
                print(f"Average length: {desc_lengths.mean():.0f} characters")
                print(f"Median length: {desc_lengths.median():.0f} characters")
                print(f"Min length: {desc_lengths.min()} characters")
                print(f"Max length: {desc_lengths.max()} characters")
                
        except Exception as e:
            self.logger.error(f"Dataset analysis failed: {e}")
            print(f"Error analyzing dataset: {e}")

    def run_pipeline(self, data_path: str = None, train_all_models: bool = False):
        """Run the complete ML pipeline"""
        try:
            self.logger.info("=" * 50)
            self.logger.info("Starting Job Classification Pipeline")
            self.logger.info("=" * 50)
            
            # Step 1: Data Ingestion
            self.logger.info("Step 1: Data Ingestion")
            data_path = data_path or config.DATA_PATH
            df = self.data_ingestion.load_data(data_path)
            
            # Save raw data to database
            self.data_ingestion.save_to_database(df, "raw_job_data")
            
            # Step 2: Data Preprocessing
            self.logger.info("Step 2: Data Preprocessing")
            X_train, X_test, y_train, y_test, vectorizer, label_encoder = self.preprocessor.preprocess_data(df)
            
            # Save preprocessors
            self.preprocessor.save_preprocessors()
            
            # Step 3: Model Training
            self.logger.info("Step 3: Model Training")
            if train_all_models:
                results = self.model_trainer.train_all_models(
                    X_train, y_train, X_test, y_test, label_encoder
                )
                self.logger.info("Model comparison results:")
                for model_name, result in results.items():
                    self.logger.info(f"{model_name}: {result['metrics']['accuracy']:.4f}")
            else:
                # Train only logistic regression (default/fast option)
                models = self.model_trainer.get_models()
                model, metrics = self.model_trainer.train_single_model(
                    'logistic_regression', models['logistic_regression'],
                    X_train, y_train, X_test, y_test, label_encoder
                )
                self.model_trainer.model = model
                self.model_trainer.model_name = 'logistic_regression'
            
            # Step 4: Save Model
            self.logger.info("Step 4: Saving Model")
            os.makedirs(config.MODEL_PATH, exist_ok=True)
            self.model_trainer.save_model(os.path.join(config.MODEL_PATH, "best_model.pkl"))
            
            self.logger.info("=" * 50)
            self.logger.info("Pipeline completed successfully!")
            self.logger.info("=" * 50)
            
            return self.model_trainer.model
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            raise
    
    def predict_Job_Ttl(self, Job_Desc: str) -> dict:
        """Predict job category for a given job description"""
        try:
            # Load preprocessors and model if not already loaded
            if self.preprocessor.vectorizer is None:
                self.preprocessor.load_preprocessors()
            
            if self.model_trainer.model is None:
                self.model_trainer.load_model(os.path.join(config.MODEL_PATH, "best_model.pkl"))
            
            # Preprocess the input
            cleaned_description = self.preprocessor.clean_text(Job_Desc)
            vectorized_description = self.preprocessor.vectorizer.transform([cleaned_description])
            
            # Make prediction
            prediction = self.model_trainer.predict(vectorized_description)[0]
            probabilities = self.model_trainer.predict_proba(vectorized_description)[0]
            
            # Convert back to category name
            category = self.preprocessor.label_encoder.inverse_transform([prediction])[0]
            
            # Get top 3 predictions with probabilities
            top_indices = probabilities.argsort()[-3:][::-1]
            top_predictions = []
            
            for idx in top_indices:
                cat = self.preprocessor.label_encoder.inverse_transform([idx])[0]
                prob = probabilities[idx]
                top_predictions.append({
                    'category': cat,
                    'probability': float(prob)
                })
            
            return {
                'predicted_category': category,
                'confidence': float(probabilities[prediction]),
                'top_predictions': top_predictions
            }
            
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            return {'error': str(e)}



class ModelTrainer:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.model = None
        self.model_name = None

        # Initialize MLflow
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)

        try:
            experiment = mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT_NAME)
            if experiment is None:
                mlflow.create_experiment(config.MLFLOW_EXPERIMENT_NAME)
            mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
        except Exception as e:
            self.logger.warning(f"MLflow setup warning: {e}")

    def get_models(self) -> Dict[str, Any]:
        return {
            'logistic_regression': LogisticRegression(
                max_iter=1000,
                random_state=config.RANDOM_STATE,
                class_weight='balanced'
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                random_state=config.RANDOM_STATE,
                class_weight='balanced'
            ),
            'naive_bayes': MultinomialNB(alpha=1.0),
            'svm': SVC(
                kernel='linear',
                random_state=config.RANDOM_STATE,
                class_weight='balanced',
                probability=True
            )
        }

    def evaluate_model(self, model, X_test, y_test, label_encoder) -> Dict[str, float]:
        y_pred = model.predict(X_test)
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted')
        }

        class_names = label_encoder.classes_
        class_report = classification_report(
            y_test, y_pred,
            target_names=class_names,
            output_dict=True
        )

        return metrics, class_report

    def train_single_model(self, model_name: str, model, X_train, y_train,
                           X_test, y_test, label_encoder) -> Tuple[Any, Dict]:
        self.logger.info(f"Training {model_name}")

        with mlflow.start_run(run_name=model_name) as run:
            model.fit(X_train, y_train)

            metrics, class_report = self.evaluate_model(model, X_test, y_test, label_encoder)

            mlflow.log_params(model.get_params())

            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)

            # ✅ SANITIZED metric names here:
            for class_name in label_encoder.classes_:
                if class_name in class_report:
                    sanitized_name = sanitize_mlflow_name(class_name)
                    try:
                        mlflow.log_metric(f"{sanitized_name}_precision", class_report[class_name]['precision'])
                        mlflow.log_metric(f"{sanitized_name}_recall", class_report[class_name]['recall'])
                        mlflow.log_metric(f"{sanitized_name}_f1_score", class_report[class_name]['f1-score'])
                    except Exception as e:
                        self.logger.warning(f"Could not log metric for class '{class_name}': {e}")

            mlflow.sklearn.log_model(
                model,
                "model",
                registered_model_name=f"job_classifier_{model_name}"
            )

            with open("classification_report.json", "w") as f:
                json.dump(class_report, f, indent=2)
            mlflow.log_artifact("classification_report.json")
            os.remove("classification_report.json")

            self.logger.info(f"{model_name} - Accuracy: {metrics['accuracy']:.4f}")
            return model, metrics

    def train_all_models(self, X_train, y_train, X_test, y_test, label_encoder) -> Dict:
        self.logger.info("Training multiple models for comparison")
        models = self.get_models()
        results = {}

        for model_name, model in models.items():
            try:
                trained_model, metrics = self.train_single_model(
                    model_name, model, X_train, y_train, X_test, y_test, label_encoder
                )
                results[model_name] = {
                    'model': trained_model,
                    'metrics': metrics
                }
            except Exception as e:
                self.logger.error(f"Error training {model_name}: {e}")
                continue

        if results:
            best_model_name = max(results.keys(), key=lambda x: results[x]['metrics']['accuracy'])
            self.model = results[best_model_name]['model']
            self.model_name = best_model_name
            self.logger.info(f"Best model: {best_model_name} with accuracy: {results[best_model_name]['metrics']['accuracy']:.4f}")

        return results

    def save_model(self, model_path: str = "best_model.pkl"):
        if self.model is None:
            self.logger.error("No model to save")
            return

        try:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            with open(model_path, 'wb') as f:
                pickle.dump(self.model, f)
            self.logger.info(f"Model saved to {model_path}")
        except Exception as e:
            self.logger.error(f"Error saving model: {e}")

    def load_model(self, model_path: str = "best_model.pkl"):
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            self.logger.info(f"Model loaded from {model_path}")
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")

    def predict(self, X) -> np.ndarray:
        if self.model is None:
            raise ValueError("No model loaded")
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        if self.model is None:
            raise ValueError("No model loaded")
        return self.model.predict_proba(X)
