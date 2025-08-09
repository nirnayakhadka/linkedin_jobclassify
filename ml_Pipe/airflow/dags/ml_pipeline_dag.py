from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import os
import sys

# Default arguments for the DAG
default_args = {
    'owner': 'ml-team',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# Define the DAG
dag = DAG(
    'ml_pipeline_dag',
    default_args=default_args,
    description='ML Pipeline with Fixed Paths',
    schedule_interval=timedelta(days=1),
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=['ml', 'training'],
)

def data_ingestion(**context):
    """Data ingestion task"""
    try:
        print("🔄 Starting data ingestion...")
        
        # Create data directory in your project folder
        data_dir = os.path.expanduser('~/Desktop/ml_Pipe/data')
        os.makedirs(data_dir, exist_ok=True)
        
        # Generate sample data
        np.random.seed(42)
        n_samples = 1000
        X = np.random.randn(n_samples, 4)
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        
        df = pd.DataFrame(X, columns=['feature_1', 'feature_2', 'feature_3', 'feature_4'])
        df['target'] = y
        
        # Save data
        data_path = os.path.join(data_dir, 'processed_data.csv')
        df.to_csv(data_path, index=False)
        
        print(f"✅ Data ingestion completed. Saved {n_samples} samples to {data_path}")
        return data_path
    except Exception as e:
        print(f"❌ Data ingestion failed: {str(e)}")
        raise

def data_preprocessing(**context):
    """Data preprocessing task"""
    try:
        print("🔄 Starting data preprocessing...")
        
        # Load data
        data_dir = os.path.expanduser('~/Desktop/ml_Pipe/data')
        data_path = os.path.join(data_dir, 'processed_data.csv')
        df = pd.read_csv(data_path)
        
        # Preprocessing steps
        X = df.drop('target', axis=1)
        y = df['target']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Save preprocessed data
        train_path = os.path.join(data_dir, 'train_data.csv')
        test_path = os.path.join(data_dir, 'test_data.csv')
        
        train_df = pd.concat([X_train, y_train], axis=1)
        test_df = pd.concat([X_test, y_test], axis=1)
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        print(f"✅ Data preprocessing completed")
        print(f"   Train size: {len(X_train)}")
        print(f"   Test size: {len(X_test)}")
        return {"train_path": train_path, "test_path": test_path}
    except Exception as e:
        print(f"❌ Data preprocessing failed: {str(e)}")
        raise

def model_training(**context):
    """Model training task"""
    try:
        print("🔄 Starting model training...")
        
        # Create models directory
        models_dir = os.path.expanduser('~/Desktop/ml_Pipe/models')
        os.makedirs(models_dir, exist_ok=True)
        
        # Load training data
        data_dir = os.path.expanduser('~/Desktop/ml_Pipe/data')
        train_path = os.path.join(data_dir, 'train_data.csv')
        train_df = pd.read_csv(train_path)
        
        X_train = train_df.drop('target', axis=1)
        y_train = train_df['target']
        
        # Train model
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        # Save model (using joblib for sklearn models)
        import joblib
        model_path = os.path.join(models_dir, 'trained_model.pkl')
        joblib.dump(model, model_path)
        
        print("✅ Model training completed")
        print(f"   Model saved to: {model_path}")
        return model_path
    except Exception as e:
        print(f"❌ Model training failed: {str(e)}")
        raise

def model_evaluation(**context):
    """Model evaluation task"""
    try:
        print("🔄 Starting model evaluation...")
        
        # Load test data
        data_dir = os.path.expanduser('~/Desktop/ml_Pipe/data')
        test_path = os.path.join(data_dir, 'test_data.csv')
        test_df = pd.read_csv(test_path)
        
        X_test = test_df.drop('target', axis=1)
        y_test = test_df['target']
        
        # Load model
        import joblib
        models_dir = os.path.expanduser('~/Desktop/ml_Pipe/models')
        model_path = os.path.join(models_dir, 'trained_model.pkl')
        model = joblib.load(model_path)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        # Save evaluation results
        eval_path = os.path.join(models_dir, 'evaluation_results.txt')
        with open(eval_path, 'w') as f:
            f.write(f"Accuracy: {accuracy}\n")
            f.write(f"Classification Report:\n{report}")
        
        print(f"✅ Model evaluation completed")
        print(f"   Accuracy: {accuracy:.4f}")
        print(f"   Results saved to: {eval_path}")
        return accuracy
    except Exception as e:
        print(f"❌ Model evaluation failed: {str(e)}")
        raise

def model_deployment(**context):
    """Model deployment task"""
    try:
        print("🔄 Starting model deployment...")
        
        # Get model accuracy from previous task
        ti = context['ti']
        accuracy = ti.xcom_pull(task_ids='model_evaluation')
        
        # Deploy model if accuracy is above threshold
        threshold = 0.7
        
        if accuracy > threshold:
            print(f"✅ Model deployed successfully with accuracy: {accuracy:.4f}")
            return "deployed"
        else:
            print(f"⚠️  Model not deployed. Accuracy {accuracy:.4f} below threshold {threshold}")
            return "not_deployed"
    except Exception as e:
        print(f"❌ Model deployment failed: {str(e)}")
        raise

# Define tasks
ingestion_task = PythonOperator(
    task_id='data_ingestion',
    python_callable=data_ingestion,
    dag=dag,
)

preprocessing_task = PythonOperator(
    task_id='data_preprocessing',
    python_callable=data_preprocessing,
    dag=dag,
)

training_task = PythonOperator(
    task_id='model_training',
    python_callable=model_training,
    dag=dag,
)

evaluation_task = PythonOperator(
    task_id='model_evaluation',
    python_callable=model_evaluation,
    dag=dag,
)

deployment_task = PythonOperator(
    task_id='model_deployment',
    python_callable=model_deployment,
    dag=dag,
)

# Define task dependencies
ingestion_task >> preprocessing_task >> training_task >> evaluation_task >> deployment_task