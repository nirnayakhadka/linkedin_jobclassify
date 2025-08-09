import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    """Configuration class for the Job Classification Pipeline"""
    
    # Project paths
    BASE_DIR = Path(__file__).parent.absolute()
    DATA_DIR = BASE_DIR / "data"
    MODEL_DIR = BASE_DIR / "models"
    LOG_DIR = BASE_DIR / "logs"
    MLRUNS_DIR = BASE_DIR / "mlruns"
    
    # Data configuration
    DATA_PATH = os.getenv('DATA_PATH', str(DATA_DIR / '/home/nirnaya/Desktop/ml_Pipe/data/LinkedInJobs_MLDataset.csv'))
    MODEL_PATH = os.getenv('MODEL_PATH', str(MODEL_DIR))
    
    # Database configuration (MySQL)
    MYSQL_HOST = os.getenv('MYSQL_HOST', 'localhost')
    MYSQL_PORT = int(os.getenv('MYSQL_PORT', 3306))
    MYSQL_USER = os.getenv('MYSQL_USER', 'root')
    MYSQL_PASSWORD = os.getenv('MYSQL_PASSWORD', '')
    MYSQL_DATABASE = os.getenv('MYSQL_DATABASE', 'job_classification')
    
    # Redis configuration
    REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
    REDIS_PORT = int(os.getenv('REDIS_PORT', 6379))
    REDIS_DB = int(os.getenv('REDIS_DB', 0))
    
    # Machine Learning Configuration
    TEST_SIZE = float(os.getenv('TEST_SIZE', 0.2))
    RANDOM_STATE = int(os.getenv('RANDOM_STATE', 42))
    MAX_FEATURES = int(os.getenv('MAX_FEATURES', 5000))
    MIN_SAMPLES_PER_CLASS = int(os.getenv('MIN_SAMPLES_PER_CLASS', 5))
    
    # Text Processing
    STOP_WORDS = 'english'
    MAX_DF = float(os.getenv('MAX_DF', 0.95))
    MIN_DF = int(os.getenv('MIN_DF', 2))
    
    # Model Configuration
    MODEL_PARAMS = {
        'logistic_regression': {
            'C': 1.0,
            'max_iter': 1000,
            'random_state': RANDOM_STATE
        },
        'random_forest': {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': RANDOM_STATE
        },
        'svm': {
            'C': 1.0,
            'kernel': 'linear',
            'random_state': RANDOM_STATE
        }
    }
    
    # API Configuration
    API_HOST = os.getenv('API_HOST', '0.0.0.0')
    API_PORT = int(os.getenv('API_PORT', 8000))
    
    # MLflow Configuration
    MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', f'file://{MLRUNS_DIR}')
    MLFLOW_EXPERIMENT_NAME = os.getenv('MLFLOW_EXPERIMENT_NAME', 'job_classification')
    
    # Logging Configuration
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO').upper()
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Debug mode
    DEBUG = os.getenv('DEBUG', '0').lower() in ('1', 'true', 'yes', 'on')
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories if they don't exist"""
        directories = [cls.DATA_DIR, cls.MODEL_DIR, cls.LOG_DIR, cls.MLRUNS_DIR]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def validate_config(cls):
        """Validate configuration settings"""
        errors = []
        
        # Check if data file exists
        if not os.path.exists(cls.DATA_PATH):
            errors.append(f"Data file not found: {cls.DATA_PATH}")
        
        # Validate test size
        if not 0 < cls.TEST_SIZE < 1:
            errors.append(f"TEST_SIZE must be between 0 and 1, got: {cls.TEST_SIZE}")
        
        # Validate max features
        if cls.MAX_FEATURES <= 0:
            errors.append(f"MAX_FEATURES must be positive, got: {cls.MAX_FEATURES}")
        
        if errors:
            raise ValueError("Configuration errors:\n" + "\n".join(f"- {error}" for error in errors))
    
    @classmethod
    def get_database_url(cls):
        """Get database connection URL"""
        return (
            f"mysql+mysqlconnector://{cls.MYSQL_USER}:{cls.MYSQL_PASSWORD}"
            f"@{cls.MYSQL_HOST}:{cls.MYSQL_PORT}/{cls.MYSQL_DATABASE}"
        )
    
    @classmethod
    def print_config(cls):
        """Print current configuration (excluding sensitive data)"""
        print("=" * 50)
        print("CONFIGURATION")
        print("=" * 50)
        print(f"Data Path: {cls.DATA_PATH}")
        print(f"Model Path: {cls.MODEL_PATH}")
        print(f"Test Size: {cls.TEST_SIZE}")
        print(f"Random State: {cls.RANDOM_STATE}")
        print(f"Max Features: {cls.MAX_FEATURES}")
        print(f"Log Level: {cls.LOG_LEVEL}")
        print(f"Debug Mode: {cls.DEBUG}")
        print("=" * 50)

# Create global config instance
config = Config()

# Create directories on import
config.create_directories()

# Convenience function to validate config
def validate_config():
    """Validate the current configuration"""
    try:
        config.validate_config()
        return True
    except ValueError as e:
        print("Configuration validation failed:")
        print(e)
        return False
    
airflow_home = os.getenv("AIRFLOW_HOME")
print(airflow_home)

load_dotenv()  # Loads from .env file automatically

airflow_home = os.getenv("AIRFLOW_HOME")
