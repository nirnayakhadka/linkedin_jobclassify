import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import logging
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import pickle
import os
from typing import Tuple, Any, Dict
from datetime import datetime
from config import config
import contractions
from textblob import TextBlob

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)


class AdvancedDataPreprocessor:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.vectorizer: TfidfVectorizer | None = None
        self.label_encoder: LabelEncoder | None = None
        self.lemmatizer = WordNetLemmatizer()
        
        # Enhanced preprocessing components
        self.vectorizer_backup: TfidfVectorizer | None = None
        self.count_vectorizer: CountVectorizer | None = None

        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            self.logger.warning("NLTK stopwords not found. Proceeding with an empty set.")
            self.stop_words = set()

    def advanced_clean_text(self, text: str) -> str:
        """Enhanced text cleaning with better preprocessing."""
        if pd.isna(text):
            return ""

        text = str(text)
        
        # Expand contractions
        try:
            text = contractions.fix(text)
        except:
            pass
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove numbers but keep important ones (like years, versions)
        text = re.sub(r'\b\d{1,2}\b', '', text)
        
        # Remove special characters but keep some meaningful ones
        text = re.sub(r'[^\w\s\+\#\-\.]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenization and advanced processing
        try:
            tokens = word_tokenize(text)
            
            # Remove stopwords and short words
            tokens = [
                self.lemmatizer.lemmatize(word)
                for word in tokens
                if word not in self.stop_words 
                and len(word) > 2 
                and not word.isdigit()
            ]
            
            # Remove duplicates while preserving order
            seen = set()
            tokens = [x for x in tokens if not (x in seen or seen.add(x))]
            
            return ' '.join(tokens)
            
        except Exception as e:
            self.logger.error(f"Error in advanced text processing: {e}")
            return text

    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add engineered features to improve model performance."""
        df = df.copy()
        
        # Text length features
        df['job_desc_length'] = df['Job_Desc'].str.len()
        df['job_desc_word_count'] = df['Job_Desc'].str.split().str.len()
        
        # Title features
        df['job_title_length'] = df['Job_Ttl'].str.len()
        df['job_title_word_count'] = df['Job_Ttl'].str.split().str.len()
        
        # Keywords indicators
        tech_keywords = ['python', 'java', 'sql', 'machine learning', 'data', 'analytics', 'software', 'development']
        for keyword in tech_keywords:
            df[f'has_{keyword.replace(" ", "_")}'] = df['Job_Desc'].str.lower().str.contains(keyword, na=False).astype(int)
        
        return df

    def validate_pickle_file(self, file_path: str) -> bool:
        """Validate if pickle file exists and is readable."""
        try:
            if not os.path.exists(file_path):
                self.logger.warning(f"File does not exist: {file_path}")
                return False
            
            if os.path.getsize(file_path) == 0:
                self.logger.warning(f"File is empty: {file_path}")
                return False
            
            # Try to load the pickle file
            with open(file_path, 'rb') as f:
                pickle.load(f)
            return True
            
        except Exception as e:
            self.logger.error(f"Pickle file validation failed for {file_path}: {e}")
            return False

    def smart_save_preprocessors(self, 
                                vectorizer_path: str = "vectorizer.pkl", 
                                encoder_path: str = "label_encoder.pkl",
                                backup_suffix: str = None) -> None:
        """Smart saving with backup functionality and validation."""
        try:
            # Generate backup suffix if not provided
            if backup_suffix is None:
                backup_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Check if files exist and create backups
            if os.path.exists(vectorizer_path) and self.validate_pickle_file(vectorizer_path):
                backup_vectorizer_path = f"vectorizer_backup_{backup_suffix}.pkl"
                os.rename(vectorizer_path, backup_vectorizer_path)
                self.logger.info(f"Existing vectorizer backed up to {backup_vectorizer_path}")
            
            if os.path.exists(encoder_path) and self.validate_pickle_file(encoder_path):
                backup_encoder_path = f"label_encoder_backup_{backup_suffix}.pkl"
                os.rename(encoder_path, backup_encoder_path)
                self.logger.info(f"Existing encoder backed up to {backup_encoder_path}")
            
            # Validate that we have preprocessors to save
            if self.vectorizer is None:
                raise ValueError("Vectorizer is None - cannot save")
            if self.label_encoder is None:
                raise ValueError("Label encoder is None - cannot save")
            
            # Save new preprocessors with proper error handling
            with open(vectorizer_path, 'wb') as f:
                pickle.dump(self.vectorizer, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            with open(encoder_path, 'wb') as f:
                pickle.dump(self.label_encoder, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            # Validate saved files
            if not self.validate_pickle_file(vectorizer_path):
                raise Exception("Failed to save vectorizer properly")
            if not self.validate_pickle_file(encoder_path):
                raise Exception("Failed to save label encoder properly")
                
            self.logger.info("New preprocessors saved and validated successfully.")
            
        except Exception as e:
            self.logger.error(f"Error in smart saving preprocessors: {e}")
            raise

    def load_preprocessors(self, vectorizer_path: str = "vectorizer.pkl", encoder_path: str = "label_encoder.pkl") -> bool:
        """Load vectorizer and label encoder from disk with proper error handling."""
        try:
            # Check if files exist and are valid
            if not self.validate_pickle_file(vectorizer_path):
                self.logger.error(f"Invalid or missing vectorizer file: {vectorizer_path}")
                return False
            
            if not self.validate_pickle_file(encoder_path):
                self.logger.error(f"Invalid or missing encoder file: {encoder_path}")
                return False
            
            # Load vectorizer
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            # Load label encoder
            with open(encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            # Validate loaded objects
            if self.vectorizer is None:
                raise ValueError("Loaded vectorizer is None")
            if self.label_encoder is None:
                raise ValueError("Loaded label encoder is None")
            
            # Check if vectorizer has required methods
            if not hasattr(self.vectorizer, 'transform'):
                raise ValueError("Loaded vectorizer doesn't have transform method")
            
            # Check if label encoder has required methods
            if not hasattr(self.label_encoder, 'inverse_transform'):
                raise ValueError("Loaded label encoder doesn't have inverse_transform method")
            
            self.logger.info("Preprocessors loaded and validated successfully.")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading preprocessors: {e}")
            self.vectorizer = None
            self.label_encoder = None
            return False

    def create_default_preprocessors(self):
        """Create default preprocessors when loading fails."""
        try:
            self.logger.info("Creating default preprocessors...")
            
            # Create default vectorizer
            self.vectorizer = TfidfVectorizer(
                max_features=config.MAX_FEATURES if hasattr(config, 'MAX_FEATURES') else 5000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
                use_idf=True,
                smooth_idf=True
            )
            
            # Create default label encoder
            self.label_encoder = LabelEncoder()
            
            self.logger.info("Default preprocessors created successfully.")
            return True
            
        except Exception as e:
            self.logger.error(f"Error creating default preprocessors: {e}")
            return False

    def ensure_preprocessors_available(self, vectorizer_path: str = "vectorizer.pkl", encoder_path: str = "label_encoder.pkl") -> bool:
        """Ensure preprocessors are available, load from file or create defaults."""
        # Try to load existing preprocessors
        if self.load_preprocessors(vectorizer_path, encoder_path):
            return True
        
        # If loading fails, create defaults
        self.logger.warning("Failed to load preprocessors, creating defaults...")
        return self.create_default_preprocessors()

    def preprocess_data(self, df: pd.DataFrame) -> Tuple[Any, Any, Any, Any, TfidfVectorizer, LabelEncoder]:
        """Enhanced preprocessing with feature engineering."""
        self.logger.info("Starting advanced data preprocessing")
        df = df.copy()

        # Feature engineering
        df = self.feature_engineering(df)

        # Drop rows with missing values
        df.dropna(subset=['Job_Desc', 'Job_Ttl'], inplace=True)

        # Advanced text cleaning
        df['Job_Desc_Clean'] = df['Job_Desc'].apply(self.advanced_clean_text)
        df = df[df['Job_Desc_Clean'].str.len() > 10]  # Increased minimum length

        # Remove duplicates based on cleaned text
        df.drop_duplicates(subset=['Job_Desc_Clean'], inplace=True)

        # Enhanced class filtering
        test_size = getattr(config, 'TEST_SIZE', 0.2)
        min_samples = max(3, int(2 / test_size) + 1)
        class_counts = df['Job_Ttl'].value_counts()
        valid_classes = class_counts[class_counts >= min_samples].index

        self.logger.info(f"Classes before filtering: {len(class_counts)}")
        self.logger.info(f"Classes after filtering: {len(valid_classes)}")

        df = df[df['Job_Ttl'].isin(valid_classes)]

        if df.empty:
            raise ValueError("No data left after class filtering. Adjust sample threshold.")

        # Encode labels
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(df['Job_Ttl'])
        X = df['Job_Desc_Clean']

        # Enhanced vectorization with multiple approaches
        max_features = getattr(config, 'MAX_FEATURES', 5000)
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 3),  # Include trigrams
            min_df=3,
            max_df=0.90,
            sublinear_tf=True,  # Apply sublinear scaling
            use_idf=True,
            smooth_idf=True
        )
        
        X_vect = self.vectorizer.fit_transform(X)

        # Train-test split with stratification
        _, class_counts = np.unique(y, return_counts=True)
        stratify = y if all(count >= 2 for count in class_counts) else None

        random_state = getattr(config, 'RANDOM_STATE', 42)
        X_train, X_test, y_train, y_test = train_test_split(
            X_vect, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify
        )

        self.logger.info(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}, Features: {X_train.shape[1]}")

        return X_train, X_test, y_train, y_test, self.vectorizer, self.label_encoder

    def get_best_model_algorithms(self) -> Dict[str, Any]:
        """Return dictionary of best algorithms for job classification."""
        random_state = getattr(config, 'RANDOM_STATE', 42)
        
        algorithms = {
            'logistic_regression': LogisticRegression(
                max_iter=1000,
                C=1.0,
                solver='liblinear',
                random_state=random_state
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1
            ),
            'svm': SVC(
                C=1.0,
                kernel='linear',
                probability=True,
                random_state=random_state
            ),
            'naive_bayes': MultinomialNB(alpha=0.1),
            'ensemble_voting': None  # Will be created after individual models
        }
        return algorithms

    def train_and_evaluate_models(self, X_train, X_test, y_train, y_test) -> Dict[str, Dict]:
        """Train multiple models and return their performance."""
        algorithms = self.get_best_model_algorithms()
        results = {}
        trained_models = {}
        
        self.logger.info("Training multiple algorithms...")
        
        for name, model in algorithms.items():
            if name == 'ensemble_voting':
                continue
                
            try:
                self.logger.info(f"Training {name}...")
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                accuracy = accuracy_score(y_test, y_pred)
                report = classification_report(y_test, y_pred, output_dict=True)
                
                results[name] = {
                    'accuracy': accuracy,
                    'classification_report': report,
                    'model': model
                }
                trained_models[name] = model
                
                self.logger.info(f"{name} accuracy: {accuracy:.4f}")
                
            except Exception as e:
                self.logger.error(f"Error training {name}: {e}")
        
        # Create ensemble voting classifier with best models
        try:
            from sklearn.ensemble import VotingClassifier
            
            # Select top 3 models for ensemble
            top_models = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)[:3]
            estimators = [(name, results[name]['model']) for name, _ in top_models]
            
            if len(estimators) >= 2:
                ensemble = VotingClassifier(estimators=estimators, voting='soft')
                ensemble.fit(X_train, y_train)
                y_pred = ensemble.predict(X_test)
                
                accuracy = accuracy_score(y_test, y_pred)
                report = classification_report(y_test, y_pred, output_dict=True)
                
                results['ensemble_voting'] = {
                    'accuracy': accuracy,
                    'classification_report': report,
                    'model': ensemble
                }
                
                self.logger.info(f"Ensemble voting accuracy: {accuracy:.4f}")
                
        except Exception as e:
            self.logger.error(f"Error creating ensemble: {e}")
        
        return results

    def cross_validate_model(self, X, y, model, cv_folds=5):
        """Perform cross-validation for more robust evaluation."""
        try:
            from sklearn.model_selection import cross_val_score
            
            cv_scores = cross_val_score(model, X, y, cv=cv_folds, scoring='accuracy')
            
            return {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'cv_scores': cv_scores.tolist()
            }
        except Exception as e:
            self.logger.error(f"Error in cross-validation: {e}")
            return None

    def predict_single(self, job_description: str) -> str:
        """Predict job category for a single job description."""
        try:
            # Ensure preprocessors are available
            if not self.ensure_preprocessors_available():
                raise ValueError("Failed to load or create preprocessors")
            
            # Clean the text
            cleaned_text = self.advanced_clean_text(job_description)
            
            if len(cleaned_text.strip()) == 0:
                raise ValueError("Job description is empty after cleaning")
            
            # Transform the text
            X_transformed = self.vectorizer.transform([cleaned_text])
            
            # This method needs a trained model to make predictions
            # You'll need to load the trained model here or pass it as parameter
            # For now, this is a placeholder
            raise NotImplementedError("This method requires a trained model to make predictions")
            
        except Exception as e:
            self.logger.error(f"Error in single prediction: {e}")
            raise


# Backward compatibility alias and wrapper class
class DataPreprocessor:
    """Backward compatibility wrapper for AdvancedDataPreprocessor."""
    
    def __init__(self):
        self.advanced_preprocessor = AdvancedDataPreprocessor()
        # Expose commonly used attributes
        self.vectorizer = None
        self.label_encoder = None
        self.logger = self.advanced_preprocessor.logger
    
    def clean_text(self, text: str) -> str:
        """Clean text using advanced cleaning method."""
        return self.advanced_preprocessor.advanced_clean_text(text)
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[Any, Any, Any, Any, TfidfVectorizer, LabelEncoder]:
        """Preprocess data using advanced preprocessing."""
        result = self.advanced_preprocessor.preprocess_data(df)
        # Update our attributes to match the advanced preprocessor
        self.vectorizer = self.advanced_preprocessor.vectorizer
        self.label_encoder = self.advanced_preprocessor.label_encoder
        return result
    
    def save_preprocessors(self, vectorizer_path: str = "vectorizer.pkl", encoder_path: str = "label_encoder.pkl"):
        """Save preprocessors using smart save method."""
        # Update the advanced preprocessor's attributes
        self.advanced_preprocessor.vectorizer = self.vectorizer
        self.advanced_preprocessor.label_encoder = self.label_encoder
        self.advanced_preprocessor.smart_save_preprocessors(vectorizer_path, encoder_path)
    
    def load_preprocessors(self, vectorizer_path: str = "vectorizer.pkl", encoder_path: str = "label_encoder.pkl") -> bool:
        """Load preprocessors using enhanced loading method."""
        success = self.advanced_preprocessor.ensure_preprocessors_available(vectorizer_path, encoder_path)
        if success:
            # Update our attributes
            self.vectorizer = self.advanced_preprocessor.vectorizer
            self.label_encoder = self.advanced_preprocessor.label_encoder
        return success
    
    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add engineered features."""
        return self.advanced_preprocessor.feature_engineering(df)


# Usage example and training pipeline
def run_complete_pipeline(df: pd.DataFrame):
    """Complete pipeline for data preprocessing and model training."""
    preprocessor = AdvancedDataPreprocessor()
    
    # Preprocess data
    X_train, X_test, y_train, y_test, vectorizer, label_encoder = preprocessor.preprocess_data(df)
    
    # Smart save preprocessors (with backup)
    preprocessor.smart_save_preprocessors()
    
    # Train and evaluate multiple models
    results = preprocessor.train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
    best_model = results[best_model_name]['model']
    best_accuracy = results[best_model_name]['accuracy']
    
    print(f"\nBest Model: {best_model_name}")
    print(f"Best Accuracy: {best_accuracy:.4f}")
    
    # Cross-validation for best model
    cv_results = preprocessor.cross_validate_model(
        X_train.toarray() if hasattr(X_train, 'toarray') else X_train, 
        y_train, 
        best_model
    )
    
    if cv_results:
        print(f"Cross-validation Mean: {cv_results['cv_mean']:.4f} (+/- {cv_results['cv_std']*2:.4f})")
    
    return best_model, vectorizer, label_encoder, results