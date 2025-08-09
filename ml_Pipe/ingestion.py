import pandas as pd
import logging
import numpy as np
from typing import Optional
import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import create_engine, text
from config import config
import redis
import json
import hashlib

class DataIngestion:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.redis_client = self._setup_redis()
        self.db_engine = self._setup_database()
    
    def _setup_redis(self) -> Optional[redis.Redis]:
        """Setup Redis connection for caching"""
        try:
            client = redis.Redis(
                host=config.REDIS_HOST,
                port=config.REDIS_PORT,
                db=config.REDIS_DB,
                decode_responses=True
            )
            client.ping()
            self.logger.info("Redis connection established")
            return client
        except Exception as e:
            self.logger.warning(f"Redis connection failed: {e}")
            return None
    
    def _setup_database(self):
        """Setup MySQL database connection"""
        try:
            connection_string = (
                f"mysql+mysqlconnector://{config.MYSQL_USER}:{config.MYSQL_PASSWORD}"
                f"@{config.MYSQL_HOST}:{config.MYSQL_PORT}/{config.MYSQL_DATABASE}"
            )
            engine = create_engine(connection_string)
            
            # Test connection
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            
            self.logger.info("Database connection established")
            return engine
        except Exception as e:
            self.logger.warning(f"Database connection failed: {e}")
            return None
    
    def _get_cache_key(self, file_path: str) -> str:
        """Generate cache key based on file path and modification time"""
        try:
            import os
            mtime = os.path.getmtime(file_path)
            return hashlib.md5(f"{file_path}_{mtime}".encode()).hexdigest()
        except:
            return hashlib.md5(file_path.encode()).hexdigest()
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load data with caching support"""
        self.logger.info(f"Loading data from {file_path}")
        
        # Try to load from cache first
        if self.redis_client:
            cache_key = self._get_cache_key(file_path)
            cached_data = self.redis_client.get(f"data_{cache_key}")
            
            if cached_data:
                self.logger.info("Loading data from Redis cache")
                data_dict = json.loads(cached_data)
                return pd.DataFrame(data_dict)
        
        # Load from file
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith('.parquet'):
                df = pd.read_parquet(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_path}")
            
            self.logger.info(f"Loaded {len(df)} records from {file_path}")
            
            # Cache the data
            if self.redis_client:
                cache_key = self._get_cache_key(file_path)
                self.redis_client.setex(
                    f"data_{cache_key}", 
                    3600,  # 1 hour expiry
                    json.dumps(df.to_dict())
                )
                self.logger.info("Data cached in Redis")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading data: {e}")
            raise
    
    def save_to_database(self, df: pd.DataFrame, table_name: str):
        """Save DataFrame to MySQL database"""
        if self.db_engine is None:
            self.logger.warning("Database not available, skipping save")
            return
        
        try:
            # Use a new connection for each operation to avoid transaction issues
            with self.db_engine.connect() as conn:
                df.to_sql(table_name, conn, if_exists='replace', index=False)
            self.logger.info(f"Data saved to database table: {table_name}")
        except Exception as e:
            self.logger.error(f"Error saving to database: {e}")
            # Try to recreate the connection
            try:
                self.db_engine = self._setup_database()
            except:
                self.logger.warning("Could not recreate database connection")
    
    def load_from_database(self, table_name: str) -> Optional[pd.DataFrame]:
        """Load data from MySQL database"""
        if self.db_engine is None:
            self.logger.warning("Database not available")
            return None
        
        try:
            with self.db_engine.connect() as conn:
                df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
            self.logger.info(f"Loaded {len(df)} records from database table: {table_name}")
            return df
        except Exception as e:
            self.logger.error(f"Error loading from database: {e}")
            return None