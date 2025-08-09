FROM apache/airflow:2.8.1-python3.9

# Switch to root to install system dependencies
USER root

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Switch back to airflow user
USER airflow

# Set working directory
WORKDIR /opt/airflow

# Copy requirements first for better caching
COPY requirements.txt /requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /requirements.txt

# Download NLTK data
RUN python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt')"

# Copy the entire project
COPY . /opt/airflow/ml_pipeline/

# Create necessary directories
RUN mkdir -p logs models

# Set environment variables
ENV PYTHONPATH="${PYTHONPATH}:/opt/airflow/ml_pipeline"
ENV AIRFLOW_HOME=/opt/airflow

# Expose ports
EXPOSE 5000
EXPOSE 8080

# Default command (can be overridden in docker-compose)
CMD ["python", "/opt/airflow/ml_pipeline/main.py"]