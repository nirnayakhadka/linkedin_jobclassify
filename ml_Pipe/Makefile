.PHONY: help install test run api clean

help:
	@echo "Available commands:"
	@echo "  install     - Setup environment and install dependencies"
	@echo "  run         - Run the training pipeline"
	@echo "  api         - Start the API server"
	@echo "  test        - Run tests"
	@echo "  clean       - Clean temporary files"

install:
	python3 -m venv venv
	./venv/bin/pip install --upgrade pip
	./venv/bin/pip install -r requirements.txt
	./venv/bin/python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt')"

run:
	./venv/bin/python main.py

api:
	./venv/bin/python api.py

test:
	./venv/bin/python -m pytest tests/ -v

clean:
	rm -rf __pycache__/ .pytest_cache/ *.pyc
	rm -rf logs/*.log


# 1. Setup environment
make install

# 2. Train the model (make sure your CSV file is in the data/ folder)
make run

# 3. Start API server
make api

# 4. Test the API (in another terminal)
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"Job_Desc": "Python developer with machine learning experience"}'