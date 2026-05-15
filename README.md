# BERT Sentiment Analysis System

This project implements a complete sentiment analysis pipeline using a fine-tuned BERT model (specifically DistilBERT for efficiency). It includes data preprocessing, model fine-tuning, a REST API, and a web interface, all containerized with Docker.

## Project Structure

```
├── data/
│   ├── raw/         # Initial dataset
│   └── processed/   # Cleaned and split CSV files
├── model_output/    # Fine-tuned model artifacts (tokenizer, weights, config)
├── results/         # Evaluation metrics and prediction summaries
├── scripts/         # Pipeline scripts
│   ├── preprocess.py   # Data cleaning and splitting
│   ├── train.py        # Model fine-tuning and evaluation
│   └── batch_predict.py # Batch processing of CSV files
├── src/             # Application source code
│   ├── api.py       # FastAPI backend
│   └── ui.py        # Streamlit frontend
├── Dockerfile.api   # Docker configuration for the API
├── Dockerfile.ui    # Docker configuration for the UI
├── docker-compose.yml # Orchestration for both services
├── requirements.txt # Python dependencies
└── .env.example     # Environment variable template
```

## Setup and Installation

### 1. Prerequisites
- Python 3.9+
- Docker and Docker Compose
- (Optional) CUDA-enabled GPU for faster training

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Data Preprocessing
Run the preprocessing script to download and clean the IMDB dataset:
```bash
python scripts/preprocess.py
```
This will create `train.csv` and `test.csv` in `data/processed/`.

### 4. Model Fine-Tuning
Fine-tune the DistilBERT model on the processed data:
```bash
python scripts/train.py
```
This script will:
- Fine-tune the model.
- Save metrics to `results/metrics.json`.
- Save a run summary to `results/run_summary.json`.
- Save the final model artifacts to `model_output/`.

### 5. Deployment with Docker
Once the model artifacts are generated in `model_output/`, you can launch the system using Docker Compose:
```bash
docker-compose up --build
```
The API will be available at `http://localhost:8000` and the UI at `http://localhost:8501`.

## API Usage

### Health Check
**GET** `/health`
Returns the status of the API.
```json
{
  "status": "ok"
}
```

### Prediction
**POST** `/predict`
Analyzes the sentiment of the provided text.
**Request Body:**
```json
{
  "text": "This movie was absolutely fantastic!"
}
```
**Response:**
```json
{
  "sentiment": "positive",
  "confidence": 0.998
}
```

## Batch Prediction
To process a CSV file of texts:
```bash
python scripts/batch_predict.py --input-file path/to/input.csv --output-file results/predictions.csv
```
The input CSV must have a `text` column.

## Design Decisions
- **Model:** Used `distilbert-base-uncased` instead of the full BERT model. DistilBERT is smaller, faster, and retains about 97% of BERT's performance, making it ideal for deployment.
- **Frameworks:** 
  - **FastAPI:** Chosen for its performance and automatic documentation (Swagger UI).
  - **Streamlit:** Used for the UI due to its rapid development capabilities and focus on data applications.
- **Containerization:** Separate Dockerfiles for API and UI to allow independent scaling and cleaner dependency management.
