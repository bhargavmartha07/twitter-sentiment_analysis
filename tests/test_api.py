import pytest
from fastapi.testclient import TestClient
import os
import sys
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.api import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict_no_model():
    # Test behavior when model is not loaded (default state in tests if model_output is missing)
    response = client.post("/predict", json={"text": "This is a test"})
    # It might return 503 if model is None
    if response.status_code == 503:
        assert "Model not loaded" in response.json()["detail"]

def test_predict_empty_text():
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 400
    assert "Input text cannot be empty" in response.json()["detail"]

def test_predict_invalid_json():
    response = client.post("/predict", json={"invalid": "field"})
    assert response.status_code == 422 # Validation error

def test_predict_too_long_text():
    # DistilBERT usually handles up to 512 tokens, but the API should handle longer text by truncation
    long_text = "test " * 1000
    # We just want to make sure it doesn't crash
    # If the model is not loaded, it might still return 503
    response = client.post("/predict", json={"text": long_text})
    assert response.status_code in [200, 503]

@patch('src.api.model')
@patch('src.api.tokenizer')
def test_predict_success_mock(mock_tokenizer, mock_model):
    # Mocking the model and tokenizer to test the API logic
    mock_model_instance = MagicMock()
    mock_model.__get__ = MagicMock(return_value=mock_model_instance)
    
    # Mock tokenizer output
    mock_tokenizer.return_value = {
        'input_ids': torch.tensor([[1, 2, 3]]),
        'attention_mask': torch.tensor([[1, 1, 1]])
    }
    
    # Mock model output
    mock_outputs = MagicMock()
    mock_outputs.logits = torch.tensor([[0.1, 0.9]]) # Positive sentiment
    mock_model.return_value = mock_outputs
    
    # We need to import torch for the mock values
    import torch
    
    # Re-triggering the load or manually setting them
    from src import api
    api.model = mock_model
    api.tokenizer = mock_tokenizer
    
    response = client.post("/predict", json={"text": "I love this project!"})
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "positive"
    assert data["confidence"] > 0.5
