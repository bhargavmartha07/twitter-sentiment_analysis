import os
import pandas as pd
from datasets import load_dataset
import re
import string

def clean_text(text):
    # Convert to lowercase
    text = text.lower()
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove special characters and punctuation
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_data():
    print("Loading IMDB dataset...")
    dataset = load_dataset("imdb")
    
    train_df = pd.DataFrame(dataset['train'])
    test_df = pd.DataFrame(dataset['test'])
    
    print("Cleaning text...")
    train_df['text'] = train_df['text'].apply(clean_text)
    test_df['text'] = test_df['text'].apply(clean_text)
    
    # Ensure directories exist
    os.makedirs('data/processed', exist_ok=True)
    
    print("Saving processed data...")
    train_df.to_csv('data/processed/train.csv', index=False)
    test_df.to_csv('data/processed/test.csv', index=False)
    
    print(f"Preprocessing complete. Train shape: {train_df.shape}, Test shape: {test_df.shape}")

if __name__ == "__main__":
    preprocess_data()
