import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
import argparse
import os
from tqdm import tqdm

def batch_predict(input_file, output_file, model_path, batch_size=16):
    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    print(f"Reading input file {input_file}...")
    df = pd.read_csv(input_file)
    
    if 'text' not in df.columns:
        raise ValueError("Input CSV must contain a 'text' column.")
    
    texts = df['text'].tolist()
    all_sentiments = []
    all_confidences = []
    
    print(f"Starting batch prediction (batch size: {batch_size})...")
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i+batch_size]
        
        inputs = tokenizer(
            batch_texts, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=512
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)
            confidences, predicted_classes = torch.max(probs, dim=-1)
            
        for conf, pred_class in zip(confidences, predicted_classes):
            sentiment = "positive" if pred_class.item() == 1 else "negative"
            all_sentiments.append(sentiment)
            all_confidences.append(float(conf.item()))
        
    df['predicted_sentiment'] = all_sentiments
    df['confidence'] = all_confidences
    
    print(f"Saving results to {output_file}...")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    print("Batch prediction complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch prediction script for sentiment analysis.")
    parser.add_argument("--input-file", type=str, required=True, help="Path to input CSV file")
    parser.add_argument("--output-file", type=str, required=True, help="Path to output CSV file")
    parser.add_argument("--model-path", type=str, default="model_output", help="Path to model artifacts")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for prediction")
    
    args = parser.parse_args()
    batch_predict(args.input_file, args.output_file, args.model_path, args.batch_size)
