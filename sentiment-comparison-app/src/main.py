import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from src.vader_bert import analyze_sentiment_vader, analyze_sentiment_bert
from src.bert_fine_tuning import fine_tune_bert
from src.distilbert_fine_tuning import fine_tune_distilbert
from src.distilbert_base import analyze_with_distilbert

def main():
    # Load dataset
    file_path = 'data/training.1600000.processed.noemoticon.csv'
    df = pd.read_csv(file_path, encoding='latin-1', names=['target', 'id', 'date', 'flag', 'user', 'text'])
    
    # Analyze sentiment using VADER
    print("Analisando sentimento com VADER...")
    vader_results = analyze_sentiment_vader(df['text'].tolist())
    
    # Analyze sentiment using BERT
    print("Analisando sentimento com BERT...")
    bert_results = analyze_sentiment_bert(df['text'].tolist())
    
    # Fine-tune BERT model
    print("Fine-tuning BERT model...")
    fine_tune_bert(df)
    
    # Fine-tune DistilBERT model
    print("Fine-tuning DistilBERT model...")
    fine_tune_distilbert(df)
    
    # Analyze sentiment using pre-trained DistilBERT
    print("Analyzing sentiment with pre-trained DistilBERT...")
    distilbert_results = analyze_with_distilbert(df['text'].tolist())
    
    # Combine and evaluate results
    # (This part can be expanded based on how you want to evaluate and compare results)
    print("Sentiment analysis completed.")

if __name__ == "__main__":
    main()