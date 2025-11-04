import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# Configurações
MAX_LENGTH = 128
BATCH_SIZE = 16
MODEL_NAME_BERT = 'bert-base-multilingual-uncased'
MODEL_NAME_DISTILBERT = 'distilbert-base-uncased-finetuned-sst-2-english'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_data(file_path):
    col_names = ['target', 'id', 'date', 'flag', 'user', 'text']
    df = pd.read_csv(file_path, encoding='latin-1', names=col_names)
    return df

def preprocess_text(text):
    if pd.isna(text):
        return ""
    return str(text).strip()

def analyze_sentiment_vader(texts):
    vader_analyzer = SentimentIntensityAnalyzer()
    results = []
    for text in tqdm(texts, desc="Analisando com VADER"):
        score = vader_analyzer.polarity_scores(text)['compound']
        sentiment = 'positive' if score > 0 else 'negative'
        results.append(sentiment)
    return results

def analyze_sentiment_bert(texts):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_BERT)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME_BERT).to(device)
    sentiments = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Analisando com BERT"):
        batch = texts[i:i + BATCH_SIZE]
        inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=MAX_LENGTH).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            labels = torch.argmax(probs, dim=1).cpu().numpy()
            sentiments.extend(labels)
    return sentiments

def evaluate_results(true_labels, vader_results, bert_results):
    print("VADER - Métricas:")
    print(classification_report(true_labels, vader_results, digits=4))
    print("Acurácia VADER:", accuracy_score(true_labels, vader_results))

    print("\nBERT - Métricas:")
    print(classification_report(true_labels, bert_results, digits=4))
    print("Acurácia BERT:", accuracy_score(true_labels, bert_results))

def visualize_results(df):
    plt.figure(figsize=(10, 4))
    sns.countplot(x='true_sentiment', data=df, order=['positive', 'negative'], palette='Blues')
    plt.title("Sentimento real (target)")
    plt.show()

def main():
    file_path = 'data/training.1600000.processed.noemoticon.csv'
    df = load_data(file_path)
    df['text'] = df['text'].apply(preprocess_text)
    
    # Mapear target → rótulos textuais
    target_map = {0: "negative", 4: "positive"}
    df['true_sentiment'] = df['target'].map(target_map)

    # Análise de Sentimento
    vader_results = analyze_sentiment_vader(df['text'].tolist())
    bert_results = analyze_sentiment_bert(df['text'].tolist())

    # Avaliação
    evaluate_results(df['true_sentiment'].tolist(), vader_results, bert_results)

    # Visualização
    visualize_results(df)

if __name__ == "__main__":
    main()