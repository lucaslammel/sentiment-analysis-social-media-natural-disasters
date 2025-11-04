import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

SAMPLE_SIZE = 200000
MODEL_NAME = 'distilbert-base-uncased-finetuned-sst-2-english'
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 2
LEARNING_RATE = 5e-5
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Dispositivo: {device}")

#CARREGAR E PREPARAR DADOS DE TREINO E ANÁLISE
data_path = 'C:\\Programas\\Codes\\CSVs\\training.1600000.processed.noemoticon.csv'
full_df = pd.read_csv(data_path, encoding='latin1', header=None,
                      names=['sentiment', 'id', 'date', 'query', 'user', 'text'])
full_df = full_df[full_df['sentiment'].isin([0, 4])]
full_df['label'] = full_df['sentiment'].map({0: 0, 4: 1})
full_df = full_df[['text', 'label']].dropna().reset_index(drop=True)

#Separar para análise
analysis_df = full_df.sample(n=min(10000, len(full_df)), random_state=123).reset_index(drop=True)
analysis_texts = analysis_df['text'].tolist()

#Remover textos de análise do conjunto de treino
train_df = full_df.drop(analysis_df.index).reset_index(drop=True)
train_df = train_df.sample(n=min(SAMPLE_SIZE, len(train_df)), random_state=42).reset_index(drop=True)

# 3. TOKENIZER E LIMPEZA
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def clean_and_truncate_text(text, max_length=MAX_LENGTH):
    if pd.isna(text): return ""
    text = str(text).strip()
    tokens = tokenizer.tokenize(text)
    if len(tokens) > max_length - 2:
        tokens = tokens[:max_length - 2]
        text = tokenizer.convert_tokens_to_string(tokens)
    return text

train_df['text'] = train_df['text'].apply(clean_and_truncate_text)
train_df = train_df[train_df['text'].str.len() > 0].reset_index(drop=True)

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encoding = self.tokenizer(text, truncation=True, padding='max_length',
                                  max_length=self.max_length, return_tensors='pt')
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

X_train, X_val, y_train, y_val = train_test_split(
    train_df['text'].tolist(), train_df['label'].tolist(),
    test_size=0.2, stratify=train_df['label'], random_state=42
)

train_dataset = SentimentDataset(X_train, y_train, tokenizer, MAX_LENGTH)
val_dataset = SentimentDataset(X_val, y_val, tokenizer, MAX_LENGTH)

# 4. CONFIGURAR MODELO E TREINAMENTO
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

training_args = TrainingArguments(
    output_dir='./bert-sentiment',
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    warmup_steps=100,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=50,
    eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='eval_loss',
    learning_rate=LEARNING_RATE,
    save_total_limit=1,
    dataloader_num_workers=2,
    fp16=True,
    gradient_checkpointing=True,
    remove_unused_columns=False
)

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {'accuracy': accuracy_score(labels, predictions)}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

if __name__ == "__main__":
    # 5. TREINAR
    trainer.train()
    trainer.save_model('./bert-sentiment-final')
    tokenizer.save_pretrained('./bert-sentiment-final')

    # 6. AVALIAÇÃO
    predictions = trainer.predict(val_dataset)
    y_pred = np.argmax(predictions.predictions, axis=1)
    print(classification_report(y_val, y_pred, target_names=['Negativo', 'Positivo']))

    # 7. CARREGAR DATASET PARA ANÁLISE
    # Usar analysis_df já carregado e preparado acima
    analysis_df['cleaned_text'] = analysis_df['text'].apply(clean_and_truncate_text)
    analysis_df = analysis_df[analysis_df['cleaned_text'].str.len() > 0].reset_index(drop=True)
    tweets_texts = analysis_df['cleaned_text'].tolist()

    # 8. ANALISAR SENTIMENTOS
    def safe_sentiment_analysis(texts, model_path='./bert-sentiment-final', batch_size=16):
        model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model.eval()
        results = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            try:
                encodings = tokenizer(batch_texts, truncation=True, padding=True,
                                      max_length=MAX_LENGTH, return_tensors='pt')
                encodings = {k: v.to(device) for k, v in encodings.items()}
                with torch.no_grad():
                    outputs = model(**encodings)
                    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                for prob in probs:
                    pred_label = torch.argmax(prob).item()
                    confidence = prob[pred_label].item()
                    results.append({'label': f'LABEL_{pred_label}', 'score': confidence})
            except Exception as e:
                for _ in batch_texts:
                    results.append({'label': 'LABEL_0', 'score': 0.5})
        return results

    sentiment_results = safe_sentiment_analysis(tweets_texts)

    # 9. PROCESSAR RESULTADOS
    processed = []
    for i, result in enumerate(sentiment_results):
        sentiment_label = 'Positivo' if result['label'] == 'LABEL_1' else 'Negativo'
        confidence = result['score']
        processed.append({
            'tweet_id': i,
            'text': tweets_texts[i][:100] + '...' if len(tweets_texts[i]) > 100 else tweets_texts[i],
            'sentiment': sentiment_label,
            'confidence': confidence
        })

    results_df = pd.DataFrame(processed)

    # 10. VISUALIZAÇÕES
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Pie chart
    counts = results_df['sentiment'].value_counts()
    axes[0,0].pie(counts.values, labels=counts.index, autopct='%1.1f%%')
    axes[0,0].set_title('Distribuição de Sentimentos')

    # Histograma
    axes[0,1].hist(results_df['confidence'], bins=20, alpha=0.7)
    axes[0,1].set_title('Distribuição de Confiança')
    axes[0,1].set_xlabel('Confiança')

    # Boxplot
    sns.boxplot(data=results_df, x='sentiment', y='confidence', ax=axes[1,0])
    axes[1,0].set_title('Confiança por Sentimento')

    # Top confiantes
    top_confident = results_df.nlargest(10, 'confidence')
    axes[1,1].barh(range(len(top_confident)), top_confident['confidence'])
    axes[1,1].set_title('Top 10 Predições Mais Confiantes')

    plt.tight_layout()
    plt.show()

    print("\nAnálise finalizada!")
    print(f"Total de tweets analisados: {len(results_df)}")
    print(f"Positivos: {len(results_df[results_df['sentiment'] == 'Positivo'])}")
    print(f"Negativos: {len(results_df[results_df['sentiment'] == 'Negativo'])}")