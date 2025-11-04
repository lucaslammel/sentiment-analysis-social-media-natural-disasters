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

def load_and_prepare_data(data_path):
    full_df = pd.read_csv(data_path, encoding='latin1', header=None,
                          names=['sentiment', 'id', 'date', 'query', 'user', 'text'])
    full_df = full_df[full_df['sentiment'].isin([0, 4])]
    full_df['label'] = full_df['sentiment'].map({0: 0, 4: 1})
    full_df = full_df[['text', 'label']].dropna().reset_index(drop=True)
    return full_df

def clean_and_truncate_text(text, max_length=MAX_LENGTH):
    if pd.isna(text): return ""
    text = str(text).strip()
    tokens = tokenizer.tokenize(text)
    if len(tokens) > max_length - 2:
        tokens = tokens[:max_length - 2]
        text = tokenizer.convert_tokens_to_string(tokens)
    return text

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label)
        return item

def train_model(train_dataset, val_dataset):
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    training_args = TrainingArguments(
        output_dir='./distilbert-sentiment',
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=50,
        learning_rate=LEARNING_RATE,
        save_total_limit=1,
        dataloader_num_workers=2,
        fp16=True,
        gradient_checkpointing=True,
        remove_unused_columns=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.save_model('./distilbert-sentiment-final')
    tokenizer.save_pretrained('./distilbert-sentiment-final')

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {'accuracy': accuracy_score(labels, predictions)}

def fine_tune_distilbert(df):
    # Garante que a coluna 'label' existe
    if 'label' not in df.columns:
        df = df.copy()
        df['label'] = df['target'].map({0: 0, 4: 1})
    # Prepara os dados
    analysis_df = df.sample(n=min(5000, len(df)), random_state=123).reset_index(drop=True)
    train_df = df.drop(analysis_df.index).reset_index(drop=True)
    train_df = train_df.sample(n=min(SAMPLE_SIZE, len(train_df)), random_state=42).reset_index(drop=True)

    global tokenizer  # Usa o tokenizer global já carregado
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_df['text'] = train_df['text'].apply(clean_and_truncate_text)
    train_df = train_df[train_df['text'].str.len() > 0].reset_index(drop=True)

    X_train, X_val, y_train, y_val = train_test_split(
        train_df['text'].tolist(), train_df['label'].tolist(),
        test_size=0.2, stratify=train_df['label'], random_state=42
    )

    train_dataset = SentimentDataset(X_train, y_train, tokenizer, MAX_LENGTH)
    val_dataset = SentimentDataset(X_val, y_val, tokenizer, MAX_LENGTH)

    train_model(train_dataset, val_dataset)

    # Avaliação opcional
    # trainer é criado dentro de train_model, então para avaliar aqui, seria necessário retornar o trainer
    # predictions = trainer.predict(val_dataset)
    # y_pred = np.argmax(predictions.predictions, axis=1)
    # print(classification_report(y_val, y_pred, target_names=['Negativo', 'Positivo']))

if __name__ == "__main__":
    data_path = 'data/training.1600000.processed.noemoticon.csv'
    full_df = load_and_prepare_data(data_path)

    analysis_df = full_df.sample(n=min(5000, len(full_df)), random_state=123).reset_index(drop=True)
    train_df = full_df.drop(analysis_df.index).reset_index(drop=True)
    train_df = train_df.sample(n=min(SAMPLE_SIZE, len(train_df)), random_state=42).reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_df['text'] = train_df['text'].apply(clean_and_truncate_text)
    train_df = train_df[train_df['text'].str.len() > 0].reset_index(drop=True)

    X_train, X_val, y_train, y_val = train_test_split(
        train_df['text'].tolist(), train_df['label'].tolist(),
        test_size=0.2, stratify=train_df['label'], random_state=42
    )

    train_dataset = SentimentDataset(X_train, y_train, tokenizer, MAX_LENGTH)
    val_dataset = SentimentDataset(X_val, y_val, tokenizer, MAX_LENGTH)

    train_model(train_dataset, val_dataset)

    predictions = trainer.predict(val_dataset)
    y_pred = np.argmax(predictions.predictions, axis=1)
    print(classification_report(y_val, y_pred, target_names=['Negativo', 'Positivo']))