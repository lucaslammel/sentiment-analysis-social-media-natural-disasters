import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, pipeline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import tqdm
warnings.filterwarnings('ignore')

MAX_LENGTH = 128
BATCH_SIZE = 16
MODEL_NAME = 'distilbert-base-uncased'
FINE_TUNED_MODEL_PATH = './distilbert-finetuned-en'
EPOCHS = 2
LEARNING_RATE = 5e-5
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Dispositivo: {device}")

# Função para limpeza/truncagem
def clean_text(text, max_length=MAX_LENGTH):
    if pd.isna(text): return ""
    text = str(text).strip()
    if len(text) > max_length * 4:
        text = text[:max_length * 4]
    return text

# Dataset para o Trainer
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

# 1. FINE-TUNING NO DATASET EM INGLÊS
def fine_tune_on_english():
    print("\nCarregando dataset de treino (inglês)...")
    train_path = 'C:\\Programas\\Codes\\CSVs\\training.1600000.processed.noemoticon.csv'
    col_names = ['target', 'id', 'date', 'flag', 'user', 'text']
    df = pd.read_csv(train_path, encoding='latin-1', names=col_names)
    df = df[df['target'].isin([0, 4])]
    df['label'] = df['target'].map({0: 0, 4: 1})
    df = df[['text', 'label']].dropna().reset_index(drop=True)
    df['text'] = df['text'].apply(clean_text)
    df = df[df['text'].str.len() > 0].reset_index(drop=True)

    # Amostra para treino rápido (ajuste conforme necessário)
    df = df.sample(n=min(100_000, len(df)), random_state=42).reset_index(drop=True)

    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        df['text'].tolist(), df['label'].tolist(),
        test_size=0.1, stratify=df['label'], random_state=42
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_dataset = SentimentDataset(X_train, y_train, tokenizer, MAX_LENGTH)
    val_dataset = SentimentDataset(X_val, y_val, tokenizer, MAX_LENGTH)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    training_args = TrainingArguments(
        output_dir=FINE_TUNED_MODEL_PATH,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=100,
        learning_rate=LEARNING_RATE,
        save_total_limit=1,
        dataloader_num_workers=2,
        fp16=True,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        eval_strategy='epoch',  # <-- troque para eval_strategy
        save_strategy='epoch',  # <-- mantenha save_strategy
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss'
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

    print("\nIniciando fine-tuning...")
    trainer.train()
    trainer.save_model(FINE_TUNED_MODEL_PATH)
    tokenizer.save_pretrained(FINE_TUNED_MODEL_PATH)
    print("\nFine-tuning concluído e modelo salvo!")

# 2. AVALIAÇÃO NO DATASET EM PORTUGUÊS
def evaluate_on_portuguese():
    print("\nCarregando dataset de avaliação (português)...")
    eval_path = 'C:\\Programas\\Codes\\CSVs\\tweets_portugues_formatado.csv'
    col_names = ["target", "ids", "date", "flag", "user", "text"]
    df = pd.read_csv(eval_path, encoding="latin-1", names=col_names)
    df = df[df['target'].isin([0, 4])]
    df['label'] = df['target'].map({0: 0, 4: 1})
    df = df[['text', 'label']].dropna().reset_index(drop=True)
    df['text'] = df['text'].apply(clean_text)
    df = df[df['text'].str.len() > 0].reset_index(drop=True)
    texts = df['text'].tolist()
    labels = df['label'].tolist()

    print(f"Total de textos para avaliação: {len(texts)}")

    tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(FINE_TUNED_MODEL_PATH).to(device)
    model.eval()

    # Análise em lotes
    def predict_batch(texts, batch_size=32):
        results = []
        for i in tqdm.tqdm(range(0, len(texts), batch_size), desc="Avaliando"):
            batch = texts[i:i+batch_size]
            encodings = tokenizer(batch, truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors='pt')
            encodings = {k: v.to(device) for k, v in encodings.items()}
            with torch.no_grad():
                outputs = model(**encodings)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                preds = torch.argmax(probs, dim=1).cpu().numpy()
                confs = probs.max(dim=1).values.cpu().numpy()
            for text, pred, conf in zip(batch, preds, confs):
                results.append({'text': text, 'pred': pred, 'confidence': conf})
        return results

    results = predict_batch(texts, batch_size=BATCH_SIZE)
    pred_labels = [r['pred'] for r in results]
    confidences = [r['confidence'] for r in results]

    print("\nMétricas de avaliação no português:")
    print(classification_report(labels, pred_labels, target_names=['Negativo', 'Positivo']))
    print(f"Acurácia: {accuracy_score(labels, pred_labels):.4f}")

    # Visualização simples
    df_results = pd.DataFrame(results)
    plt.hist(df_results['confidence'], bins=20, alpha=0.7)
    plt.title('Distribuição de Confiança das Predições')
    plt.xlabel('Confiança')
    plt.ylabel('Frequência')
    plt.show()

if __name__ == "__main__":
    fine_tune_on_english()
    evaluate_on_portuguese()