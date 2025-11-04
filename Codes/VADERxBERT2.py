import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import torch
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import numpy as np

# Caminhos dos arquivos
train_path = 'C:\\Programas\\Codes\\CSVs\\tweets_portugues_formatado.csv'
analysis_path = 'C:\\Programas\\Codes\\CSVs\\tweets_com_sentimento_pos_neg.csv'

# Colunas para cada dataset
train_columns = ["target", "ids", "date", "flag", "user", "text"]
analysis_columns = ["date","content","hashtags","like_count","rt_count","followers_count","isVerified","language","coordinates","place","source","sentimento"]

# Carregar dataset de treino (português)
df_train = pd.read_csv(train_path, encoding="latin-1", names=train_columns)
df_train = df_train[df_train["target"].isin([0, 4])]
df_train["true_sentiment"] = df_train["target"].map({0: "negative", 4: "positive"})
df_train = df_train[["text", "true_sentiment"]].dropna().reset_index(drop=True)
df_train = df_train[df_train["text"].astype(str).str.strip().str.len() > 0].reset_index(drop=True)

# Carregar dataset de análise (com_sentimento_pos_neg)
df_analysis = pd.read_csv(analysis_path, encoding="latin-1", header=0)
df_analysis["true_sentiment"] = df_analysis["sentimento"].map({0: "negative", 4: "positive"})
df_analysis = df_analysis[["content", "true_sentiment"]].dropna().reset_index(drop=True)
df_analysis = df_analysis[df_analysis["content"].astype(str).str.strip().str.len() > 0].reset_index(drop=True)

# Preparar dados para fine-tuning
df_ft = df_train[df_train["true_sentiment"].isin(["positive", "negative"])].copy()
df_ft['label'] = df_ft['true_sentiment'].map({'negative': 0, 'positive': 2})
X = df_ft['text'].astype(str).tolist()
y = df_ft['label'].tolist()

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

class FineTuneDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encoding = self.tokenizer(
            text, truncation=True, padding='max_length',
            max_length=self.max_length, return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {device}")

model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
ft_tokenizer = AutoTokenizer.from_pretrained(model_name)
train_dataset = FineTuneDataset(X_train, y_train, ft_tokenizer)
val_dataset = FineTuneDataset(X_val, y_val, ft_tokenizer)

# Carregue o modelo SEM passar num_labels=2 (mantém 3 classes originais)
ft_model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)

training_args = TrainingArguments(
    output_dir='./ft-xlmroberta',
    num_train_epochs=1,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    logging_dir='./logs',
    logging_steps=50,
    save_total_limit=1,
    fp16=True if torch.cuda.is_available() else False,
    remove_unused_columns=False
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {'accuracy': accuracy_score(labels, preds)}

trainer = Trainer(
    model=ft_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

print("\nIniciando fine-tuning do XLM-RoBERTa...")
trainer.train()

# Inferência no conjunto de análise (df_analysis)
ft_model.eval()
ft_texts = df_analysis["content"].astype(str).tolist()
ft_true = df_analysis["true_sentiment"].map({'negative': 0, 'positive': 2}).tolist()  # 0: negative, 2: positive (modelo original)
ft_preds = []
with torch.no_grad():
    for i in range(0, len(ft_texts), 16):
        batch = ft_texts[i:i+16]
        enc = ft_tokenizer(batch, truncation=True, padding=True, max_length=128, return_tensors='pt').to(device)
        outputs = ft_model(**enc)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        preds = torch.argmax(probs, dim=1).cpu().numpy()
        ft_preds.extend(preds)

print("\nXLM-RoBERTa Fine-Tuned - Métricas (avaliado em tweets_com_sentimento_pos_neg.csv):")
print(classification_report(
    ft_true, ft_preds,
    labels=[0,2],
    target_names=['negative', 'positive'],
    digits=4, zero_division=0
))
print("Acurácia XLM-RoBERTa Fine-Tuned:", accuracy_score(ft_true, ft_preds))
