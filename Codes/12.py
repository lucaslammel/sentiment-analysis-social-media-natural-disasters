import pandas as pd
import numpy as np
from datasets import Dataset
import evaluate
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import classification_report, confusion_matrix

# ======================================================
# 1. Dataset de treino - concatenated.csv
# ======================================================
train_path = 'C:\\Programas\\Codes\\CSVs\\concatenated.csv'
df_train = pd.read_csv(train_path)
print("Colunas do treino:", df_train.columns)

# Filtro para apenas 0 e 1
df_train = df_train[df_train['polarity'].isin([0, 1])]
df_train['label'] = df_train['polarity']

# Balanceamento antes do sample
min_count = min(df_train['label'].value_counts().values)
df_neg = df_train[df_train['label'] == 0].sample(n=min_count, random_state=42)
df_pos = df_train[df_train['label'] == 1].sample(n=min_count, random_state=42)
df_train_bal = pd.concat([df_neg, df_pos]).sample(frac=1, random_state=42).reset_index(drop=True)

# Limitar tamanho opcional
SAMPLE_SIZE = 5000
df_train_bal = df_train_bal.sample(n=min(SAMPLE_SIZE, len(df_train_bal)), random_state=42).reset_index(drop=True)

df_train_bal['review_text'] = df_train_bal['review_text'].astype(str)
df_train_bal = df_train_bal[df_train_bal['review_text'].str.len() > 0].reset_index(drop=True)

# ======================================================
# 2. Dataset de análise - tweets_com_sentimento_pos_neg.csv
# ======================================================
val_path = 'C:\\Programas\\Codes\\CSVs\\tweets_com_sentimento_pos_neg.csv'
df_val = pd.read_csv(val_path, encoding='utf-8', on_bad_lines='skip')

# Filtra apenas 0 e 4 e mapeia para 0/1
df_val = df_val[df_val['sentimento'].isin([0, 4])].copy()
df_val['label'] = df_val['sentimento'].map({0: 0, 4: 1})
df_val['text'] = df_val['content'].astype(str)
df_val = df_val[df_val['text'].str.strip().str.len() > 0].reset_index(drop=True)

print("\nTamanho do dataset de análise:", len(df_val))
print(df_val['label'].value_counts())

# ======================================================
# 3. Conversão para HuggingFace Datasets
# ======================================================
df_train_bal['label'] = df_train_bal['label'].astype(int)
df_val['label'] = df_val['label'].astype(int)

train_hf = Dataset.from_pandas(df_train_bal[['review_text', 'label']].rename(columns={'review_text': 'text'}))
val_hf = Dataset.from_pandas(df_val[['text', 'label']])

# ======================================================
# 4. Tokenização
# ======================================================
model_name = "bert-base-multilingual-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(batch['text'], padding='max_length', truncation=True, max_length=128)

train_hf = train_hf.map(tokenize, batched=True)
val_hf = val_hf.map(tokenize, batched=True)

# ======================================================
# 5. Modelo
# ======================================================
num_labels = 2
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

# ======================================================
# 6. Métricas
# ======================================================
accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)['accuracy'],
        "f1": f1.compute(predictions=preds, references=labels, average='weighted')['f1']
    }

# ======================================================
# 7. Treinamento
# ======================================================
training_args = TrainingArguments(
    output_dir="./mbert-finetuned",
    learning_rate=2e-5,
    per_device_train_batch_size=64,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=1,
    save_strategy="no",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_hf,
    eval_dataset=val_hf,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# Treina apenas com o dataset concatenated.csv
trainer.train()

# ======================================================
# 8. Avaliação no dataset tweets_com_sentimento_pos_neg.csv
# ======================================================
resultado = trainer.evaluate(val_hf)

print("\n" + "="*40)
print("RESULTADOS DA AVALIAÇÃO (tweets_com_sentimento_pos_neg.csv)")
print("="*40)
print(f"Acurácia: {resultado['eval_accuracy']:.4f}")
print(f"F1-score: {resultado['eval_f1']:.4f}")

# ======================================================
# 9. Relatório detalhado
# ======================================================
predictions = trainer.predict(val_hf)
pred_labels = np.argmax(predictions.predictions, axis=1)
true_labels = predictions.label_ids

print("\nRelatório de Classificação:")
print(classification_report(true_labels, pred_labels, target_names=['Negativo', 'Positivo']))

print("\nMatriz de Confusão:")
print(pd.DataFrame(confusion_matrix(true_labels, pred_labels),
                   index=['Negativo', 'Positivo'],
                   columns=['Predito Negativo', 'Predito Positivo']))

print("\nDistribuição dos rótulos verdadeiros:")
print(pd.Series(true_labels).value_counts())

print("\nDistribuição dos rótulos previstos:")
print(pd.Series(pred_labels).value_counts())

# ======================================================
# 10. Salvamento do modelo final
# ======================================================
#trainer.save_model("./mbert-final")
