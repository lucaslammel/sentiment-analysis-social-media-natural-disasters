import sys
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
from transformers import XLMRobertaTokenizer

# Escolha do modelo por argumento de linha de comando
if len(sys.argv) > 1 and sys.argv[1] == "2":
    model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    print("Usando modelo: cardiffnlp/twitter-xlm-roberta-base-sentiment")
else:
    model_name = "bert-base-multilingual-uncased"
    print("Usando modelo: bert-base-multilingual-uncased")

# 1. Carrega e prepara o dataset de treino (concatenated.csv)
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

# Opcional: limitar tamanho do treino
SAMPLE_SIZE = 50000
df_train_bal = df_train_bal.sample(n=min(SAMPLE_SIZE, len(df_train_bal)), random_state=42).reset_index(drop=True)

df_train_bal['review_text'] = df_train_bal['review_text'].astype(str)
df_train_bal = df_train_bal[df_train_bal['review_text'].str.len() > 0].reset_index(drop=True)

# 2. Carrega e prepara o dataset de validação (tweets_portugues_formatado.csv)
val_path = 'C:\\Programas\\Codes\\CSVs\\tweets_portugues_formatado.csv'
val_columns = ["target", "ids", "date", "flag", "user", "text"]
df_val = pd.read_csv(val_path, encoding="latin-1", names=val_columns)
df_val = df_val[df_val['target'].isin([0, 4])]
df_val['label'] = df_val['target'].map({0: 0, 4: 1})
df_val = df_val[['text', 'label']].dropna().reset_index(drop=True)
df_val['text'] = df_val['text'].astype(str)
df_val = df_val[df_val['text'].str.len() > 0].reset_index(drop=True)

df_train_bal['label'] = df_train_bal['label'].astype(int)
df_val['label'] = df_val['label'].astype(int)

# 3. Converte para HuggingFace Datasets
train_hf = Dataset.from_pandas(df_train_bal[['review_text', 'label']].rename(columns={'review_text': 'text'}))
val_hf = Dataset.from_pandas(df_val[['text', 'label']])

# 4. Tokenização
tokenizer = XLMRobertaTokenizer.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(batch['text'], padding='max_length', truncation=True, max_length=128)

train_hf = train_hf.map(tokenize, batched=True)
val_hf = val_hf.map(tokenize, batched=True)

# 5. Modelo
if model_name == "cardiffnlp/twitter-xlm-roberta-base-sentiment":
    num_labels = 3
else:
    num_labels = 2

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

# 6. Métricas
accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)['accuracy'],
        "f1": f1.compute(predictions=preds, references=labels, average='weighted')['f1']
    }

# 7. Treinamento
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

trainer.train()
resultado = trainer.evaluate()

# Seção de Resultados
print("\n" + "="*40)
print("RESULTADOS DA AVALIAÇÃO")
print("="*40)
print(f"Acurácia: {resultado['eval_accuracy']:.4f}")
print(f"F1-score: {resultado['eval_f1']:.4f}")

# Predições detalhadas
predictions = trainer.predict(val_hf)
pred_labels = np.argmax(predictions.predictions, axis=1)
true_labels = predictions.label_ids

# Após obter pred_labels:
if model_name == "cardiffnlp/twitter-xlm-roberta-base-sentiment":
    # Mapeia 0=negativo, 1=neutro, 2=positivo para binário (exemplo: neutro vira negativo)
    pred_labels = [0 if x == 0 or x == 1 else 1 for x in pred_labels]

from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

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

trainer.save_model("./mbert-final")