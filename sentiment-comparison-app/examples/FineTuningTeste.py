import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1. Carregar e preparar o dataset
df = pd.read_csv('C:\\Programas\\Codes\\CSVs\\training.1600000.processed.noemoticon.csv', encoding='latin-1', names=['target', 'id', 'date', 'flag', 'user', 'text'])

# Filtrar apenas positivo (4) e negativo (0)
df = df[df['target'].isin([0, 4])].reset_index(drop=True)
df['label'] = df['target'].apply(lambda x: 1 if x == 4 else 0)  # 1=positivo, 0=negativo

# Opcional: usar amostra menor para testes rápidos
# df = pd.concat([df[df['label'] == 0].sample(5000), df[df['label'] == 1].sample(5000)]).reset_index(drop=True)

# 2. Separar treino e validação
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['text'].astype(str).tolist(),
    df['label'].tolist(),
    test_size=0.1,
    random_state=42
)

# 3. Tokenização
tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)

# 4. Dataset customizado
class TweetDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    def __len__(self):
        return len(self.labels)

train_dataset = TweetDataset(train_encodings, train_labels)
val_dataset = TweetDataset(val_encodings, val_labels)

# 5. Carregar modelo
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)

# 6. Configurar treinamento
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    logging_dir='./logs',
    logging_steps=500
)

# 7. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)

# 8. Treinar
trainer.train()

# 9. Avaliar
preds = trainer.predict(val_dataset)
y_pred = preds.predictions.argmax(axis=1)
y_true = val_labels

print(classification_report(y_true, y_pred, target_names=['Negativo', 'Positivo']))

# 10. Salvar modelo
#model.save_pretrained('./distilbert-finetuned-tweets')
#tokenizer.save_pretrained('./distilbert-finetuned-tweets')