import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, accuracy_score

# Biblioteca para acessar o Google Drive
#from google.colab import drive

# ---------------------------
# MONTAGEM DO GOOGLE DRIVE
# ---------------------------
#drive.mount('/content/drive')

# ---------------------------
# CAMINHO DO ARQUIVO
# ---------------------------
#file_path = '/content/drive/MyDrive/training.1600000.processed.noemoticon.csv'
#file_path = '/content/drive/MyDrive/tweets_portugues_formatado.csv'

# ---------------------------
# CAMINHO PARA O ARQUIVO LOCAL
# ---------------------------

#file_path = 'C:\\Programas\\Codes\\CSVs\\tweets_portugues_formatado.csv'
file_path = 'C:\\Programas\\Codes\\CSVs\\training.1600000.processed.noemoticon.csv'
#file_path = 'C:\\Programas\\Codes\\CSVs\\tweets_com_sentimento_pos_neg.csv'

# ---------------------------
# LEITURA DO ARQUIVO
# ---------------------------
#colunas = ["date","content","hashtags","like_count","rt_count","followers_count","isVerified","language","coordinates","place","source","sentimento"]
colunas = ["target", "ids", "date", "flag", "user", "text"]
#df = pd.read_csv(file_path, encoding="latin-1", header=0)
df = pd.read_csv(file_path, encoding="latin-1", names=colunas)

df_sample = df

# Usar apenas 10.000 linhas para teste (caso de dataset muito grande)
#df_sample = pd.concat([
#    df[df["target"] == 0].sample(5000, random_state=42),  # negativos
#    df[df["target"] == 4].sample(5000, random_state=42)   # positivos
#]).reset_index(drop=True)

# Mapear target → rótulos textuais
target_map = {0: "negative", 2: "neutral", 4: "positive"}
df_sample["true_sentiment"] = df_sample["target"].map(target_map)
#df_sample["true_sentiment"] = df_sample["sentimento"].map(target_map)

# ---------------------------
# ANÁLISE DE SENTIMENTO COM VADER
# ---------------------------
vader_analyzer = SentimentIntensityAnalyzer()

def vader_sentiment(text):
    try:
        score = vader_analyzer.polarity_scores(text)['compound']
        if score > 0:
            return 'positive'
        elif score <= 0:
            return 'negative'
        #else:
        #    return 'neutral'
    except:
        return 'error'

tqdm.pandas(desc="Analisando com VADER")
df_sample['vader_sentiment'] = df_sample["text"].astype(str).progress_apply(vader_sentiment)
#df_sample['vader_sentiment'] = df_sample["content"].astype(str).progress_apply(vader_sentiment)

# ---------------------------
# CONFIGURAÇÃO DO MODELO BERT MULTILÍNGUE
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {device}")

#model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
#model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
model_name = "bert-base-multilingual-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
#tokenizer = AutoTokenizer.from_pretrained(model_name)
#model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)

#label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}

label_map = {0: 'very negative',1: 'negative',2: 'neutral',3: 'positive',4: 'very positive'}

# ---------------------------
# FUNÇÃO DE ANÁLISE COM BERT
# ---------------------------
def bert_sentiment(texts, batch_size=32):
    sentiments = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Analisando com BERT"):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            labels = torch.argmax(probs, dim=1).cpu().numpy()
        sentiments.extend([label_map[label] for label in labels])
    return sentiments

texts = df_sample["text"].astype(str).tolist()
#texts = df_sample["content"].astype(str).tolist()
df_sample['bert_sentiment'] = bert_sentiment(texts, batch_size=16)

df_sample['bert_sentiment_bin'] = df_sample['bert_sentiment'].replace({
    'very positive': 'positive',
    'very negative': 'negative'
})
df_bin = df_sample[
    (df_sample["true_sentiment"].isin(["positive", "negative"])) &
    (df_sample["vader_sentiment"].isin(["positive", "negative"])) &
    (df_sample["bert_sentiment_bin"].isin(["positive", "negative"]))
].copy()

print("VADER - Métricas:")
print(classification_report(df_bin["true_sentiment"], df_bin["vader_sentiment"], digits=4, zero_division=0))
print("Acurácia VADER:", accuracy_score(df_bin["true_sentiment"], df_bin["vader_sentiment"]))

print("\nBERT - Métricas:")
print(classification_report(df_bin["true_sentiment"], df_bin["bert_sentiment_bin"], digits=4, zero_division=0))
print("Acurácia BERT:", accuracy_score(df_bin["true_sentiment"], df_bin["bert_sentiment_bin"]))

# ---------------------------
# VISUALIZAÇÃO
# ---------------------------
plt.figure(figsize=(10,4))

plt.subplot(1,3,1)
sns.countplot(x='true_sentiment', data=df_bin, order=['positive','negative'], palette='Blues')
plt.title("Sentimento real (target)")

plt.subplot(1,3,2)
sns.countplot(x='vader_sentiment', data=df_bin, order=['positive','negative'], palette='viridis')
plt.title("Distribuição VADER")

plt.subplot(1,3,3)
sns.countplot(x='bert_sentiment', data=df_bin, order=['positive','negative'], palette='magma')
plt.title("Distribuição BERT")

plt.tight_layout()
plt.show()

print("Total original:", len(df_sample))
print("Após filtro true_sentiment:", df_sample["true_sentiment"].isin(["positive", "negative"]).sum())
print("Após filtro vader_sentiment:", df_sample["vader_sentiment"].isin(["positive", "negative"]).sum())
print("Após filtro bert_sentiment_bin:", df_sample["bert_sentiment_bin"].isin(["positive", "negative"]).sum())
print("Total final (df_bin):", len(df_bin))
