import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, accuracy_score

# ======================================================
# CAMINHO DO ARQUIVO
# ======================================================
file_path = 'C:\\Programas\\Codes\\CSVs\\tweets_com_sentimento_pos_neg.csv'

# ======================================================
# LEITURA DO ARQUIVO
# ======================================================
colunas = ["date","content","hashtags","like_count","rt_count","followers_count",
           "isVerified","language","coordinates","place","source","sentimento"]

df = pd.read_csv(file_path, encoding="utf-8", on_bad_lines='skip', names=colunas, header=0)

# Mantém apenas os rótulos válidos
df = df[df["sentimento"].isin([0, 4])].reset_index(drop=True)

# Mapeia os valores numéricos para rótulos textuais
target_map = {0: "negative", 4: "positive"}
df["true_sentiment"] = df["sentimento"].map(target_map)

# Apenas textos válidos
df["content"] = df["content"].astype(str)
df = df[df["content"].str.strip().str.len() > 0].reset_index(drop=True)

# ======================================================
# AMOSTRAGEM OPCIONAL (para testes)
# ======================================================
# df = pd.concat([
#     df[df["sentimento"] == 0].sample(5000, random_state=42),
#     df[df["sentimento"] == 4].sample(5000, random_state=42)
# ]).reset_index(drop=True)

# ======================================================
# ANÁLISE DE SENTIMENTO COM VADER
# ======================================================
vader_analyzer = SentimentIntensityAnalyzer()

def vader_sentiment(text):
    try:
        score = vader_analyzer.polarity_scores(text)['compound']
        return 'positive' if score > 0 else 'negative'
    except:
        return 'error'

tqdm.pandas(desc="Analisando com VADER")
df['vader_sentiment'] = df["content"].progress_apply(vader_sentiment)

# ======================================================
# CONFIGURAÇÃO DO MODELO BERT MULTILÍNGUE
# ======================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {device}")

model_name = "bert-base-multilingual-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)

# Mapeamento genérico (semântico)
label_map = {
    0: 'very negative',
    1: 'negative',
    2: 'neutral',
    3: 'positive',
    4: 'very positive'
}

# ======================================================
# FUNÇÃO DE ANÁLISE COM BERT
# ======================================================
def bert_sentiment(texts, batch_size=32):
    sentiments = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Analisando com BERT"):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            labels = torch.argmax(probs, dim=1).cpu().numpy()
        sentiments.extend([label_map.get(label, 'neutral') for label in labels])
    return sentiments

# ======================================================
# EXECUÇÃO DO BERT
# ======================================================
texts = df["content"].astype(str).tolist()
df['bert_sentiment'] = bert_sentiment(texts, batch_size=16)

# Simplificação binária: very positive → positive / very negative → negative
df['bert_sentiment_bin'] = df['bert_sentiment'].replace({
    'very positive': 'positive',
    'very negative': 'negative'
})

# ======================================================
# FILTRO PARA COMPARAÇÃO BINÁRIA
# ======================================================
df_bin = df[
    (df["true_sentiment"].isin(["positive", "negative"])) &
    (df["vader_sentiment"].isin(["positive", "negative"])) &
    (df["bert_sentiment_bin"].isin(["positive", "negative"]))
].copy()

# ======================================================
# RESULTADOS E MÉTRICAS
# ======================================================
print("\n==================== VADER ====================")
print(classification_report(df_bin["true_sentiment"], df_bin["vader_sentiment"], digits=4, zero_division=0))
print("Acurácia VADER:", accuracy_score(df_bin["true_sentiment"], df_bin["vader_sentiment"]))

print("\n==================== BERT ====================")
print(classification_report(df_bin["true_sentiment"], df_bin["bert_sentiment_bin"], digits=4, zero_division=0))
print("Acurácia BERT:", accuracy_score(df_bin["true_sentiment"], df_bin["bert_sentiment_bin"]))

# ======================================================
# VISUALIZAÇÃO
# ======================================================
plt.figure(figsize=(10,4))

plt.subplot(1,3,1)
sns.countplot(x='true_sentiment', data=df_bin, order=['positive','negative'], palette='Blues')
plt.title("Sentimento real (sentimento)")

plt.subplot(1,3,2)
sns.countplot(x='vader_sentiment', data=df_bin, order=['positive','negative'], palette='viridis')
plt.title("Distribuição VADER")

plt.subplot(1,3,3)
sns.countplot(x='bert_sentiment_bin', data=df_bin, order=['positive','negative'], palette='magma')
plt.title("Distribuição BERT")

plt.tight_layout()
plt.show()

# ======================================================
# RESUMO FINAL
# ======================================================
print("\nTAMANHOS DOS CONJUNTOS:")
print("Total original:", len(df))
print("Após filtro true_sentiment:", df["true_sentiment"].isin(["positive", "negative"]).sum())
print("Após filtro vader_sentiment:", df["vader_sentiment"].isin(["positive", "negative"]).sum())
print("Após filtro bert_sentiment_bin:", df["bert_sentiment_bin"].isin(["positive", "negative"]).sum())
print("Total final (df_bin):", len(df_bin))
