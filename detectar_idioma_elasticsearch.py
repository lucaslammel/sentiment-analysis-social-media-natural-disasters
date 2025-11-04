import pandas as pd
from langdetect import detect, DetectorFactory
from elasticsearch import Elasticsearch, helpers
import time
import os

# Configurações
BATCH_SIZE = 1000
CSV_PATH = "C:/Programas/training.1600000.processed.noemoticon.csv"
INDEX_NAME = "tweets"
CHECKPOINT_FILE = "checkpoint.txt"
ES_HOST = "http://localhost:9200"
ES_USER = "elastic"
ES_PASS = "2+FET6*9jqk2MDPZAN-n"  # Substitua pela sua senha

DetectorFactory.seed = 0  # Para resultados consistentes no langdetect

# Conexão com Elasticsearch
es = Elasticsearch(ES_HOST, basic_auth=(ES_USER, ES_PASS))

def detect_language(text):
    try:
        return detect(text)
    except:
        return "unknown"

def read_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r") as f:
            return int(f.read().strip())
    return 0

def save_checkpoint(index):
    with open(CHECKPOINT_FILE, "w") as f:
        f.write(str(index))

print("Carregando CSV...")
df = pd.read_csv(
    CSV_PATH,
    encoding="latin1",
    header=None,
    names=["sentiment", "id", "tweet_date", "query_used", "user", "tweet_text"]
)

df = df.fillna("")

start = read_checkpoint()
total = len(df)
print(f"Processando a partir da linha {start} de {total}...")

for i in range(start, total, BATCH_SIZE):
    batch = df.iloc[i:i + BATCH_SIZE].copy()

    print(f"Detectando idioma no lote {i // BATCH_SIZE + 1}...")
    batch["language"] = batch["tweet_text"].apply(detect_language)

    actions = [
        {
            "_index": INDEX_NAME,
            "_source": {
                "text": row["tweet_text"],
                "tweet_date": row["tweet_date"],
                "sentiment": row["sentiment"],
                "query": row["query_used"],
                "user": row["user"],
                "language": row["language"]
            }
        }
        for _, row in batch.iterrows()
    ]

    try:
        helpers.bulk(es, actions)
        print(f"Lote {i // BATCH_SIZE + 1} indexado com sucesso.")
        save_checkpoint(i + BATCH_SIZE)
        time.sleep(0.5)
    except Exception as e:
        print(f"Erro ao enviar lote: {e}")
        print("Interrompendo execução para evitar perdas.")
        break

print("Importação finalizada.")
