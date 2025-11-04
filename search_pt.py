from elasticsearch import Elasticsearch, helpers
import csv

# Conectar ao Elasticsearch
es = Elasticsearch(
    "http://localhost:9200",
    basic_auth=("elastic", "2+FET6*9jqk2MDPZAN-n")
)

INDEX_NAME = "tweets"
CSV_OUTPUT_PATH = "tweets_portugues_formatado.csv"
BATCH_SIZE = 1000

query = {
    "query": {
        "term": {
            "language.keyword": "pt"
        }
    }
}

print("Consultando documentos em português...")

results = []
try:
    scroll = helpers.scan(
        client=es,
        index=INDEX_NAME,
        query=query,
        size=BATCH_SIZE,
        preserve_order=True,
        request_timeout=60
    )

    for doc in scroll:
        src = doc["_source"]
        linha = [
            src.get("sentiment", ""),  # 0, 2 ou 4
            "",                        # <== campo ids ausente
            src.get("tweet_date", ""),
            src.get("query", ""),
            src.get("user", ""),
            src.get("text", "")
        ]
        results.append(linha)

    print(f"Total de documentos coletados: {len(results)}")

    # Salvar CSV com aspas e sem cabeçalho
    with open(CSV_OUTPUT_PATH, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerows(results)

    print(f"CSV salvo com sucesso: {CSV_OUTPUT_PATH}")

except Exception as e:
    print(f"Erro ao consultar Elasticsearch: {e}")
