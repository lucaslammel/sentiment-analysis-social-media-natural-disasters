import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import tqdm

# Configurações
MAX_LENGTH = 128
BATCH_SIZE = 16
MODEL_NAME = 'distilbert-base-uncased-finetuned-sst-2-english'

# Verificar GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Dispositivo: {device}")

# CARREGAR DATASET
print("\nCarregando dataset de tweets...")

tweets_path = 'data/training.1600000.processed.noemoticon.csv'

try:
    col_names = ['target', 'id', 'date', 'flag', 'user', 'text']
    df = pd.read_csv(tweets_path, encoding='latin-1', names=col_names)
    print(f"Dataset carregado: {len(df)} tweets totais")
    print(f"Colunas disponíveis: {list(df.columns)}")

    text_column = 'text'
    print(f"Coluna de texto identificada: '{text_column}'")

    tweets_texts = df[text_column].tolist()
    print(f"Tweets válidos para análise: {len(tweets_texts)}")

    labels = df['target'].tolist()

except Exception as e:
    print(f"Erro ao carregar dataset: {e}")
    tweets_texts = []
    labels = []

# FUNÇÃO DE LIMPEZA DE TEXTOS
def clean_text(text, max_length=MAX_LENGTH):
    if pd.isna(text):
        return ""
    text = str(text).strip()
    if len(text) > max_length * 4:
        text = text[:max_length * 4]
    return text

print("\nLimpando textos...")
tweets_texts = [clean_text(text) for text in tweets_texts]
tweets_texts = [text for text in tweets_texts if len(text) > 0]
print(f"Textos após limpeza: {len(tweets_texts)}")

# CARREGAR MODELO PRÉ-TREINADO
print("\nCarregando DistilBERT pré-treinado...")
sentiment_pipeline = pipeline(
    'sentiment-analysis',
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=0 if torch.cuda.is_available() else -1,
    truncation=True,
    max_length=MAX_LENGTH
)

# ANÁLISE DE SENTIMENTOS
print(f"\nAnalisando sentimentos de {len(tweets_texts)} tweets...")
print(f"Batch size: {BATCH_SIZE}")

def analyze_sentiments_batch(texts, pipeline, batch_size=BATCH_SIZE):
    results = []
    start_time = time.time()
    for i in tqdm.tqdm(range(0, len(texts), batch_size), desc="Analisando tweets"):
        batch = texts[i:i+batch_size]
        try:
            batch_results = pipeline(batch)
            results.extend(batch_results)
        except Exception as e:
            for _ in batch:
                results.append({'label': 'NEGATIVE', 'score': 0.5})

    total_time = time.time() - start_time
    print(f"Análise concluída em {total_time:.2f} segundos")
    return results

# Executar análise
sentiment_results = analyze_sentiments_batch(tweets_texts, sentiment_pipeline)

# PROCESSAR RESULTADOS
print("\nProcessando resultados...")

processed_results = []
pred_labels = []
for i, (text, result) in enumerate(zip(tweets_texts, sentiment_results)):
    if result['label'] == 'POSITIVE':
        sentiment = 'Positivo'
        pred_label = 4
    else:
        sentiment = 'Negativo'
        pred_label = 0

    confidence = result['score']
    pred_labels.append(pred_label)

    processed_results.append({
        'tweet_id': i,
        'text': text[:100] + '...' if len(text) > 100 else text,
        'sentiment': sentiment,
        'confidence': confidence,
        'original_label': result['label']
    })

results_df = pd.DataFrame(processed_results)

# ANÁLISE ESTATÍSTICA
print("\nRESULTADOS DA ANÁLISE SEM FINE-TUNING:")
print("="*50)

total_tweets = len(results_df)
positive_tweets = len(results_df[results_df['sentiment'] == 'Positivo'])
negative_tweets = len(results_df[results_df['sentiment'] == 'Negativo'])

print(f"Total de tweets analisados: {total_tweets}")
print(f"Tweets positivos: {positive_tweets} ({positive_tweets/total_tweets*100:.1f}%)")
print(f"Tweets negativos: {negative_tweets} ({negative_tweets/total_tweets*100:.1f}%)")
print(f"Confiança média: {results_df['confidence'].mean():.3f}")
print(f"Confiança mediana: {results_df['confidence'].median():.3f}")
print(f"Desvio padrão da confiança: {results_df['confidence'].std():.3f}")

# MÉTRICAS DE ACURÁCIA
print("\nMÉTRICAS DE ACURÁCIA:")
print("="*50)
if len(labels) == len(pred_labels):
    print(f"Acurácia: {accuracy_score(labels, pred_labels):.4f}")
    print(f"Precisão: {precision_score(labels, pred_labels, pos_label=4):.4f}")
    print(f"Recall: {recall_score(labels, pred_labels, pos_label=4):.4f}")
    print(f"F1: {f1_score(labels, pred_labels, pos_label=4):.4f}")
    print("\nRelatório de classificação:")
    print(classification_report(labels, pred_labels, target_names=['Negativo', 'Positivo'], labels=[0,4]))
else:
    print("Não foi possível calcular métricas: número de labels diferente do número de predições.")

# VISUALIZAÇÕES
print("\nGerando visualizações...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('DistilBERT SEM Fine-tuning - Análise de Sentimentos', fontsize=16, fontweight='bold')

sentiment_counts = results_df['sentiment'].value_counts()
colors = ['#ff9999', '#66b3ff']
axes[0,0].pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%', colors=colors)
axes[0,0].set_title('Distribuição de Sentimentos')

axes[0,1].hist(results_df['confidence'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
axes[0,1].set_title('Distribuição de Confiança das Predições')
axes[0,1].set_xlabel('Confiança')
axes[0,1].set_ylabel('Frequência')
axes[0,1].axvline(results_df['confidence'].mean(), color='red', linestyle='--', label=f'Média: {results_df["confidence"].mean():.3f}')
axes[0,1].legend()

top_confident = results_df.nlargest(10, 'confidence')
axes[1,1].barh(range(len(top_confident)), top_confident['confidence'], color='lightgreen')
axes[1,1].set_title('Top 10 Predições Mais Confiantes')
axes[1,1].set_xlabel('Confiança')
axes[1,1].set_yticks(range(len(top_confident)))
axes[1,1].set_yticklabels([f'Tweet {i+1}' for i in range(len(top_confident))])

plt.tight_layout()
plt.show()

# EXEMPLOS DETALHADOS
print("\n🔍 EXEMPLOS DE ANÁLISE:")
print("="*50)

print("\nTOP 5 TWEETS POSITIVOS (maior confiança):")
positive_top = results_df[results_df['sentiment'] == 'Positivo'].nlargest(5, 'confidence')
for idx, row in positive_top.iterrows():
    print(f"   Confiança: {row['confidence']:.3f}")
    print(f"      Texto: {row['text']}")

print("\nTOP 5 TWEETS NEGATIVOS (maior confiança):")
negative_top = results_df[results_df['sentiment'] == 'Negativo'].nlargest(5, 'confidence')
for idx, row in negative_top.iterrows():
    print(f"   Confiança: {row['confidence']:.3f}")
    print(f"      Texto: {row['text']}")

# ANÁLISE DE CONFIANÇA
print("\nANÁLISE DE CONFIANÇA:")
print("="*50)

high_confidence = results_df[results_df['confidence'] > 0.8]
medium_confidence = results_df[(results_df['confidence'] >= 0.6) & (results_df['confidence'] <= 0.8)]
low_confidence = results_df[results_df['confidence'] < 0.6]

print(f"Predições alta confiança (>0.8): {len(high_confidence)} ({len(high_confidence)/total_tweets*100:.1f}%)")
print(f"Predições média confiança (0.6-0.8): {len(medium_confidence)} ({len(medium_confidence)/total_tweets*100:.1f}%)")
print(f"Predições baixa confiança (<0.6): {len(low_confidence)} ({len(low_confidence)/total_tweets*100:.1f}%)")

# RESUMO FINAL
print("\n" + "="*60)
print("RESUMO FINAL - DISTILBERT SEM FINE-TUNING")
print("="*60)
print(f"Modelo utilizado: {MODEL_NAME}")
print(f"Tweets analisados: {total_tweets}")
print(f"Sentimento positivo: {positive_tweets} ({positive_tweets/total_tweets*100:.1f}%)")
print(f"Sentimento negativo: {negative_tweets} ({negative_tweets/total_tweets*100:.1f}%)")
print(f"Confiança média: {results_df['confidence'].mean():.3f}")
print(f"Velocidade: ~{total_tweets/60:.1f} tweets/segundo")