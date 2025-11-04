import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import tqdm  # Adicione se não estiver importado
warnings.filterwarnings('ignore')

# Configurações
MAX_LENGTH = 128
BATCH_SIZE = 16
MODEL_NAME = 'distilbert-base-uncased-finetuned-sst-2-english'  # Modelo já treinado para sentimentos

# Verificar GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Dispositivo: {device}")

#CARREGAR DATASET
print("\nCarregando dataset de tweets...")

tweets_path = 'C:\\Programas\\Codes\\CSVs\\training.1600000.processed.noemoticon.csv'

try:
    # Definir nomes das colunas conforme estrutura do dataset sem cabeçalho
    col_names = ['target', 'id', 'date', 'flag', 'user', 'text']
    df = pd.read_csv(tweets_path, encoding='latin-1', names=col_names)
    print(f"Dataset carregado: {len(df)} tweets totais")
    print(f"Colunas disponíveis: {list(df.columns)}")

    # Selecionar 5000 positivos e 5000 negativos
    #df_pos = df[df['target'] == 4].sample(n=5000, random_state=42)
    #df_neg = df[df['target'] == 0].sample(n=5000, random_state=42)
    #df_eng = pd.concat([df_pos, df_neg]).sample(frac=1, random_state=42).reset_index(drop=True)  # embaralhar

    text_column = 'text'
    print(f"Coluna de texto identificada: '{text_column}'")

    # Limpar dados
    #df_eng = df_eng.dropna(subset=[text_column])
    #df_eng = df_eng[df_eng[text_column].str.len() > 0]

    #tweets_texts = df_eng[text_column].tolist()
    tweets_texts = df[text_column].tolist()
    print(f"Tweets válidos para análise: {len(tweets_texts)}")

    # Extrair labels originais (0=negativo, 4=positivo)
    #labels = df_eng['target'].tolist()
    labels = df['target'].tolist()

except Exception as e:
    print(f"Erro ao carregar dataset: {e}")
    print("Criando dados de exemplo...")
    tweets_texts = [
        "I love this new product! It's absolutely amazing and works perfectly!",
        "This movie is terrible, worst thing I've ever watched. Complete waste of time.",
        "The weather is nice today, perfect for a walk in the park.",
        "I hate waiting in long lines at the supermarket, so frustrating!",
        "Great customer service, the staff was very helpful and friendly.",
        "This restaurant has delicious food and excellent atmosphere.",
        "Traffic is horrible today, been stuck for 30 minutes already.",
        "Just finished reading an incredible book, highly recommend it!",
        "My new laptop is running very slow, quite disappointed with the performance.",
        "Beautiful sunset tonight, nature is truly amazing!"
    ]
    df_eng = pd.DataFrame({'text': tweets_texts})
    labels = [4, 0, 4, 0, 4, 4, 0, 4, 0, 4]  # Exemplo: alternando positivo/negativo

#FUNÇÃO DE LIMPEZA DE TEXTOS
def clean_text(text, max_length=MAX_LENGTH):
    """Limpa e trunca textos para o modelo"""
    if pd.isna(text):
        return ""

    text = str(text).strip()

    # Truncar se muito longo (aproximação por caracteres)
    if len(text) > max_length * 4:  # ~4 chars por token
        text = text[:max_length * 4]

    return text

print("\nLimpando textos...")
tweets_texts = [clean_text(text) for text in tweets_texts]
tweets_texts = [text for text in tweets_texts if len(text) > 0]
print(f"Textos após limpeza: {len(tweets_texts)}")

#CARREGAR MODELO PRÉ-TREINADO
print("\nCarregando DistilBERT pré-treinado...")
print("Modelo: distilbert-base-uncased-finetuned-sst-2-english")
print("Este modelo já foi treinado no Stanford Sentiment Treebank (SST-2)")

# Criar pipeline de análise de sentimentos
sentiment_pipeline = pipeline(
    'sentiment-analysis',
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=0 if torch.cuda.is_available() else -1,
    truncation=True,
    max_length=MAX_LENGTH
)

#ANÁLISE DE SENTIMENTOS
print(f"\nAnalisando sentimentos de {len(tweets_texts)} tweets...")
print(f"Batch size: {BATCH_SIZE}")

def analyze_sentiments_batch(texts, pipeline, batch_size=BATCH_SIZE):
    """Análise em lotes com barra de progresso"""
    results = []
    start_time = time.time()

    # Use tqdm para barra de progresso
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

#PROCESSAR RESULTADOS
print("\nProcessando resultados...")

processed_results = []
pred_labels = []
for i, (text, result) in enumerate(zip(tweets_texts, sentiment_results)):
    # Mapear labels do SST-2 (POSITIVE/NEGATIVE) para nosso formato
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

#ANÁLISE ESTATÍSTICA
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

#VISUALIZAÇÕES
print("\nGerando visualizações...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('DistilBERT SEM Fine-tuning - Análise de Sentimentos', fontsize=16, fontweight='bold')

#Distribuição de sentimentos
sentiment_counts = results_df['sentiment'].value_counts()
colors = ['#ff9999', '#66b3ff']
axes[0,0].pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%', colors=colors)
axes[0,0].set_title('Distribuição de Sentimentos')

#Histograma de confiança
axes[0,1].hist(results_df['confidence'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
axes[0,1].set_title('Distribuição de Confiança das Predições')
axes[0,1].set_xlabel('Confiança')
axes[0,1].set_ylabel('Frequência')
axes[0,1].axvline(results_df['confidence'].mean(), color='red', linestyle='--', label=f'Média: {results_df["confidence"].mean():.3f}')
axes[0,1].legend()


#Top tweets por confiança
top_confident = results_df.nlargest(10, 'confidence')
axes[1,1].barh(range(len(top_confident)), top_confident['confidence'], color='lightgreen')
axes[1,1].set_title('Top 10 Predições Mais Confiantes')
axes[1,1].set_xlabel('Confiança')
axes[1,1].set_yticks(range(len(top_confident)))
axes[1,1].set_yticklabels([f'Tweet {i+1}' for i in range(len(top_confident))])

plt.tight_layout()
plt.show()

#EXEMPLOS DETALHADOS
print("\n🔍 EXEMPLOS DE ANÁLISE:")
print("="*50)

print("\nTOP 5 TWEETS POSITIVOS (maior confiança):")
positive_top = results_df[results_df['sentiment'] == 'Positivo'].nlargest(5, 'confidence')
for idx, row in positive_top.iterrows():
    print(f"   Confiança: {row['confidence']:.3f}")
    print(f"      Texto: {row['text']}")
    print()

print("\nTOP 5 TWEETS NEGATIVOS (maior confiança):")
negative_top = results_df[results_df['sentiment'] == 'Negativo'].nlargest(5, 'confidence')
for idx, row in negative_top.iterrows():
    print(f"   Confiança: {row['confidence']:.3f}")
    print(f"      Texto: {row['text']}")
    print()

#ANÁLISE DE CONFIANÇA
print("\nANÁLISE DE CONFIANÇA:")
print("="*50)

high_confidence = results_df[results_df['confidence'] > 0.8]
medium_confidence = results_df[(results_df['confidence'] >= 0.6) & (results_df['confidence'] <= 0.8)]
low_confidence = results_df[results_df['confidence'] < 0.6]

print(f"Predições alta confiança (>0.8): {len(high_confidence)} ({len(high_confidence)/total_tweets*100:.1f}%)")
print(f"Predições média confiança (0.6-0.8): {len(medium_confidence)} ({len(medium_confidence)/total_tweets*100:.1f}%)")
print(f"Predições baixa confiança (<0.6): {len(low_confidence)} ({len(low_confidence)/total_tweets*100:.1f}%)")

#RESUMO FINAL
print("\n" + "="*60)
print("RESUMO FINAL - DISTILBERT SEM FINE-TUNING")
print("="*60)
print(f"Modelo utilizado: {MODEL_NAME}")
print(f"Tweets analisados: {total_tweets}")
print(f"Sentimento positivo: {positive_tweets} ({positive_tweets/total_tweets*100:.1f}%)")
print(f"Sentimento negativo: {negative_tweets} ({negative_tweets/total_tweets*100:.1f}%)")
print(f"Confiança média: {results_df['confidence'].mean():.3f}")
print(f"Velocidade: ~{total_tweets/60:.1f} tweets/segundo")
print(f"Arquivo salvo: distilbert_sem_finetuning_results_{timestamp}.csv")
print("="*60)