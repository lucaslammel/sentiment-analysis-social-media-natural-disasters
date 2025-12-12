import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
import sys
import psutil
import time
import threading
from collections import defaultdict
import re
from unicodedata import normalize

# ======================================================
# FUNÇÃO DE PRÉ-PROCESSAMENTO TEXTUAL
# ======================================================
def preprocess_text(text):
    """
    Pré-processamento textual completo para reduzir ruídos e padronizar entradas.
    """
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = normalize('NFKD', text).encode('ASCII', 'ignore').decode('ASCII')
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# ======================================================
# CLASSE DE MONITORAMENTO DE RECURSOS
# ======================================================
class ResourceMonitor:
    def __init__(self, name="Monitor"):
        self.name = name
        self.monitoring = False
        self.stats = defaultdict(list)
        self.thread = None
        self.start_time = None
        self.end_time = None
        
    def _monitor(self):
        """Função interna que coleta métricas"""
        while self.monitoring:
            # CPU
            cpu_percent = psutil.cpu_percent(interval=0.5)
            self.stats['cpu'].append(cpu_percent)
            
            # RAM
            ram = psutil.virtual_memory()
            self.stats['ram_used_gb'].append(ram.used / (1024**3))
            self.stats['ram_percent'].append(ram.percent)
            
            # Disco (I/O)
            disk_io = psutil.disk_io_counters()
            self.stats['disk_read_mb'].append(disk_io.read_bytes / (1024**2))
            self.stats['disk_write_mb'].append(disk_io.write_bytes / (1024**2))
            
            # GPU (se disponível)
            if torch.cuda.is_available():
                try:
                    gpu_mem = torch.cuda.memory_allocated() / (1024**3)
                    gpu_mem_reserved = torch.cuda.memory_reserved() / (1024**3)
                    self.stats['gpu_mem_allocated_gb'].append(gpu_mem)
                    self.stats['gpu_mem_reserved_gb'].append(gpu_mem_reserved)
                    
                    # Utilização GPU (se nvidia-smi disponível)
                    try:
                        import pynvml
                        if not hasattr(self, 'nvml_initialized'):
                            pynvml.nvmlInit()
                            self.nvml_initialized = True
                            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                        
                        info = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
                        self.stats['gpu_utilization'].append(info.gpu)
                    except:
                        pass
                except:
                    pass
            
            time.sleep(0.5)
    
    def start(self):
        """Inicia o monitoramento"""
        self.monitoring = True
        self.start_time = time.time()
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self.thread.start()
        print(f" {self.name}: Monitoramento iniciado")
    
    def stop(self):
        """Para o monitoramento"""
        self.monitoring = False
        self.end_time = time.time()
        if self.thread:
            self.thread.join(timeout=2)
        print(f"⏹  {self.name}: Monitoramento finalizado")
    
    def get_duration(self):
        """Retorna duração em segundos"""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return 0
    
    def get_summary(self):
        """Retorna resumo das estatísticas"""
        summary = {
            'duration_seconds': self.get_duration(),
            'duration_formatted': self._format_duration(self.get_duration())
        }
        
        for key, values in self.stats.items():
            if len(values) > 0:
                summary[f'{key}_max'] = max(values)
                summary[f'{key}_avg'] = sum(values) / len(values)
                summary[f'{key}_min'] = min(values)
        
        return summary
    
    def _format_duration(self, seconds):
        """Formata duração em formato legível"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if hours > 0:
            return f"{hours}h {minutes}m {secs}s"
        elif minutes > 0:
            return f"{minutes}m {secs}s"
        else:
            return f"{secs}s"
    
    def print_summary(self):
        """Imprime resumo formatado"""
        summary = self.get_summary()
        
        print("\n" + "="*60)
        print(f" RELATÓRIO DE RECURSOS - {self.name}")
        print("="*60)
        print(f"⏱  Tempo de execução: {summary['duration_formatted']} ({summary['duration_seconds']:.2f}s)")
        print("\n--- CPU ---")
        if 'cpu_max' in summary:
            print(f"  Máximo: {summary['cpu_max']:.2f}%")
            print(f"  Média:  {summary['cpu_avg']:.2f}%")
        
        print("\n--- RAM ---")
        if 'ram_used_gb_max' in summary:
            print(f"  Máximo: {summary['ram_used_gb_max']:.2f} GB ({summary['ram_percent_max']:.2f}%)")
            print(f"  Média:  {summary['ram_used_gb_avg']:.2f} GB ({summary['ram_percent_avg']:.2f}%)")
        
        print("\n--- Disco (I/O) ---")
        if 'disk_read_mb_max' in summary and 'disk_read_mb_min' in summary:
            read_total = summary['disk_read_mb_max'] - summary['disk_read_mb_min']
            write_total = summary['disk_write_mb_max'] - summary['disk_write_mb_min']
            print(f"  Leitura total:  {read_total:.2f} MB")
            print(f"  Escrita total:  {write_total:.2f} MB")
        
        if torch.cuda.is_available() and 'gpu_mem_allocated_gb_max' in summary:
            print("\n--- GPU ---")
            print(f"  Memória alocada máxima:  {summary['gpu_mem_allocated_gb_max']:.2f} GB")
            print(f"  Memória alocada média:   {summary['gpu_mem_allocated_gb_avg']:.2f} GB")
            print(f"  Memória reservada máxima: {summary['gpu_mem_reserved_gb_max']:.2f} GB")
            print(f"  Memória reservada média:  {summary['gpu_mem_reserved_gb_avg']:.2f} GB")
            
            if 'gpu_utilization_max' in summary:
                print(f"  Utilização máxima: {summary['gpu_utilization_max']:.2f}%")
                print(f"  Utilização média:  {summary['gpu_utilization_avg']:.2f}%")
        
        print("="*60)

# ======================================================
# SELEÇÃO DO DATASET
# ======================================================
print("\n" + "="*60)
print("SELEÇÃO DO DATASET PARA ANÁLISE")
print("="*60)
print("1 - training.1600000.processed.noemoticon.csv (Inglês - Sentiment140)")
print("2 - tweets_manual_label_pt.csv (Português - Manual)")
print("3 - tweets_portugues_formatado.csv (Português - Formatado)")
print("="*60)

if len(sys.argv) > 1:
    dataset_choice = sys.argv[1]
else:
    dataset_choice = input("Digite o número do dataset (1, 2 ou 3): ").strip()

# ======================================================
# MONITOR GLOBAL
# ======================================================
global_monitor = ResourceMonitor("ANÁLISE COMPLETA")
global_monitor.start()

# ======================================================
# CONFIGURAÇÃO DOS CAMINHOS E LEITURA
# ======================================================
base_path = 'C:\\Programas\\Codes\\CSVs\\'

if dataset_choice == '1':
    file_path = base_path + 'training.1600000.processed.noemoticon.csv'
    print(f"\n Carregando: training.1600000.processed.noemoticon.csv")
    
    # Leitura do arquivo Sentiment140
    colunas = ["sentimento", "id", "date", "query", "user", "content"]
    df = pd.read_csv(file_path, encoding="latin-1", names=colunas, header=None)
    
    # Mantém apenas os rótulos válidos (0 e 4)
    df = df[df["sentimento"].isin([0, 4])].reset_index(drop=True)
    
elif dataset_choice == '2':
    file_path = base_path + 'tweets_manual_label_pt.csv'
    print(f"\n Carregando: tweets_manual_label_pt.csv")
    
    # Leitura do arquivo manual português
    colunas = ["date","content","hashtags","like_count","rt_count","followers_count",
               "isVerified","language","coordinates","place","source","sentimento"]
    df = pd.read_csv(file_path, encoding="utf-8", on_bad_lines='skip', names=colunas, header=0)
    
    # Mantém apenas os rótulos válidos
    df = df[df["sentimento"].isin([0, 4])].reset_index(drop=True)
    
elif dataset_choice == '3':
    file_path = base_path + 'tweets_portugues_formatado.csv'
    print(f"\n Carregando: tweets_portugues_formatado.csv")
    
    # Leitura do arquivo formatado português
    colunas = ["sentimento", "id", "date", "query", "user", "content"]
    df = pd.read_csv(file_path, encoding="utf-8", names=colunas, header=None)
    
    # Mantém apenas os rótulos válidos (0 e 4)
    df = df[df["sentimento"].isin([0, 4])].reset_index(drop=True)
    
else:
    print(" Opção inválida! Execute novamente e escolha 1, 2 ou 3.")
    global_monitor.stop()
    sys.exit(1)

# ======================================================
# PROCESSAMENTO COMUM
# ======================================================
# Mapeia os valores numéricos para rótulos textuais
target_map = {0: "negative", 4: "positive"}
df["true_sentiment"] = df["sentimento"].map(target_map)

# Apenas textos válidos
df["content"] = df["content"].astype(str)
df = df[df["content"].str.strip().str.len() > 0].reset_index(drop=True)

print(f" Dataset carregado: {len(df)} registros")
print(f"   - Negativos: {(df['sentimento'] == 0).sum()}")
print(f"   - Positivos: {(df['sentimento'] == 4).sum()}")

# ======================================================
# PRÉ-PROCESSAMENTO TEXTUAL
# ======================================================
print("\n Aplicando pré-processamento textual...")
print("   - Conversão para minúsculas")
print("   - Remoção de URLs, menções, hashtags")
print("   - Normalização de caracteres especiais")
print("   - Remoção de pontuação e números")

df["content"] = df["content"].apply(preprocess_text)
df = df[df["content"].str.len() > 0].reset_index(drop=True)

print(f" Pré-processamento concluído: {len(df)} textos válidos")

# ======================================================
# AMOSTRAGEM OPCIONAL (para testes rápidos)
# ======================================================
USE_SAMPLE = False  # Altere para True se quiser testar com amostra menor
SAMPLE_SIZE = 50000

if USE_SAMPLE and len(df) > SAMPLE_SIZE * 2:
    print(f"\n  Usando amostra de {SAMPLE_SIZE*2} registros para teste rápido")
    df = pd.concat([
        df[df["sentimento"] == 0].sample(min(SAMPLE_SIZE, (df["sentimento"] == 0).sum()), random_state=42),
        df[df["sentimento"] == 4].sample(min(SAMPLE_SIZE, (df["sentimento"] == 4).sum()), random_state=42)
    ]).reset_index(drop=True)
    print(f"   Total após amostragem: {len(df)} registros")

# ======================================================
# ANÁLISE DE SENTIMENTO COM VADER
# ======================================================
print("\n Iniciando análise com VADER...")
vader_monitor = ResourceMonitor("VADER")
vader_monitor.start()

vader_analyzer = SentimentIntensityAnalyzer()

def vader_sentiment(text):
    try:
        score = vader_analyzer.polarity_scores(text)['compound']
        return 'positive' if score > 0 else 'negative'
    except:
        return 'error'

tqdm.pandas(desc="Analisando com VADER")
df['vader_sentiment'] = df["content"].progress_apply(vader_sentiment)

vader_monitor.stop()

# ======================================================
# CONFIGURAÇÃO DO MODELO BERT MULTILÍNGUE
# ======================================================
print("\n Configurando modelo BERT...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"   Usando dispositivo: {device}")

model_name = "nlptown/bert-base-multilingual-uncased-sentiment"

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
print("\n Iniciando análise com BERT...")
bert_monitor = ResourceMonitor("BERT")
bert_monitor.start()

texts = df["content"].astype(str).tolist()
df['bert_sentiment'] = bert_sentiment(texts, batch_size=16)

bert_monitor.stop()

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
print("\n" + "="*60)
print("RESULTADOS DA ANÁLISE")
print("="*60)

print("\n==================== VADER ====================")
print(classification_report(df_bin["true_sentiment"], df_bin["vader_sentiment"], digits=4, zero_division=0))
print(f"Acurácia VADER: {accuracy_score(df_bin['true_sentiment'], df_bin['vader_sentiment']):.4f}")

print("\n==================== BERT ====================")
print(classification_report(df_bin["true_sentiment"], df_bin["bert_sentiment_bin"], digits=4, zero_division=0))
print(f"Acurácia BERT: {accuracy_score(df_bin['true_sentiment'], df_bin['bert_sentiment_bin']):.4f}")

# ======================================================
# VISUALIZAÇÃO
# ======================================================
#print("\n Gerando visualizações...")
#plt.figure(figsize=(10,4))
#
#plt.subplot(1,3,1)
#sns.countplot(x='true_sentiment', data=df_bin, order=['positive','negative'], palette='Blues')
#plt.title("Sentimento real (ground truth)")
#plt.xticks(rotation=45)
#
#plt.subplot(1,3,2)
#sns.countplot(x='vader_sentiment', data=df_bin, order=['positive','negative'], palette='viridis')
#plt.title("Distribuição VADER")
#plt.xticks(rotation=45)
#
#plt.subplot(1,3,3)
#sns.countplot(x='bert_sentiment_bin', data=df_bin, order=['positive','negative'], palette='magma')
#plt.title("Distribuição BERT")
#plt.xticks(rotation=45)
#
#plt.tight_layout()
#plt.savefig(f'/analise_dataset_{dataset_choice}.png', dpi=300, bbox_inches='tight')
#print(f" Gráfico salvo: analise_dataset_{dataset_choice}.png")
#plt.show()

# ======================================================
# RESUMO FINAL
# ======================================================
print("\n" + "="*60)
print("RESUMO FINAL")
print("="*60)
print(f"Dataset analisado: {file_path.split('\\')[-1]}")
print(f"Total original: {len(df)}")
print(f"Após filtro true_sentiment: {df['true_sentiment'].isin(['positive', 'negative']).sum()}")
print(f"Após filtro vader_sentiment: {df['vader_sentiment'].isin(['positive', 'negative']).sum()}")
print(f"Após filtro bert_sentiment_bin: {df['bert_sentiment_bin'].isin(['positive', 'negative']).sum()}")
print(f"Total final (df_bin): {len(df_bin)}")
print("="*60)

# ======================================================
# PARAR MONITORAMENTO GLOBAL
# ======================================================
global_monitor.stop()

# ======================================================
# RELATÓRIOS DE RECURSOS
# ======================================================
vader_monitor.print_summary()
bert_monitor.print_summary()
global_monitor.print_summary()

# ======================================================
# SALVAR RESULTADOS E MÉTRICAS
# ======================================================
output_path = f'/resultados_dataset_{dataset_choice}.csv'
df_bin.to_csv(output_path, index=False, encoding='utf-8')
print(f"\n Resultados salvos em: {output_path}")

# Salvar métricas de recursos em JSON
import json

metrics = {
    'dataset': file_path.split('\\')[-1],
    'total_records': len(df),
    'vader': vader_monitor.get_summary(),
    'bert': bert_monitor.get_summary(),
    'global': global_monitor.get_summary()
}

metrics_path = f'/metricas_recursos_dataset_{dataset_choice}.json'
with open(metrics_path, 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=2, ensure_ascii=False)

print(f" Métricas de recursos salvas em: {metrics_path}")

print("\n" + "="*60)
print("ANÁLISE CONCLUÍDA COM SUCESSO! ")
print("="*60)