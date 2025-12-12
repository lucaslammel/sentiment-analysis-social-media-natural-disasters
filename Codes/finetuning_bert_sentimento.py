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
from sklearn.model_selection import train_test_split
import sys
import psutil
import time
import threading
from collections import defaultdict
import torch
import json
import re
from unicodedata import normalize

# ======================================================
# FUNÇÃO DE PRÉ-PROCESSAMENTO TEXTUAL
# ======================================================
def preprocess_text(text):
    """
    Pré-processamento textual completo para reduzir ruídos e padronizar entradas.
    
    Etapas:
    - Conversão para letras minúsculas
    - Remoção de URLs, menções e hashtags
    - Normalização de grafias (acentos e caracteres especiais)
    - Remoção de pontuação e símbolos especiais
    - Remoção de números
    - Remoção de espaços múltiplos
    """
    if not isinstance(text, str):
        return ""
    
    # Converter para minúsculas
    text = text.lower()
    
    # Remover URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remover menções (@usuario)
    text = re.sub(r'@\w+', '', text)
    
    # Remover hashtags (#hashtag) - mantém o texto, remove apenas o #
    text = re.sub(r'#', '', text)
    
    # Normalizar acentos e caracteres especiais (NFKD)
    text = normalize('NFKD', text).encode('ASCII', 'ignore').decode('ASCII')
    
    # Remover pontuação e símbolos especiais (mantém apenas letras e espaços)
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Remover números
    text = re.sub(r'\d+', '', text)
    
    # Remover espaços múltiplos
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
# MONITOR GLOBAL
# ======================================================
global_monitor = ResourceMonitor("PROCESSO COMPLETO")
global_monitor.start()

# ======================================================
# SELEÇÃO DO DATASET DE ANÁLISE
# ======================================================
print("\n" + "="*60)
print("SELEÇÃO DO DATASET PARA ANÁLISE (AVALIAÇÃO)")
print("="*60)
print("1 - training.1600000.processed.noemoticon.csv (Inglês - Sentiment140)")
print("2 - tweets_manual_label_pt.csv (Português - Manual)")
print("3 - tweets_portugues_formatado.csv (Português - Formatado)")
print("="*60)
print("NOTA: O treinamento será feito com NoThemeTweets.csv (não muda)")
print("="*60)

if len(sys.argv) > 1:
    dataset_choice = sys.argv[1]
else:
    dataset_choice = input("Digite o número do dataset de ANÁLISE (1, 2 ou 3): ").strip()

# ======================================================
# 1. Dataset de treino - NoThemeTweets.csv (FIXO)
# ======================================================
print("\n Carregando dataset de TREINAMENTO...")
loading_monitor = ResourceMonitor("CARREGAMENTO DE DADOS")
loading_monitor.start()

train_path = 'C:\\Programas\\Codes\\CSVs\\NoThemeTweets.csv'
df_train = pd.read_csv(train_path)
print(f"   Colunas do treino: {df_train.columns.tolist()}")
print(f"   Total de registros: {len(df_train)}")

# Mapear sentiment (string) para label (numérico)
# 'Negativo' -> 0, 'Positivo' -> 1
sentiment_map = {'Negativo': 0, 'Positivo': 1}
df_train['label'] = df_train['sentiment'].map(sentiment_map)

# Remover registros com sentiment inválido (se houver)
df_train = df_train.dropna(subset=['label']).copy()
df_train['label'] = df_train['label'].astype(int)

# Renomear coluna de texto para padronizar
df_train['review_text'] = df_train['tweet_text'].astype(str)

print(f"\n Distribuição original:")
print(f"   - Negativo: {(df_train['label'] == 0).sum()}")
print(f"   - Positivo: {(df_train['label'] == 1).sum()}")

# Balanceamento (igualar quantidade de ambas as classes)
min_count = min(df_train['label'].value_counts().values)
df_neg = df_train[df_train['label'] == 0].sample(n=min_count, random_state=42)
df_pos = df_train[df_train['label'] == 1].sample(n=min_count, random_state=42)
df_train_bal = pd.concat([df_neg, df_pos]).sample(frac=1, random_state=42).reset_index(drop=True)

# Limitar tamanho opcional (ajuste conforme necessário)
SAMPLE_SIZE = 500000  # Aumentado para aproveitar mais dados
df_train_bal = df_train_bal.sample(n=min(SAMPLE_SIZE, len(df_train_bal)), random_state=42).reset_index(drop=True)

df_train_bal['review_text'] = df_train_bal['review_text'].astype(str)
df_train_bal = df_train_bal[df_train_bal['review_text'].str.len() > 0].reset_index(drop=True)

# Aplicar pré-processamento textual
print("\n Aplicando pré-processamento no dataset de treino...")
df_train_bal['review_text'] = df_train_bal['review_text'].apply(preprocess_text)
df_train_bal = df_train_bal[df_train_bal['review_text'].str.len() > 0].reset_index(drop=True)
print(f"   {len(df_train_bal)} textos válidos após pré-processamento")

print(f"\n Dataset de treino+validação preparado: {len(df_train_bal)} registros")
print(f"   - Classe 0 (Negativo): {(df_train_bal['label'] == 0).sum()}")
print(f"   - Classe 1 (Positivo): {(df_train_bal['label'] == 1).sum()}")

# Dividir em treino (80%) e validação (20%)
from sklearn.model_selection import train_test_split

df_train_split, df_val_split = train_test_split(
    df_train_bal, 
    test_size=0.2, 
    random_state=42,
    stratify=df_train_bal['label']  # Mantém proporção de classes
)

print(f"\n Divisão treino/validação:")
print(f"   - Treino: {len(df_train_split)} registros")
print(f"   - Validação: {len(df_val_split)} registros")

# ======================================================
# 2. Dataset de análise (TESTE FINAL) - SELECIONÁVEL
# ======================================================
print(f"\n Carregando dataset de TESTE FINAL...")
base_path = 'C:\\Programas\\Codes\\CSVs\\'

if dataset_choice == '1':
    test_path = base_path + 'training.1600000.processed.noemoticon.csv'
    print(f"   Dataset: training.1600000.processed.noemoticon.csv")
    
    # Leitura do arquivo Sentiment140
    colunas = ["sentimento", "id", "date", "query", "user", "content"]
    df_test = pd.read_csv(test_path, encoding="latin-1", names=colunas, header=None)
    
    # Filtra apenas 0 e 4 e mapeia para 0/1
    df_test = df_test[df_test['sentimento'].isin([0, 4])].copy()
    df_test['label'] = df_test['sentimento'].map({0: 0, 4: 1})
    df_test['text'] = df_test['content'].astype(str)
    
elif dataset_choice == '2':
    test_path = base_path + 'tweets_manual_label_pt.csv'
    print(f"   Dataset: tweets_manual_label_pt.csv")
    
    # Leitura do arquivo manual português
    colunas = ["date","content","hashtags","like_count","rt_count","followers_count",
               "isVerified","language","coordinates","place","source","sentimento"]
    df_test = pd.read_csv(test_path, encoding='utf-8', on_bad_lines='skip', names=colunas, header=0)
    
    # Filtra apenas 0 e 4 e mapeia para 0/1
    df_test = df_test[df_test['sentimento'].isin([0, 4])].copy()
    df_test['label'] = df_test['sentimento'].map({0: 0, 4: 1})
    df_test['text'] = df_test['content'].astype(str)
    
elif dataset_choice == '3':
    test_path = base_path + 'tweets_portugues_formatado.csv'
    print(f"   Dataset: tweets_portugues_formatado.csv")
    
    # Leitura do arquivo formatado português
    colunas = ["sentimento", "id", "date", "query", "user", "content"]
    df_test = pd.read_csv(test_path, encoding="utf-8", names=colunas, header=None)
    
    # Filtra apenas 0 e 4 e mapeia para 0/1
    df_test = df_test[df_test['sentimento'].isin([0, 4])].copy()
    df_test['label'] = df_test['sentimento'].map({0: 0, 4: 1})
    df_test['text'] = df_test['content'].astype(str)
    
else:
    print(" Opção inválida! Execute novamente e escolha 1, 2 ou 3.")
    loading_monitor.stop()
    global_monitor.stop()
    sys.exit(1)

# Limpeza comum
df_test = df_test[df_test['text'].str.strip().str.len() > 0].reset_index(drop=True)

# Aplicar pré-processamento textual
print("\n Aplicando pré-processamento no dataset de teste...")
df_test['text'] = df_test['text'].apply(preprocess_text)
df_test = df_test[df_test['text'].str.len() > 0].reset_index(drop=True)
print(f"   {len(df_test)} textos válidos após pré-processamento")

print(f" Dataset de teste final preparado: {len(df_test)} registros")
print(f"   Distribuição das classes:")
print(df_test['label'].value_counts().to_dict())

loading_monitor.stop()

# ======================================================
# AMOSTRAGEM DO DATASET DE TESTE (OPCIONAL)
# ======================================================
USE_SAMPLE_TEST = False  # Altere para True para usar amostra menor
SAMPLE_SIZE_TEST = 10000

if USE_SAMPLE_TEST and len(df_test) > SAMPLE_SIZE_TEST:
    print(f"\n  Usando amostra de {SAMPLE_SIZE_TEST} registros para teste final")
    df_test = df_test.sample(n=SAMPLE_SIZE_TEST, random_state=42).reset_index(drop=True)
    print(f"   Total após amostragem: {len(df_test)} registros")
    print(f"   Distribuição: {df_test['label'].value_counts().to_dict()}")

# ======================================================
# 3. Conversão para HuggingFace Datasets
# ======================================================
print("\n Convertendo para formato HuggingFace...")
preprocessing_monitor = ResourceMonitor("PRÉ-PROCESSAMENTO")
preprocessing_monitor.start()

df_train_split['label'] = df_train_split['label'].astype(int)
df_val_split['label'] = df_val_split['label'].astype(int)
df_test['label'] = df_test['label'].astype(int)

train_hf = Dataset.from_pandas(df_train_split[['review_text', 'label']].rename(columns={'review_text': 'text'}))
val_hf = Dataset.from_pandas(df_val_split[['review_text', 'label']].rename(columns={'review_text': 'text'}))
test_hf = Dataset.from_pandas(df_test[['text', 'label']])

print(f" Datasets convertidos:")
print(f"   - Treino: {len(train_hf)} exemplos")
print(f"   - Validação: {len(val_hf)} exemplos")
print(f"   - Teste: {len(test_hf)} exemplos")

# ======================================================
# 4. Tokenização
# ======================================================
print("\n Tokenizando textos...")
model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(batch['text'], padding='max_length', truncation=True, max_length=128)

train_hf = train_hf.map(tokenize, batched=True)
val_hf = val_hf.map(tokenize, batched=True)
test_hf = test_hf.map(tokenize, batched=True)

print(" Tokenização concluída")

preprocessing_monitor.stop()

# ======================================================
# 5. Modelo - Carregar ou Treinar
# ======================================================
import os

# Definir caminho do modelo salvo
TRAINED_MODEL_PATH = "./mbert-finetuned"

# Verificar se modelo treinado já existe
if os.path.exists(TRAINED_MODEL_PATH) and os.path.exists(os.path.join(TRAINED_MODEL_PATH, "config.json")):
    print(f"\n Modelo treinado encontrado em: {TRAINED_MODEL_PATH}")
    print(" Carregando modelo já treinado...")
    
    model = AutoModelForSequenceClassification.from_pretrained(TRAINED_MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(TRAINED_MODEL_PATH)
    
    print(" Modelo treinado carregado com sucesso!")
    print(" (Para retreinar do zero, delete a pasta './mbert-finetuned-final')")
    
    SKIP_TRAINING = True
else:
    print(f"\n Modelo treinado não encontrado em: {TRAINED_MODEL_PATH}")
    print(" Carregando modelo base para treinar...")
    
    num_labels = 2
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=num_labels,
        ignore_mismatched_sizes=True
    )
    
    print(" Modelo base carregado")
    print(" Fine-tuning será executado...")
    
    SKIP_TRAINING = False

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
# 7. Treinamento (condicional)
# ======================================================
if not SKIP_TRAINING:
    print("\n" + "="*60)
    print("INICIANDO TREINAMENTO (FINE-TUNING)")
    print("="*60)
    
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
    print("\n Iniciando treinamento...")
    training_monitor = ResourceMonitor("TREINAMENTO (FINE-TUNING)")
    training_monitor.start()
    
    trainer.train()
    
    training_monitor.stop()
    print(" Treinamento concluído!")
    
    # ADICIONAR AQUI - Avaliação no conjunto de validação
    print("\n" + "="*60)
    print("AVALIAÇÃO NO CONJUNTO DE VALIDAÇÃO")
    print("="*60)
    
    val_results = trainer.evaluate(val_hf)
    
    print(f"\nResultados na Validação:")
    print(f"  Acurácia: {val_results['eval_accuracy']:.4f}")
    print(f"  F1-score: {val_results['eval_f1']:.4f}")
    print(f"  Loss: {val_results['eval_loss']:.4f}")
    
    # Gerar predições detalhadas para validação
    val_predictions = trainer.predict(val_hf)
    val_pred_labels = np.argmax(val_predictions.predictions, axis=1)
    val_true_labels = val_predictions.label_ids
    
    print("\n" + "="*60)
    print("RELATÓRIO DE CLASSIFICAÇÃO - VALIDAÇÃO")
    print("="*60)
    print(classification_report(val_true_labels, val_pred_labels, 
                                target_names=['Negativo (0)', 'Positivo (1)']))
    
    print("\n" + "="*60)
    print("MATRIZ DE CONFUSÃO - VALIDAÇÃO")
    print("="*60)
    cm_val = confusion_matrix(val_true_labels, val_pred_labels)
    cm_val_df = pd.DataFrame(cm_val,
                         index=['Real: Negativo (0)', 'Real: Positivo (1)'],
                         columns=['Pred: Negativo (0)', 'Pred: Positivo (1)'])
    print(cm_val_df)
    print("="*60)
    
    # Salvar modelo treinado    
    
    training_monitor.stop()
    print(" Treinamento concluído!")
    
    # Salvar modelo treinado
    print(f"\n Salvando modelo treinado em: {TRAINED_MODEL_PATH}")
    model.save_pretrained(TRAINED_MODEL_PATH)
    tokenizer.save_pretrained(TRAINED_MODEL_PATH)
    print(" Modelo salvo com sucesso!")
    
else:
    print("\n" + "="*60)
    print("TREINAMENTO PULADO - Usando modelo já treinado")
    print("="*60)
    
    # Criar trainer apenas para avaliação
    training_args = TrainingArguments(
        output_dir="./mbert-finetuned",
        per_device_eval_batch_size=8,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=val_hf,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

# ======================================================
# 8. Avaliação no dataset selecionado
# ======================================================
print("\n" + "="*60)
print(f"AVALIAÇÃO NO DATASET SELECIONADO (Opção {dataset_choice})")
print("="*60)

evaluation_monitor = ResourceMonitor("AVALIAÇÃO")
evaluation_monitor.start()

resultado = trainer.evaluate(test_hf)

print("\n RESULTADOS DA AVALIAÇÃO")
print("="*60)
print(f"Dataset: {test_path.split('\\')[-1]}")
print(f"Acurácia: {resultado['eval_accuracy']:.4f}")
print(f"F1-score: {resultado['eval_f1']:.4f}")
print("="*60)

# ======================================================
# 9. Relatório detalhado
# ======================================================
print("\n Gerando relatório detalhado...")
predictions = trainer.predict(test_hf)
pred_labels = np.argmax(predictions.predictions, axis=1)
true_labels = predictions.label_ids

evaluation_monitor.stop()

print("\n" + "="*60)
print("RELATÓRIO DE CLASSIFICAÇÃO")
print("="*60)
print(classification_report(true_labels, pred_labels, target_names=['Negativo (0)', 'Positivo (1)']))

print("\n" + "="*60)
print("MATRIZ DE CONFUSÃO")
print("="*60)
cm = confusion_matrix(true_labels, pred_labels)
cm_df = pd.DataFrame(cm,
                     index=['Real: Negativo (0)', 'Real: Positivo (1)'],
                     columns=['Pred: Negativo (0)', 'Pred: Positivo (1)'])
print(cm_df)

print("\n" + "="*60)
print("DISTRIBUIÇÃO DOS RÓTULOS")
print("="*60)
print("\nRótulos verdadeiros:")
print(pd.Series(true_labels).value_counts().sort_index().to_dict())

print("\nRótulos previstos:")
print(pd.Series(pred_labels).value_counts().sort_index().to_dict())

# ======================================================
# PARAR MONITORAMENTO GLOBAL
# ======================================================
global_monitor.stop()

# ======================================================
# RELATÓRIOS DE RECURSOS
# ======================================================
loading_monitor.print_summary()
preprocessing_monitor.print_summary()

if not SKIP_TRAINING:
    training_monitor.print_summary()

evaluation_monitor.print_summary()
global_monitor.print_summary()

# ======================================================
# 10. Salvamento dos resultados
# ======================================================
print("\n Salvando resultados...")

results_df = pd.DataFrame({
    'true_label': true_labels,
    'pred_label': pred_labels,
    'text': df_test['text'].iloc[:len(true_labels)].values
})

output_path = f'resultados_finetuning_nothemetweets_dataset_{dataset_choice}.csv'
results_df.to_csv(output_path, index=False, encoding='utf-8')
print(f" Resultados salvos em: {output_path}")

# Salvar métricas de recursos em JSON
metrics = {
    'dataset_treino': 'NoThemeTweets.csv',
    'dataset_analise': test_path.split('\\')[-1],
    'total_records_train': len(df_train_split) if not SKIP_TRAINING else 'N/A (modelo já treinado)',
    'total_records_val': len(df_val_split),
    'accuracy': float(resultado['eval_accuracy']),
    'f1_score': float(resultado['eval_f1']),
    'model_already_trained': SKIP_TRAINING,
    'loading': loading_monitor.get_summary(),
    'preprocessing': preprocessing_monitor.get_summary(),
    'evaluation': evaluation_monitor.get_summary(),
    'global': global_monitor.get_summary()
}

# Adicionar training e validation apenas se foi executado
if not SKIP_TRAINING:
    metrics['training'] = training_monitor.get_summary()
    metrics['validation_results'] = {  # ADICIONAR ESTE BLOCO
        'accuracy': float(val_results['eval_accuracy']),
        'f1_score': float(val_results['eval_f1']),
        'loss': float(val_results['eval_loss'])
    }

metrics_path = f'metricas_recursos_finetuning_nothemetweets_dataset_{dataset_choice}.json'
with open(metrics_path, 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=2, ensure_ascii=False)

print(f" Métricas de recursos salvas em: {metrics_path}")

print("\n" + "="*60)
print("PROCESSO CONCLUÍDO COM SUCESSO! ")
print("="*60)
print("="*60)