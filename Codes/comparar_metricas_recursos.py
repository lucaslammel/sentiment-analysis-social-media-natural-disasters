import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

"""
Script para Visualização e Comparação de Métricas de Recursos

Uso:
    python visualizar_metricas.py

Este script procura por arquivos JSON de métricas no diretório atual e gera:
1. Tabela comparativa em CSV
2. Gráficos de comparação
3. Relatório em texto
"""

def load_metrics_from_json(filepath):
    """Carrega métricas de um arquivo JSON"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f" Erro ao carregar {filepath}: {e}")
        return None

def find_metrics_files(directory='.', pattern='metricas_recursos_'):
    """Encontra todos os arquivos JSON de métricas no diretório"""
    metrics_files = []
    for file in Path(directory).glob(f'{pattern}*.json'):
        metrics_files.append(str(file))
    return sorted(metrics_files)

def extract_key_metrics(metrics_data, prefix=''):
    """Extrai métricas principais de um dicionário"""
    key_metrics = {}
    
    if 'duration_seconds' in metrics_data:
        key_metrics[f'{prefix}duration_s'] = metrics_data['duration_seconds']
        key_metrics[f'{prefix}duration_formatted'] = metrics_data.get('duration_formatted', 'N/A')
    
    if 'cpu_max' in metrics_data:
        key_metrics[f'{prefix}cpu_max_%'] = metrics_data['cpu_max']
        key_metrics[f'{prefix}cpu_avg_%'] = metrics_data['cpu_avg']
    
    if 'ram_used_gb_max' in metrics_data:
        key_metrics[f'{prefix}ram_max_gb'] = round(metrics_data['ram_used_gb_max'], 2)
        key_metrics[f'{prefix}ram_avg_gb'] = round(metrics_data['ram_used_gb_avg'], 2)
    
    if 'gpu_mem_allocated_gb_max' in metrics_data:
        key_metrics[f'{prefix}gpu_mem_max_gb'] = round(metrics_data['gpu_mem_allocated_gb_max'], 2)
        key_metrics[f'{prefix}gpu_mem_avg_gb'] = round(metrics_data['gpu_mem_allocated_gb_avg'], 2)
    
    if 'gpu_utilization_max' in metrics_data:
        key_metrics[f'{prefix}gpu_util_max_%'] = metrics_data['gpu_utilization_max']
        key_metrics[f'{prefix}gpu_util_avg_%'] = metrics_data['gpu_utilization_avg']
    
    if 'disk_read_mb_max' in metrics_data and 'disk_read_mb_min' in metrics_data:
        read_total = metrics_data['disk_read_mb_max'] - metrics_data['disk_read_mb_min']
        write_total = metrics_data['disk_write_mb_max'] - metrics_data['disk_write_mb_min']
        key_metrics[f'{prefix}disk_read_mb'] = round(read_total, 2)
        key_metrics[f'{prefix}disk_write_mb'] = round(write_total, 2)
    
    return key_metrics

def create_comparison_table(metrics_files):
    """Cria uma tabela comparativa de todas as execuções"""
    all_data = []
    
    for filepath in metrics_files:
        metrics = load_metrics_from_json(filepath)
        if not metrics:
            continue
        
        filename = Path(filepath).name
        row = {'arquivo': filename}
        
        # Informações gerais
        if 'dataset' in metrics:
            row['dataset'] = metrics['dataset']
        if 'dataset_analise' in metrics:
            row['dataset'] = metrics['dataset_analise']
        
        if 'total_records' in metrics:
            row['total_records'] = metrics['total_records']
        if 'total_records_val' in metrics:
            row['total_records'] = metrics['total_records_val']
        
        if 'accuracy' in metrics:
            row['accuracy'] = round(metrics['accuracy'], 4)
        if 'f1_score' in metrics:
            row['f1_score'] = round(metrics['f1_score'], 4)
        
        # Extrair métricas de cada fase
        for phase in ['vader', 'bert', 'loading', 'preprocessing', 'training', 'evaluation', 'global']:
            if phase in metrics and isinstance(metrics[phase], dict):
                phase_metrics = extract_key_metrics(metrics[phase], f'{phase}_')
                row.update(phase_metrics)
        
        all_data.append(row)
    
    if not all_data:
        print(" Nenhuma métrica encontrada!")
        return None
    
    df = pd.DataFrame(all_data)
    return df

def plot_comparison(df, output_dir='.'):
    """Gera gráficos comparativos"""
    if df is None or len(df) == 0:
        return
    
    # Configurar estilo
    sns.set_style("whitegrid")
    
    # 1. Comparação de tempo de execução
    time_cols = [col for col in df.columns if 'duration_s' in col and col != 'global_duration_s']
    if time_cols:
        fig, ax = plt.subplots(figsize=(12, 6))
        df_plot = df[['arquivo'] + time_cols].set_index('arquivo')
        df_plot.plot(kind='bar', ax=ax)
        ax.set_title('Comparação de Tempo de Execução por Fase', fontsize=14, fontweight='bold')
        ax.set_xlabel('Arquivo')
        ax.set_ylabel('Tempo (segundos)')
        ax.legend(title='Fase', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/comparacao_tempo.png', dpi=300, bbox_inches='tight')
        print(f" Gráfico salvo: comparacao_tempo.png")
        plt.close()
    
    # 2. Comparação de uso de RAM
    ram_cols = [col for col in df.columns if 'ram_max_gb' in col]
    if ram_cols:
        fig, ax = plt.subplots(figsize=(12, 6))
        df_plot = df[['arquivo'] + ram_cols].set_index('arquivo')
        df_plot.plot(kind='bar', ax=ax)
        ax.set_title('Comparação de Uso Máximo de RAM', fontsize=14, fontweight='bold')
        ax.set_xlabel('Arquivo')
        ax.set_ylabel('RAM (GB)')
        ax.legend(title='Fase', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/comparacao_ram.png', dpi=300, bbox_inches='tight')
        print(f" Gráfico salvo: comparacao_ram.png")
        plt.close()
    
    # 3. Comparação de uso de GPU (se disponível)
    gpu_cols = [col for col in df.columns if 'gpu_mem_max_gb' in col]
    if gpu_cols:
        fig, ax = plt.subplots(figsize=(12, 6))
        df_plot = df[['arquivo'] + gpu_cols].set_index('arquivo')
        df_plot.plot(kind='bar', ax=ax)
        ax.set_title('Comparação de Uso Máximo de GPU', fontsize=14, fontweight='bold')
        ax.set_xlabel('Arquivo')
        ax.set_ylabel('GPU Memory (GB)')
        ax.legend(title='Fase', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/comparacao_gpu.png', dpi=300, bbox_inches='tight')
        print(f" Gráfico salvo: comparacao_gpu.png")
        plt.close()
    
    # 4. Comparação de CPU
    cpu_cols = [col for col in df.columns if 'cpu_max_%' in col]
    if cpu_cols:
        fig, ax = plt.subplots(figsize=(12, 6))
        df_plot = df[['arquivo'] + cpu_cols].set_index('arquivo')
        df_plot.plot(kind='bar', ax=ax)
        ax.set_title('Comparação de Uso Máximo de CPU', fontsize=14, fontweight='bold')
        ax.set_xlabel('Arquivo')
        ax.set_ylabel('CPU (%)')
        ax.legend(title='Fase', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/comparacao_cpu.png', dpi=300, bbox_inches='tight')
        print(f" Gráfico salvo: comparacao_cpu.png")
        plt.close()
    
    # 5. Comparação de Acurácia (se disponível)
    if 'accuracy' in df.columns and 'f1_score' in df.columns:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        df_plot = df[['arquivo', 'accuracy']].set_index('arquivo')
        df_plot.plot(kind='bar', ax=ax1, legend=False, color='skyblue')
        ax1.set_title('Acurácia', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Arquivo')
        ax1.set_ylabel('Acurácia')
        ax1.set_ylim([0, 1])
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        df_plot = df[['arquivo', 'f1_score']].set_index('arquivo')
        df_plot.plot(kind='bar', ax=ax2, legend=False, color='lightcoral')
        ax2.set_title('F1-Score', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Arquivo')
        ax2.set_ylabel('F1-Score')
        ax2.set_ylim([0, 1])
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/comparacao_metricas_ml.png', dpi=300, bbox_inches='tight')
        print(f" Gráfico salvo: comparacao_metricas_ml.png")
        plt.close()

def generate_report(df, output_file='relatorio_metricas.txt'):
    """Gera um relatório em texto das métricas"""
    if df is None or len(df) == 0:
        return
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("RELATÓRIO COMPARATIVO DE MÉTRICAS DE RECURSOS\n")
        f.write("="*80 + "\n\n")
        
        for idx, row in df.iterrows():
            f.write(f"\n{'='*80}\n")
            f.write(f"ARQUIVO: {row['arquivo']}\n")
            f.write(f"{'='*80}\n")
            
            if 'dataset' in row:
                f.write(f"\n Dataset: {row['dataset']}\n")
            
            if 'total_records' in row:
                f.write(f"   Total de registros: {int(row['total_records']):,}\n")
            
            if 'accuracy' in row:
                f.write(f"\n Métricas de ML:\n")
                f.write(f"   Acurácia: {row['accuracy']:.4f}\n")
                f.write(f"   F1-Score: {row['f1_score']:.4f}\n")
            
            # Tempo de execução
            time_cols = [col for col in row.index if 'duration_formatted' in col]
            if time_cols:
                f.write(f"\n⏱  Tempo de Execução:\n")
                for col in time_cols:
                    phase = col.replace('_duration_formatted', '')
                    f.write(f"   {phase}: {row[col]}\n")
            
            # RAM
            ram_cols = [col for col in row.index if 'ram_max_gb' in col]
            if ram_cols:
                f.write(f"\n RAM (máximo):\n")
                for col in ram_cols:
                    phase = col.replace('_ram_max_gb', '')
                    f.write(f"   {phase}: {row[col]:.2f} GB\n")
            
            # GPU
            gpu_cols = [col for col in row.index if 'gpu_mem_max_gb' in col]
            if gpu_cols:
                f.write(f"\n GPU Memory (máximo):\n")
                for col in gpu_cols:
                    phase = col.replace('_gpu_mem_max_gb', '')
                    f.write(f"   {phase}: {row[col]:.2f} GB\n")
            
            # CPU
            cpu_cols = [col for col in row.index if 'cpu_max_%' in col]
            if cpu_cols:
                f.write(f"\n CPU (máximo):\n")
                for col in cpu_cols:
                    phase = col.replace('_cpu_max_%', '')
                    f.write(f"   {phase}: {row[col]:.2f}%\n")
    
    print(f" Relatório salvo: {output_file}")

def main():
    print("\n" + "="*80)
    print(" VISUALIZADOR DE MÉTRICAS DE RECURSOS")
    print("="*80)
    
    # Procurar arquivos de métricas
    print("\n Procurando arquivos JSON de métricas...")
    metrics_files = find_metrics_files()
    
    if not metrics_files:
        print(" Nenhum arquivo de métricas encontrado!")
        print("   Certifique-se de que os arquivos 'metricas_recursos_*.json' estão no diretório atual.")
        return
    
    print(f" Encontrados {len(metrics_files)} arquivo(s):")
    for f in metrics_files:
        print(f"   - {f}")
    
    # Criar tabela comparativa
    print("\n Criando tabela comparativa...")
    df = create_comparison_table(metrics_files)
    
    if df is not None:
        # Salvar CSV
        output_csv = 'comparacao_metricas.csv'
        df.to_csv(output_csv, index=False, encoding='utf-8')
        print(f" Tabela CSV salva: {output_csv}")
        
        # Gerar gráficos
        print("\n Gerando gráficos comparativos...")
        plot_comparison(df)
        
        # Gerar relatório em texto
        print("\n Gerando relatório em texto...")
        generate_report(df)
        
        # Mostrar resumo
        print("\n" + "="*80)
        print("RESUMO DAS MÉTRICAS")
        print("="*80)
        print("\nColunas disponíveis na tabela:")
        for col in df.columns:
            print(f"  - {col}")
        
        print("\n" + "="*80)
        print(" PROCESSAMENTO CONCLUÍDO COM SUCESSO!")
        print("="*80)
        print("\nArquivos gerados:")
        print("  1. comparacao_metricas.csv - Tabela completa")
        print("  2. comparacao_tempo.png - Gráfico de tempo")
        print("  3. comparacao_ram.png - Gráfico de RAM")
        print("  4. comparacao_gpu.png - Gráfico de GPU (se disponível)")
        print("  5. comparacao_cpu.png - Gráfico de CPU")
        print("  6. comparacao_metricas_ml.png - Gráfico de métricas ML (se disponível)")
        print("  7. relatorio_metricas.txt - Relatório detalhado")
        print("="*80 + "\n")

if __name__ == "__main__":
    main()
