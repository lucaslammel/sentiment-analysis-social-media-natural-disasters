import os
import re
import sys
import importlib
import torch

def get_imports_from_file(file_path):
    """Extrai nomes de módulos importados de um arquivo Python."""
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except Exception as e:
        print(f"[Aviso] Não foi possível ler {file_path}: {e}")
        return set()
    
    # captura "import X" ou "from X import Y"
    imports = re.findall(r'^\s*(?:from|import)\s+([a-zA-Z0-9_\.]+)', content, re.MULTILINE)
    cleaned = set(i.split('.')[0] for i in imports)
    return cleaned

def get_all_imports_from_dir(directory):
    """Percorre recursivamente todos os .py e retorna um conjunto de módulos usados."""
    all_imports = set()
    for root, _, files in os.walk(directory):
        for f in files:
            if f.endswith(".py"):
                path = os.path.join(root, f)
                all_imports |= get_imports_from_file(path)
    return all_imports

def get_versions(imports):
    """Obtém versões dos módulos importados, se disponíveis."""
    versions = {}
    for module in imports:
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, "__version__", "desconhecida")
            versions[module] = version
        except Exception:
            versions[module] = "não instalado"
    return versions

if __name__ == "__main__":
    print("=== Informações do Ambiente ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch disponível: {'Sim' if torch.cuda.is_available() else 'Não'}")
    print(f"Versão do PyTorch: {torch.__version__}")
    print(f"Versão da CUDA (PyTorch): {torch.version.cuda}")
    print("-" * 40)

    # Caminho do diretório com seu código
    project_dir = "."  # altere se necessário
    imports = get_all_imports_from_dir(project_dir)
    versions = get_versions(imports)

    print("=== Dependências utilizadas no projeto ===")
    for mod, ver in sorted(versions.items()):
        print(f"{mod}: {ver}")
