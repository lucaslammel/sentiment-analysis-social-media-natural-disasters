import pandas as pd
import spacy
import re

# 1. Carrega o modelo de português
nlp = spacy.load("pt_core_news_sm")

# Texto de exemplo
texto_exemplo = "O atendimento foi péssimo, a entrega demorou demais"

# Lematização
def lematizar_texto(texto):
    texto = texto.lower()
    texto = re.sub(r"[^\w\s]", "", texto)
    doc = nlp(texto)
    return [token.lemma_ for token in doc]

lemas = lematizar_texto(texto_exemplo)
print("Lemas:", lemas)

# Mostrar quais lemas estão no léxico
print("Lemas encontrados no léxico:")
for lema in lemas:
    if lema in polaridade_dict:
        print(f"  {lema} → {polaridade_dict[lema]}")
