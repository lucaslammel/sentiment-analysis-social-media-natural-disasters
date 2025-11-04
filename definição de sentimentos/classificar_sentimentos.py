import pandas as pd
import spacy
import re

nlp = spacy.load("pt_core_news_sm")

def lematizar_texto(texto):
    texto = texto.lower()
    texto = re.sub(r"http\S+", "", texto)
    texto = re.sub(r"[^\w\s]", "", texto)
    doc = nlp(texto)
    return [token.lemma_ for token in doc if not token.is_stop and token.lemma_.strip() != '']

df = pd.read_csv("resultado_pt.csv", encoding="latin1")
df['content'] = df['content'].astype(str)

lexico = pd.read_csv("lexico_v3.0.csv", header=None, names=["palavra","classe","polaridade","anotacao"], encoding="utf-8")
lexico["palavra"] = lexico["palavra"].str.lower()
polaridade_dict = dict(zip(lexico["palavra"], lexico["polaridade"]))

def rotular_sentimento(texto):
    lemas = lematizar_texto(texto)
    soma = 0
    for lema in lemas:
        if lema in polaridade_dict:
            soma += polaridade_dict[lema]
    if soma > 0:
        return 4  # positivo
    elif soma <= 0:
        return 0  # negativo

df["sentimento"] = df["content"].apply(rotular_sentimento)

df.to_csv("tweets_com_sentimento_pos_neg.csv", index=False)

print(df[["content", "sentimento"]].head(10))
