"""
prever.py: usa um modelo já treinado para classificar um cliente.

A interface gráfica (app.py) chama as funções prever() e explicar().
Também dá para testar pelo terminal:  python prever.py
"""
import math
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from dados import CAMPOS, CAMPOS_NUMERICOS, ESCOLARIDADE, STATUS_PAGAMENTO

PASTA_MODELOS = Path(__file__).parent / "modelos"

METODOS = {
    "Árvore de Decisão": "arvore_decisao.joblib",
    "Regressão Logística": "regressao_logistica.joblib",
}


@lru_cache(maxsize=None)
def carregar_modelo(metodo):
    """Carrega do arquivo o modelo treinado (só na primeira vez; depois fica em memória)."""
    return joblib.load(PASTA_MODELOS / METODOS[metodo])


def _tabela(cliente):
    """O modelo espera uma tabela (DataFrame) com os campos na ordem certa."""
    return pd.DataFrame([cliente])[CAMPOS]


def prever(cliente, metodo):
    """Classifica um cliente.

    cliente: dicionário com os 7 campos, por exemplo:
        {"limite": 50000, "idade": 30, "meses_com_atraso": 0,
         "valor_fatura": 10000, "valor_pago": 2000,
         "escolaridade": 2, "status_ultimo_pagamento": -1}
    metodo: "Árvore de Decisão" ou "Regressão Logística"

    Devolve (classe, risco):
        classe: "Inadimplente" ou "Pagou"
        risco: pontuação de risco de 0 a 1 (quanto maior, mais arriscado)
    """
    modelo = carregar_modelo(metodo)
    entrada = _tabela(cliente)
    classe = modelo.predict(entrada)[0]           # 0 = pagou, 1 = inadimplente
    risco = modelo.predict_proba(entrada)[0, 1]   # pontuação de risco
    return ("Inadimplente" if classe == 1 else "Pagou"), risco


def _nomes_dos_campos(modelo):
    """Nomes das colunas depois do preparo (ex.: 'escolaridade_2')."""
    return [n.split("__", 1)[1] for n in modelo.named_steps["preparo"].get_feature_names_out()]


ROTULOS = {
    "limite": "Limite", "idade": "Idade", "meses_com_atraso": "Meses com atraso",
    "valor_fatura": "Valor da fatura", "valor_pago": "Valor pago",
    "escolaridade": "Escolaridade", "status_ultimo_pagamento": "Último pagamento",
}


def _numero(n):
    """Formata número no padrão brasileiro: 45000 -> 45.000"""
    return f"{n:,.0f}".replace(",", ".")


def _categoria(nome_coluna):
    """'escolaridade_2' -> ('Escolaridade', 'Universidade')"""
    campo, codigo = nome_coluna.rsplit("_", 1)
    significado = (ESCOLARIDADE if campo == "escolaridade" else STATUS_PAGAMENTO)[int(codigo)]
    return ROTULOS[campo], significado


def explicar(cliente, metodo):
    """Explica a decisão em uma lista de frases.

    Árvore de Decisão: o caminho de perguntas que o cliente percorreu.
    Regressão Logística: os campos que mais pesaram (peso x valor).
    """
    modelo = carregar_modelo(metodo)
    entrada = modelo.named_steps["preparo"].transform(_tabela(cliente))
    nomes = _nomes_dos_campos(modelo)

    if metodo == "Árvore de Decisão":
        arvore = modelo.named_steps["modelo"]
        t = arvore.tree_
        caminho = []
        for no in arvore.decision_path(entrada).indices:
            if t.children_left[no] == -1:   # chegou numa folha
                continue
            nome, corte = nomes[t.feature[no]], t.threshold[no]
            passou_corte = entrada[0, t.feature[no]] > corte
            if nome in CAMPOS_NUMERICOS:
                # todos os campos são números inteiros: "≤ 0.5" vira "≤ 0" e "> 0.5" vira "≥ 1"
                limite_inteiro = math.floor(corte)
                texto = (f"≥ {_numero(limite_inteiro + 1)}" if passou_corte
                         else f"≤ {_numero(limite_inteiro)}")
                caminho.append(f"{ROTULOS[nome]} {texto}")
            else:
                campo, significado = _categoria(nome)
                caminho.append(f"{campo} {'=' if passou_corte else '≠'} {significado}")
        return caminho

    # Regressão Logística: contribuição de cada campo = peso x valor (padronizado).
    # Para campos numéricos, o valor padronizado compara o cliente com a média da base.
    pesos = modelo.named_steps["modelo"].coef_[0]
    frases = []
    for i in sorted(range(len(nomes)), key=lambda i: -abs(entrada[0, i] * pesos[i])):
        contribuicao = entrada[0, i] * pesos[i]
        if abs(contribuicao) < 0.05 or len(frases) == 4:
            continue
        efeito = "aumentou o risco" if contribuicao > 0 else "diminuiu o risco"
        nome = nomes[i]
        if nome in CAMPOS_NUMERICOS:
            posicao = "acima" if entrada[0, i] > 0 else "abaixo"
            frases.append(f"{ROTULOS[nome]} = {_numero(cliente[nome])} ({posicao} da média) → {efeito}")
        else:
            campo, significado = _categoria(nome)
            frases.append(f"{campo}: {significado} → {efeito}")
    return frases


if __name__ == "__main__":
    # Exemplo para testar pelo terminal (não é um dos 12 casos de teste)
    exemplo = {"limite": 50000, "idade": 30, "meses_com_atraso": 0,
               "valor_fatura": 10000, "valor_pago": 2000,
               "escolaridade": 2, "status_ultimo_pagamento": -1}
    for metodo in METODOS:
        classe, risco = prever(exemplo, metodo)
        print(f"{metodo}: {classe} (risco {risco:.0%})")
        for frase in explicar(exemplo, metodo):
            print("   -", frase)
