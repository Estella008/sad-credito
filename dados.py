"""
dados.py: carrega a base da UCI e monta os 7 campos do sistema.

Base: Default of Credit Card Clients (UCI Machine Learning Repository)
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
30.000 clientes de cartão de crédito de um banco de Taiwan (abr–set/2005).
Valores em dólares taiwaneses (NT$).
"""
from pathlib import Path

import pandas as pd

ARQUIVO_BASE = Path(__file__).parent / "dados" / "default_of_credit_card_clients.csv"

# Os 7 campos que o usuário preenche (e que os modelos usam)
CAMPOS_NUMERICOS = ["limite", "idade", "meses_com_atraso", "valor_fatura", "valor_pago"]
CAMPOS_CATEGORICOS = ["escolaridade", "status_ultimo_pagamento"]
CAMPOS = CAMPOS_NUMERICOS + CAMPOS_CATEGORICOS

# Significado dos códigos (útil para a interface e para o relatório)
ESCOLARIDADE = {1: "Pós-graduação", 2: "Universidade", 3: "Ensino médio", 4: "Outros"}
STATUS_PAGAMENTO = {
    -2: "Não usou o cartão",
    -1: "Pagou a fatura inteira",
    0: "Pagou só o mínimo (rotativo)",
    1: "1 mês de atraso",
    2: "2 meses de atraso",
    3: "3 ou mais meses de atraso",
}


def carregar_dados():
    """Lê a base da UCI e devolve (X, y).

    X: tabela com os 7 campos de cada cliente.
    y: resposta real, 1 = inadimplente, 0 = pagou.
    """
    df = pd.read_csv(ARQUIVO_BASE)

    colunas_status = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

    X = pd.DataFrame({
        # Limite do cartão (coluna LIMIT_BAL)
        "limite": df["LIMIT_BAL"],
        # Idade em anos (coluna AGE)
        "idade": df["AGE"],
        # Em quantos dos últimos 6 meses o cliente atrasou.
        # Calculado: conta os meses em que PAY_0..PAY_6 é maior que 0.
        "meses_com_atraso": (df[colunas_status] > 0).sum(axis=1),
        # Valor da última fatura (coluna BILL_AMT1)
        "valor_fatura": df["BILL_AMT1"],
        # Valor pago no último mês (coluna PAY_AMT1)
        "valor_pago": df["PAY_AMT1"],
        # Escolaridade (coluna EDUCATION). Os códigos 0, 5 e 6 não são
        # documentados pela UCI, então são agrupados em 4 ("Outros").
        "escolaridade": df["EDUCATION"].replace({0: 4, 5: 4, 6: 4}),
        # Situação do último pagamento (coluna PAY_0).
        # Atrasos de 3 meses ou mais viram 3 ("3 ou mais meses").
        "status_ultimo_pagamento": df["PAY_0"].clip(-2, 3),
    })

    y = df["default payment next month"]
    return X[CAMPOS], y
