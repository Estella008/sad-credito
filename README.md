# Sistema de Apoio à Decisão: aumento de limite do cartão de crédito

Projeto final de **Sistemas de Apoio à Decisão (2026)**.

O sistema classifica um cliente de cartão de crédito como **"vai pagar"** ou **"inadimplente"** (não paga a próxima fatura), para apoiar a decisão de **liberar ou não um aumento de limite**. A classificação pode ser feita com dois métodos, que são comparados entre si:

- **Árvore de Decisão**
- **Regressão Logística**

## Base de dados
**Default of Credit Card Clients**, do UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

São 30.000 clientes de um banco de Taiwan (abr–set/2005), com valores em dólares taiwaneses (NT$).

## Campos usados pelo sistema

| Campo | Coluna da UCI | Significado |
|---|---|---|
| `limite` | `LIMIT_BAL` | Limite do cartão (NT$) |
| `idade` | `AGE` | Idade em anos |
| `meses_com_atraso` | calculado de `PAY_0`…`PAY_6` | Em quantos dos últimos 6 meses houve atraso (0 a 6) |
| `valor_fatura` | `BILL_AMT1` | Valor da última fatura (NT$) |
| `valor_pago` | `PAY_AMT1` | Valor pago no último mês (NT$) |
| `escolaridade` | `EDUCATION` | 1 = pós-graduação, 2 = universidade, 3 = ensino médio, 4 = outros |
| `status_ultimo_pagamento` | `PAY_0` | −2 = não usou, −1 = pagou tudo, 0 = pagou o mínimo, 1/2/3 = meses de atraso (3 = 3 ou mais) |

Resposta (o que o sistema prevê): `default payment next month`, onde 1 = inadimplente e 0 = pagou.

## Estrutura

```
dados/                  base da UCI (.csv)
dados.py                carrega a base e monta os 7 campos
treinar.py              treina os dois modelos, avalia e salva
prever.py               classifica um cliente e explica a decisão
app.py                  interface gráfica (Streamlit)
modelos/                modelos treinados + regras da árvore em texto
casos_teste.csv         12 clientes para os testes manuais
```

## Como executar

```bash
pip install -r requirements.txt
python treinar.py     # treina e salva os modelos (só precisa rodar uma vez)
python prever.py      # (opcional) testa uma previsão pelo terminal
streamlit run app.py  # abre a interface gráfica no navegador
```

## Interface gráfica
O usuário escolhe o método (**Árvore de Decisão** ou **Regressão Logística**), preenche os 7 campos do cliente e clica em **Classificar cliente**. O sistema mostra:
- a previsão (paga / inadimplente) e a recomendação sobre o aumento de limite;
- a pontuação de risco;
- a explicação da decisão: o caminho de perguntas na árvore, ou os campos que mais pesaram na regressão.

## Resultados no conjunto de teste (6.000 clientes)

| Método | VP | FP | VN | FN | Precisão | Recall | F-Score |
|---|---|---|---|---|---|---|---|
| Regressão Logística | 718 | 722 | 3.951 | 609 | 0,499 | 0,541 | 0,519 |
| Árvore de Decisão | 830 | 1.080 | 3.593 | 497 | 0,435 | 0,625 | 0,513 |

## Tecnologias
Python · pandas · scikit-learn · joblib · Streamlit
