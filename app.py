"""
app.py: interface gráfica do Sistema de Apoio à Decisão.

Como abrir:  streamlit run app.py
(abre no navegador, em http://localhost:8501)
"""
import streamlit as st

from dados import ESCOLARIDADE, STATUS_PAGAMENTO
from prever import METODOS, explicar, prever

st.set_page_config(page_title="SAD · Aumento de limite", page_icon="💳", layout="centered")

# ---------------------------------------------------------------------------
# Cabeçalho
# ---------------------------------------------------------------------------
st.title("💳 Aumento de limite do cartão")
st.caption("Sistema de Apoio à Decisão · classifica se o cliente vai pagar a próxima fatura "
           "ou ficar inadimplente. Base: UCI Default of Credit Card Clients (valores em NT$).")

# ---------------------------------------------------------------------------
# 1. Escolha do método
# ---------------------------------------------------------------------------
st.subheader("1. Método de classificação")
metodo = st.radio("Escolha o método", list(METODOS), horizontal=True,
                  label_visibility="collapsed")

# ---------------------------------------------------------------------------
# 2. Dados do cliente
# ---------------------------------------------------------------------------
st.subheader("2. Dados do cliente")
with st.form("dados_cliente"):
    col1, col2 = st.columns(2)
    with col1:
        limite = st.number_input("Limite atual do cartão (NT$)", min_value=0,
                                 value=50_000, step=10_000)
        idade = st.number_input("Idade", min_value=18, max_value=100, value=30, step=1)
        escolaridade = st.selectbox("Escolaridade", list(ESCOLARIDADE),
                                    format_func=ESCOLARIDADE.get, index=1)
        status = st.selectbox("Situação do último pagamento", list(STATUS_PAGAMENTO),
                              format_func=STATUS_PAGAMENTO.get, index=1)
    with col2:
        meses_atraso = st.number_input("Em quantos dos últimos 6 meses atrasou?",
                                       min_value=0, max_value=6, value=0, step=1)
        valor_fatura = st.number_input("Valor da última fatura (NT$)", value=0, step=1_000)
        valor_pago = st.number_input("Valor pago no último mês (NT$)", min_value=0,
                                     value=0, step=1_000)

    classificar = st.form_submit_button("Classificar cliente", type="primary",
                                        use_container_width=True)

# ---------------------------------------------------------------------------
# 3. Resultado
# ---------------------------------------------------------------------------
if classificar:
    # Validação simples: um cliente com atraso agora precisa ter pelo menos 1 mês de atraso
    if status >= 1 and meses_atraso == 0:
        st.error("Dados inconsistentes: a situação do último pagamento indica atraso, "
                 "mas 'meses com atraso' está 0. Corrija os campos e classifique de novo.")
        st.stop()

    cliente = {
        "limite": limite, "idade": idade, "meses_com_atraso": meses_atraso,
        "valor_fatura": valor_fatura, "valor_pago": valor_pago,
        "escolaridade": escolaridade, "status_ultimo_pagamento": status,
    }
    classe, risco = prever(cliente, metodo)

    st.subheader("3. Resultado")
    col_res, col_risco = st.columns([2, 1])
    with col_res:
        if classe == "Pagou":
            st.success(f"**Previsão: PAGA a próxima fatura**\n\n"
                       f"Recomendação: aumento de limite **pode ser liberado**.")
        else:
            st.error(f"**Previsão: INADIMPLENTE**\n\n"
                     f"Recomendação: **não liberar** aumento de limite.")
    with col_risco:
        st.metric("Pontuação de risco", f"{risco:.0%}")
        st.caption(f"Método: {metodo}")

    with st.expander("Por que o sistema decidiu isso?", expanded=True):
        frases = explicar(cliente, metodo)
        if metodo == "Árvore de Decisão":
            st.write("Caminho percorrido na árvore (pergunta por pergunta):")
            for i, frase in enumerate(frases, 1):
                st.write(f"{i}. {frase}")
            st.write(f"➜ Folha final: **{classe}**")
        else:
            st.write("Campos que mais pesaram na regressão logística "
                     "(comparando o cliente com a média da base):")
            for frase in frases:
                st.write(f"- {frase}")
        st.caption("A pontuação de risco serve para comparar clientes. Os modelos foram "
                   "treinados dando mais peso aos inadimplentes, então ela não é a "
                   "probabilidade real de calote. A decisão usa o corte de 50%.")
