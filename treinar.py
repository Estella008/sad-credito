"""
treinar.py: treina a Árvore de Decisão e a Regressão Logística.

Passos:
  1. Carrega os dados (dados.py).
  2. Separa 80% para TREINO e 20% para TESTE.
  3. Treina os dois modelos (fit).
  4. Avalia os dois no conjunto de teste.
  5. Salva os modelos na pasta modelos/.
  6. Sorteia 12 clientes do teste para os testes manuais.

Como rodar:  python treinar.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from dados import CAMPOS_CATEGORICOS, CAMPOS_NUMERICOS, carregar_dados

SEED = 42  # semente fixa: o sorteio e o treino dão sempre o mesmo resultado
PASTA = Path(__file__).parent
PASTA_MODELOS = PASTA / "modelos"


def criar_regressao_logistica():
    """Regressão Logística.

    - Os números são padronizados (StandardScaler) para ficarem na mesma escala.
    - As categorias viram colunas 0/1 (OneHotEncoder).
    - class_weight="balanced" dá mais peso aos inadimplentes, que são minoria (22%).
    """
    return Pipeline([
        ("preparo", ColumnTransformer([
            ("numeros", StandardScaler(), CAMPOS_NUMERICOS),
            ("categorias", OneHotEncoder(handle_unknown="ignore"), CAMPOS_CATEGORICOS),
        ])),
        ("modelo", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])


def criar_arvore_decisao():
    """Árvore de Decisão.

    - Não precisa padronizar: a árvore só compara cada valor com um corte.
    - As categorias viram colunas 0/1 (OneHotEncoder).
    - class_weight="balanced" dá mais peso aos inadimplentes.
    """
    return Pipeline([
        ("preparo", ColumnTransformer([
            ("numeros", "passthrough", CAMPOS_NUMERICOS),
            ("categorias", OneHotEncoder(handle_unknown="ignore"), CAMPOS_CATEGORICOS),
        ])),
        ("modelo", DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
    ])


def avaliar(nome, modelo, X_teste, y_teste):
    """Mostra VP, FP, VN, FN, precisão, recall e F-Score no conjunto de teste."""
    previsto = modelo.predict(X_teste)
    vn, fp, fn, vp = confusion_matrix(y_teste, previsto).ravel()
    print(f"\n===== {nome} =====")
    print(f"VP = {vp}  |  FP = {fp}  |  VN = {vn}  |  FN = {fn}")
    print(f"Precisão = {precision_score(y_teste, previsto):.3f}  |  "
          f"Recall = {recall_score(y_teste, previsto):.3f}  |  "
          f"F-Score = {f1_score(y_teste, previsto):.3f}")


def main():
    PASTA_MODELOS.mkdir(exist_ok=True)

    # 1. Carregar os dados
    X, y = carregar_dados()
    print(f"Base: {len(X):,} clientes, {y.mean():.1%} inadimplentes")

    # 2. Separar treino (80%) e teste (20%).
    #    stratify=y mantém a mesma proporção de inadimplentes nos dois grupos.
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Treino: {len(X_treino):,} clientes  |  Teste: {len(X_teste):,} clientes")

    # 3. Treinar os modelos.
    #    O GridSearchCV testa algumas configurações com validação cruzada
    #    (5 partes do treino) e fica com a melhor.
    validacao = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    busca_log = GridSearchCV(
        criar_regressao_logistica(),
        {"modelo__C": [0.01, 0.1, 1, 10]},   # C = força da regularização
        scoring="roc_auc", cv=validacao)
    busca_log.fit(X_treino, y_treino)        # <-- TREINO da Regressão Logística
    regressao = busca_log.best_estimator_

    busca_arv = GridSearchCV(
        criar_arvore_decisao(),
        {"modelo__max_depth": [3, 4, 5, 6],          # profundidade máxima (poda)
         "modelo__min_samples_leaf": [50, 100, 200]},  # mínimo de clientes por folha
        scoring="roc_auc", cv=validacao)
    busca_arv.fit(X_treino, y_treino)        # <-- TREINO da Árvore de Decisão
    arvore = busca_arv.best_estimator_

    profundidade = busca_arv.best_params_["modelo__max_depth"]
    folhas = arvore.named_steps["modelo"].get_n_leaves()
    print(f"Árvore escolhida: profundidade {profundidade}, {folhas} folhas")

    # 4. Avaliar no conjunto de teste
    avaliar("REGRESSÃO LOGÍSTICA", regressao, X_teste, y_teste)
    avaliar("ÁRVORE DE DECISÃO", arvore, X_teste, y_teste)

    # 5. Salvar os modelos treinados
    joblib.dump(regressao, PASTA_MODELOS / "regressao_logistica.joblib")
    joblib.dump(arvore, PASTA_MODELOS / "arvore_decisao.joblib")

    # Regras da árvore em texto (para o relatório e a apresentação)
    nomes = [n.split("__", 1)[1] for n in arvore.named_steps["preparo"].get_feature_names_out()]
    regras = export_text(arvore.named_steps["modelo"], feature_names=nomes, decimals=1)
    regras = regras.replace("class: 0", "PAGOU").replace("class: 1", "INADIMPLENTE")
    (PASTA_MODELOS / "regras_arvore.txt").write_text(regras, encoding="utf-8")

    # 6. Sortear 12 clientes do TESTE para os testes manuais:
    #    6 que pagaram e 6 inadimplentes, em ordem embaralhada.
    casos = pd.concat([
        X_teste[y_teste == 0].sample(6, random_state=SEED),
        X_teste[y_teste == 1].sample(6, random_state=SEED),
    ]).sample(frac=1, random_state=SEED)
    casos["resposta_real"] = y_teste.loc[casos.index].map({0: "Pagou", 1: "Inadimplente"})
    casos.insert(0, "caso", range(1, 13))
    casos.to_csv(PASTA / "casos_teste.csv", index=False)

    print("\nModelos salvos em modelos/  |  12 casos de teste salvos em casos_teste.csv")


if __name__ == "__main__":
    main()
