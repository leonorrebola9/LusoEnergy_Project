"""Prevê se a hora seguinte será de baixo consumo."""
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# === AJUSTAR AO SEU DATASET ===
FICHEIRO = sys.argv[1] if len(sys.argv) > 1 else "dataset_tratado.csv"
COL_DATA = "Datetime"            # coluna com data e hora (AAAA-MM-DD HH:MM:SS)
COL_POT = "Global_active_power"  # em kW, sem normalização

df = pd.read_csv(FICHEIRO, parse_dates=[COL_DATA]).set_index(COL_DATA).sort_index()
# média horária; horas sem dados ficam vazias
h = pd.to_numeric(df[COL_POT], errors="coerce").resample("h").mean()

# Variáveis: só informação disponível antes da hora a prever
X = pd.DataFrame(index=h.index)
X["hora"] = h.index.hour
X["dia_semana"] = h.index.dayofweek
X["mes"] = h.index.month
for lag in (1, 2, 3, 24, 168):
    X[f"lag_{lag}h"] = h.shift(lag)
X["media_24h"] = h.shift(1).rolling(24, min_periods=18).mean()

dados = X.assign(consumo=h).dropna()

# Divisão temporal: primeiros 80% para treino, últimos 20% para teste
corte = int(len(dados) * 0.8)
treino, teste = dados.iloc[:corte], dados.iloc[corte:]

# Limiar calculado apenas no treino
limiar = treino["consumo"].quantile(0.25)
y_treino = (treino["consumo"] <= limiar).astype(int)
y_teste = (teste["consumo"] <= limiar).astype(int)

modelo = RandomForestClassifier(
    n_estimators=200, min_samples_leaf=5, class_weight="balanced",
    random_state=42, n_jobs=-1)
modelo.fit(treino[X.columns], y_treino)
previsto = modelo.predict(teste[X.columns])

# Regra simples de comparação: igual à mesma hora da semana anterior
base = (teste["lag_168h"] <= limiar).astype(int)

print(f"Limiar de baixo consumo: {limiar:.3f} kW")
for nome, p in (("Regra simples", base), ("Random Forest", previsto)):
    print(f"\n=== {nome} ===")
    print(classification_report(y_teste, p, target_names=["normal", "baixo"], digits=3))
    print(confusion_matrix(y_teste, p))

importancias = pd.Series(modelo.feature_importances_, index=X.columns)
print("\nImportância das variáveis:")
print(importancias.sort_values(ascending=False).round(3))

pd.DataFrame({"consumo_kW": teste["consumo"], "real_baixo": y_teste,
              "previsto_baixo": previsto}).to_csv("previsoes.csv")