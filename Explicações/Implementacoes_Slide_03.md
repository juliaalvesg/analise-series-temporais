Slide 03 - Conceitos de Series Temporais

O que este slide cobre

1. Series Estacionarias

Uma serie estacionaria e aquela onde a media (μ) e a variancia (σ²) 
se mantem constantes durante o tempo.

Caracteristicas:
- Media constante ao longo do tempo
- Variancia constante
- Sem tendencia, ciclos ou comportamento erratico
- Oscila em torno de uma media fixa

Series nao-estacionarias:
- Tendem a ter tendencia ou sazonalidade
- Nao oscilam em torno de uma media fixa
- A media muda ao longo do tempo

Conversao para estacionariedade:
- Aplicar transformacoes: diferenciacao, box-cox, logs
- Antes de usar ARIMA, SARIMA ou modelos que exigem estacionariedade

Testes para verificar estacionariedade:
- Dickey-Fuller (ADF)
- Kwiatkowski-Phillips-Schmidt-Shin (KPSS)

2. Componentes de uma Serie Temporal

Uma serie temporal (ST) possui algumas componentes basicas:

Tendencia (Tt): Aumento ou reducao dos valores ao longo do tempo
- Movimento ascendente ou descendente
- Caracteriza tendencia de longo prazo
- Pode ser linear, exponencial ou em degraus

Sazonalidade (St): Padroes que ocorrem em intervalos fixos
- Padrao que se repete regularmente
- Exemplo: vendas maiores no final do ano
- Ciclo fixo e previsivel

Ciclo (Ct): Aumento ou reducao sem intervalos fixos
- Diferente de sazonalidade por nao ter intervalo fixo
- Frequencia variavel
- Exemplo: ciclos economicos

Erro (εt): Variacoes aleatorias nao explicadas
- Ruido aleatorio nao sistematico
- Impossivel de prever

Formula geral:
Serie temporal = (Tendencia ou (Sazonalidade ou Ciclo)) + Erro

3. Correlacao

Coeficiente de Correlacao de Pearson (r):

Mede a forca e a direcao da relacao entre duas variaveis aleatorias.

Intervalo: -1 a +1
- +1.0: Correlacao positiva perfeita
- +0.8: Correlacao positiva forte
- +0.6: Correlacao positiva moderada
- +0.25: Correlacao positiva fraca
- 0.0: Nenhuma correlacao
- -0.25: Correlacao negativa fraca
- -0.6: Correlacao negativa moderada
- -0.8: Correlacao negativa forte
- -1.0: Correlacao negativa perfeita

Coeficiente de determinacao (R²):

R² = 1 - (RSS / TSS)
- RSS: Soma dos quadrados dos residuos
- TSS: Soma total dos quadrados

Significa quanto o modelo consegue explicar os valores.
Varia entre 0 e 1, sempre positivo.
Quanto maior, melhor o modelo.

4. Autocorrelacao

ACF (Autocorrelation Function):

Relacao da variavel com ela mesma em tempos diferentes.

Avalia a relacao entre um valor da serie (Xt) e suas versoes 
defasadas (Xt-1, valores anteriores).

Valores entre -1 e 1:
- 0 = Ausencia de autocorrelacao
- Positivo = Valores altos tendem a ser seguidos de valores altos
- Negativo = Valores altos tendem a ser seguidos de valores baixos

PACF (Autocorrelacao Parcial):

Mede a correlacao entre uma serie temporal estacionaria e seus valores 
defasados (lags).

Remove o efeito das defasagens intermediarias para obter a correlacao 
direta e mais precisa entre duas observacoes em diferentes pontos no tempo.

Ferramenta util para identificar a ordem de modelos autorregressivos (AR).

5. Residuos, Valor Ajustado e Erro

Valor ajustado (previsto):
- Estimativa da variavel dependente dada pelo modelo de regressao
- Notacao: Ŷ = β0 + β1*X
- E a previsao do modelo para X

Residual (pratico):
- Diferenca entre o valor real (Y) e o valor ajustado (Ŷ)
- ε = Y - Ŷ
- Sao os erros do modelo estimado
- Usados para diagnostico e validacao do modelo

Erro (teorico):
- Diferenca entre o valor real (Y) e o valor esperado pelo modelo (μy)
- ε = Y - (β0 + β1*X)
- Conceito teorico nao observavel
- Fundamental para pressupostos como normalidade e homocedasticidade

Residuo branco:
- Serie de residuos completamente aleatoria
- Sem autocorrelacao
- Media zero
- Variancia constante
- Indica um modelo bem ajustado

6. Data Drift

O que e:

Data drift ocorre quando os dados de entrada mudam ao longo do tempo.
Modelos de Machine Learning quebram repetinamente e se tornam obsoletos.

Caracteristicas:
- Os dados de entrada mudam
- A distribuicao das variaveis muda
- A relacao entre entradas e saida pode mudar

Causas:

Mudanca na distribuicao estatistica:
- Mudancas sazonais ou de tendencia

Informacao atrasada ou rara:
- Se os valores-alvo verdadeiros atrasam, o modelo fica impreciso

Erros no modelo:
- Preciso avaliar se o problema e o modelo ou os dados

Concepto Drift:

Diferente de data drift.
Data drift = mudanca nas estatisticas dos dados de entrada P(X)
Concepto drift = mudanca na relacao entre entradas e saida P(y|X)

Monitorar a relacao entre entradas e saida ajuda a revelar erros nos 
dados-alvo.

Data drift esta mais relacionado a governanca de modelos em producao.

Como usar

1. Instale as dependencias:
pip install numpy pandas scipy matplotlib seaborn statsmodels scikit-learn

2. Salve o codigo em um arquivo:
slide_03_conceitos_st.py

3. Execute:
python3 slide_03_conceitos_st.py

O que o codigo faz

- Testa estacionariedade com Dickey-Fuller
- Calcula correlacao de Pearson e coeficiente de determinacao
- Computa autocorrelacao (ACF) e autocorrelacao parcial (PACF)
- Visualiza series estacionarias vs nao-estacionarias
- Decompoe serie em tendencia, sazonalidade e residuo
- Analisa residuos de um modelo ajustado
- Demonstra conceitos de data drift

-

CÓDIGO
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.linear_model import LinearRegression
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")

print("\n" + "="*70)
print("SLIDE 03 - CONCEITOS DE SERIES TEMPORAIS")
print("="*70 + "\n")

print("[1] SERIES ESTACIONARIAS\n")

np.random.seed(42)
estacionaria = np.random.normal(loc=0, scale=1, size=200)
tempo_est = np.arange(len(estacionaria))

tendencia = 0.1 * tempo_est
nao_estacionaria = tendencia + np.random.normal(0, 1, 200)

print("Serie Estacionaria (Ruido Branco):")
print(f"  Media: {np.mean(estacionaria):.4f}")
print(f"  Variancia: {np.var(estacionaria):.4f}\n")

print("Serie Nao-Estacionaria (Com Tendencia):")
print(f"  Media: {np.mean(nao_estacionaria):.4f}")
print(f"  Variancia: {np.var(nao_estacionaria):.4f}\n")

def teste_adf(serie, nome):
    resultado = adfuller(serie, autolag='AIC')
    print(f"Teste ADF - {nome}:")
    print(f"  ADF Statistic: {resultado[0]:.6f}")
    print(f"  P-value: {resultado[1]:.6f}")
    if resultado[1] <= 0.05:
        print(f"  Conclusao: ESTACIONARIA\n")
    else:
        print(f"  Conclusao: NAO-ESTACIONARIA\n")

teste_adf(estacionaria, "Serie Estacionaria")
teste_adf(nao_estacionaria, "Serie Nao-Estacionaria")

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

axes[0].plot(tempo_est, estacionaria, linewidth=2, color='steelblue')
axes[0].axhline(y=np.mean(estacionaria), color='red', linestyle='--', label=f'Media: {np.mean(estacionaria):.2f}')
axes[0].set_title('Serie Estacionaria (Ruido Branco)')
axes[0].set_xlabel('Tempo')
axes[0].set_ylabel('Valor')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(tempo_est, nao_estacionaria, linewidth=2, color='darkgreen')
axes[1].set_title('Serie Nao-Estacionaria (Com Tendencia)')
axes[1].set_xlabel('Tempo')
axes[1].set_ylabel('Valor')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("[2] COMPONENTES DE UMA SERIE TEMPORAL")
print("="*70 + "\n")

from statsmodels.datasets import sunspots
data = sunspots.load_pandas().data
serie_sunspots = data['SUNACTIVITY']

print(f"Decomposicao da Serie de Manchas Solares:\n")

decomposicao = seasonal_decompose(serie_sunspots, model='additive', period=11)

print(f"Tendencia (primeiros 5 valores):")
print(f"  {decomposicao.trend.head()}\n")

print(f"Sazonalidade (primeiros 15 valores):")
print(f"  {decomposicao.seasonal.head(15)}\n")

print(f"Residuo (primeiros 5 valores):")
print(f"  {decomposicao.resid.head()}\n")

fig, axes = plt.subplots(4, 1, figsize=(14, 10))

serie_sunspots.plot(ax=axes[0], linewidth=2, color='steelblue')
axes[0].set_ylabel('Original')
axes[0].set_title('Decomposicao da Serie Temporal')
axes[0].grid(True, alpha=0.3)

decomposicao.trend.plot(ax=axes[1], linewidth=2, color='darkred')
axes[1].set_ylabel('Tendencia')
axes[1].grid(True, alpha=0.3)

decomposicao.seasonal.plot(ax=axes[2], linewidth=2, color='darkgreen')
axes[2].set_ylabel('Sazonalidade')
axes[2].grid(True, alpha=0.3)

decomposicao.resid.plot(ax=axes[3], linewidth=1, color='purple')
axes[3].set_ylabel('Residuo')
axes[3].set_xlabel('Tempo')
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("[3] CORRELACAO DE PEARSON")
print("="*70 + "\n")

np.random.seed(42)
X = np.random.randn(100)
Y_positiva = 2 * X + np.random.randn(100) * 0.5
Y_negativa = -2 * X + np.random.randn(100) * 0.5
Y_nula = np.random.randn(100)

corr_positiva = np.corrcoef(X, Y_positiva)[0, 1]
corr_negativa = np.corrcoef(X, Y_negativa)[0, 1]
corr_nula = np.corrcoef(X, Y_nula)[0, 1]

print(f"Coeficiente de Correlacao de Pearson:\n")
print(f"  Correlacao Positiva: {corr_positiva:.4f} (Forte)")
print(f"  Correlacao Negativa: {corr_negativa:.4f} (Forte)")
print(f"  Correlacao Nula: {corr_nula:.4f} (Nenhuma)\n")

r2_positiva = corr_positiva ** 2
r2_negativa = corr_negativa ** 2
r2_nula = corr_nula ** 2

print(f"Coeficiente de Determinacao (R²):\n")
print(f"  R² Positiva: {r2_positiva:.4f} ({r2_positiva*100:.2f}% explicado)")
print(f"  R² Negativa: {r2_negativa:.4f} ({r2_negativa*100:.2f}% explicado)")
print(f"  R² Nula: {r2_nula:.4f} ({r2_nula*100:.2f}% explicado)\n")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].scatter(X, Y_positiva, alpha=0.6, color='steelblue')
axes[0].plot(X, 2*X, 'r--', linewidth=2)
axes[0].set_title(f'Correlacao Positiva\nr = {corr_positiva:.3f}')
axes[0].set_xlabel('X')
axes[0].set_ylabel('Y')
axes[0].grid(True, alpha=0.3)

axes[1].scatter(X, Y_negativa, alpha=0.6, color='darkred')
axes[1].plot(X, -2*X, 'b--', linewidth=2)
axes[1].set_title(f'Correlacao Negativa\nr = {corr_negativa:.3f}')
axes[1].set_xlabel('X')
axes[1].set_ylabel('Y')
axes[1].grid(True, alpha=0.3)

axes[2].scatter(X, Y_nula, alpha=0.6, color='darkgreen')
axes[2].set_title(f'Nenhuma Correlacao\nr = {corr_nula:.3f}')
axes[2].set_xlabel('X')
axes[2].set_ylabel('Y')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("[4] AUTOCORRELACAO (ACF e PACF)")
print("="*70 + "\n")

acf_valores = acf(serie_sunspots, nlags=20)
print(f"Autocorrelacao (ACF - primeiros 10 lags):")
for i in range(10):
    print(f"  Lag {i}: {acf_valores[i]:.4f}")

print()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

plot_acf(serie_sunspots, lags=20, ax=axes[0])
axes[0].set_title('Autocorrelacao (ACF)')
axes[0].set_xlabel('Lag')

plot_pacf(serie_sunspots, lags=20, ax=axes[1])
axes[1].set_title('Autocorrelacao Parcial (PACF)')
axes[1].set_xlabel('Lag')

plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("[5] RESIDUOS, VALOR AJUSTADO E ERRO")
print("="*70 + "\n")

X_data = np.arange(100).reshape(-1, 1)
Y_real = 2 * X_data.flatten() + 5 + np.random.normal(0, 5, 100)

modelo = LinearRegression()
modelo.fit(X_data, Y_real)
Y_ajustado = modelo.predict(X_data)

residuos = Y_real - Y_ajustado

r2 = r2_score(Y_real, Y_ajustado)
rmse = np.sqrt(mean_squared_error(Y_real, Y_ajustado))

print(f"Modelo de Regressao Linear:")
print(f"  Intercepto: {modelo.intercept_:.4f}")
print(f"  Coeficiente: {modelo.coef_[0]:.4f}")
print(f"  R² Score: {r2:.4f}")
print(f"  RMSE: {rmse:.4f}\n")

print(f"Residuos (primeiros 10 valores):")
print(f"  {residuos[:10]}\n")

print(f"Estatisticas dos Residuos:")
print(f"  Media: {np.mean(residuos):.6f} (idealmente perto de 0)")
print(f"  Desvio Padrao: {np.std(residuos):.4f}")
print(f"  Minimo: {np.min(residuos):.4f}")
print(f"  Maximo: {np.max(residuos):.4f}\n")

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

axes[0, 0].scatter(X_data, Y_real, alpha=0.6, label='Real', color='steelblue')
axes[0, 0].plot(X_data, Y_ajustado, 'r-', linewidth=2, label='Ajustado')
axes[0, 0].set_title('Valor Real vs Ajustado')
axes[0, 0].set_xlabel('X')
axes[0, 0].set_ylabel('Y')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].scatter(X_data, residuos, alpha=0.6, color='darkgreen')
axes[0, 1].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[0, 1].set_title('Residuos')
axes[0, 1].set_xlabel('X')
axes[0, 1].set_ylabel('Residuo')
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].hist(residuos, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
axes[1, 0].set_title('Distribuicao dos Residuos')
axes[1, 0].set_xlabel('Valor')
axes[1, 0].set_ylabel('Frequencia')
axes[1, 0].grid(True, alpha=0.3)

stats.probplot(residuos, dist="norm", plot=axes[1, 1])
axes[1, 1].set_title('Q-Q Plot dos Residuos')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


print("\n" + "="*70)
print("[6] DATA DRIFT")
print("="*70 + "\n")

np.random.seed(42)
n_periodos = 200

treino_X = np.random.normal(5, 1, 100)
treino_Y = 2 * treino_X + np.random.normal(0, 1, 100)

tempo_prod = np.arange(100)
media_drift = 5 + 0.05 * tempo_prod
producao_X = np.random.normal(media_drift, 1.5, 100)
producao_Y = 2 * producao_X + np.random.normal(0, 1.5, 100)

modelo_drift = LinearRegression()
modelo_drift.fit(treino_X.reshape(-1, 1), treino_Y)

pred_treino = modelo_drift.predict(treino_X.reshape(-1, 1))
pred_producao = modelo_drift.predict(producao_X.reshape(-1, 1))

erro_treino = np.sqrt(mean_squared_error(treino_Y, pred_treino))
erro_producao = np.sqrt(mean_squared_error(producao_Y, pred_producao))

print(f"Data Drift - Comparacao de Performance:\n")
print(f"Dados de Treino (consistentes):")
print(f"  RMSE: {erro_treino:.4f}")
print(f"  Media X: {np.mean(treino_X):.4f}")
print(f"  Variancia X: {np.var(treino_X):.4f}\n")

print(f"Dados de Producao (com drift):")
print(f"  RMSE: {erro_producao:.4f}")
print(f"  Media X: {np.mean(producao_X):.4f}")
print(f"  Variancia X: {np.var(producao_X):.4f}\n")

print(f"Degradacao de Performance: {((erro_producao/erro_treino - 1) * 100):.2f}%\n")

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

axes[0, 0].hist(treino_X, bins=20, alpha=0.6, label='Treino', color='steelblue', edgecolor='black')
axes[0, 0].hist(producao_X, bins=20, alpha=0.6, label='Producao (Drifted)', color='red', edgecolor='black')
axes[0, 0].set_title('Data Drift - Distribuicao de X')
axes[0, 0].set_xlabel('Valor')
axes[0, 0].set_ylabel('Frequencia')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

erro_por_tempo = [mean_squared_error(producao_Y[i:i+10], pred_producao[i:i+10]) for i in range(0, 90, 10)]
tempo_plot = np.arange(0, 90, 10)
axes[0, 1].plot(tempo_plot, erro_por_tempo, 'o-', linewidth=2, markersize=8, color='darkred')
axes[0, 1].set_title('Data Drift - Erro ao Longo do Tempo')
axes[0, 1].set_xlabel('Tempo (dias)')
axes[0, 1].set_ylabel('RMSE')
axes[0, 1].grid(True, alpha=0.3)

media_movel = [np.mean(producao_X[i:i+20]) for i in range(80)]
axes[1, 0].plot(media_movel, linewidth=2, color='darkgreen')
axes[1, 0].set_title('Data Drift - Media Movel de X')
axes[1, 0].set_xlabel('Tempo')
axes[1, 0].set_ylabel('Media de X')
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].scatter(producao_X, producao_Y, alpha=0.6, c=tempo_prod, cmap='viridis')
axes[1, 1].plot(treino_X, 2*treino_X + np.mean(treino_Y - 2*treino_X), 'r--', linewidth=2, label='Modelo Treino')
axes[1, 1].set_title('Data Drift - Mudanca na Distribuicao')
axes[1, 1].set_xlabel('X')
axes[1, 1].set_ylabel('Y')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)
cbar = plt.colorbar(axes[1, 1].collections[0], ax=axes[1, 1])
cbar.set_label('Tempo')

plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("FIM DA EXECUCAO")
print("="*70 + "\n")