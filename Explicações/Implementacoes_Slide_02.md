Codigo_Slide_02 - Exploracao de Series Temporais

Este codigo segue EXATAMENTE as paginas 19-23 do Slide 02 do professor.

O que o codigo faz

1. Carrega o dataset de manchas solares (Sunspots)
2. Explora as propriedades basicas da serie
3. Cria visualizacoes para entender a serie temporal

Como usar

Pré-requisitos:
pip install numpy pandas scipy matplotlib seaborn statsmodels

Executar:
python3 Codigo_Slide_02.py

Partes do Codigo

PARTE 1 - Paginas 19-20: Exploracao Basica
- Carrega dados de Sunspots
- Mostra tipo/classe do objeto
- Calcula minimo e maximo
- Calcula media, mediana e tamanho
- Mostra resumo estatistico
- Exibe primeira e ultima observacao
- Calcula autocorrelacao com lag=12
- Extrai subconjunto de dados (1749-1763)

PARTE 2 - Pagina 21: Visualizacoes Completas
- Grafico de serie temporal (Time series plot)
- Histograma da distribuicao

PARTE 3 - Pagina 22: Boxplot e Lineplot
- Boxplot da serie
- Lineplot usando seaborn

PARTE 4 - Pagina 23: Visualizacoes do Subconjunto
- Time series plot do subconjunto
- Histogram do subconjunto
- Boxplot do subconjunto

Datasets utilizados

Dataset: Sunspots (Manchas Solares)
- Fonte: statsmodels
- Variavel: SUNACTIVITY
- Periodo: 1700-2014
- Observacoes: 315 anos

Output esperado

O codigo gera 8 graficos diferentes:
1. Time series plot completo
2. Histogram completo
3. Boxplot completo
4. Lineplot seaborn completo
5. Time series plot subconjunto
6. Histogram subconjunto
7. Boxplot subconjunto

E exibe no console:
- Tipo do objeto
- Minimo e maximo
- Media, mediana e tamanho
- Resumo estatistico
- Primeira e ultima observacao
- Autocorrelacao lag=12
- Subconjunto de dados


-

CODIGO
import numpy as np
import pandas as pd
from statsmodels.datasets import sunspots
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "="*70)
print("SLIDE 02 - EXPLORACAO DE SERIES TEMPORAIS")
print("="*70 + "\n")


print("[PARTE 1] CARREGAMENTO E EXPLORACAD BASICA\n")

data = sunspots.load_pandas().data
sunspots_series = data['SUNACTIVITY']

print("Dataset carregado com sucesso!\n")

print("Classe/Type do objeto 'data':")
print(f"  {type(sunspots_series)}\n")

print("Valores MINIMO e MAXIMO:")
print(f"  Minimo: {sunspots_series.min():.2f}")
print(f"  Maximo: {sunspots_series.max():.2f}\n")

print("Media, Mediana e Tamanho:")
print(f"  Media: {sunspots_series.mean():.2f}")
print(f"  Mediana: {sunspots_series.median():.2f}")
print(f"  Tamanho: {len(sunspots_series)}\n")

print("Sumario/Descricao:")
print(sunspots_series.describe())
print()

print("Inicio e Fim da serie:")
print(f"  Primeira observacao (start): {sunspots_series.iloc[0]:.2f}")
print(f"  Ultima observacao (end): {sunspots_series.iloc[-1]:.2f}\n")

autocorr = sunspots_series.autocorr(lag=12)
print("Autocorrelacao com lag=12:")
print(f"  ACF(lag=12): {autocorr:.4f}\n")

sun2 = sunspots_series.iloc[0:15]
print("Subconjunto de dados de 1749 a 1763 (primeiras 15 observacoes):")
print(sun2)
print()

print("\n" + "="*70)
print("[PARTE 2] VISUALIZACOES - SERIE COMPLETA")
print("="*70 + "\n")

sunspots_series.index = data['YEAR']

print("Gerando grafico: Time series plot")
plt.figure(figsize=(12, 6))
sunspots_series.plot()
plt.title('Sunspots Time Series')
plt.xlabel('Year')
plt.ylabel('Sunspot Activity')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("Gerando grafico: Histogram")
plt.figure(figsize=(8, 6))
plt.hist(sunspots_series, bins=30, edgecolor='black')
plt.title('Sunspots Distribution')
plt.xlabel('Sunspot Activity')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

print("[PARTE 3] VISUALIZACOES - BOXPLOT E LINEPLOT\n")

print("Gerando grafico: Boxplot")
plt.figure(figsize=(8, 6))
sns.boxplot(y=sunspots_series)
plt.title('Sunspots Boxplot')
plt.ylabel('Sunspot Activity')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

print("Gerando grafico: Seaborn lineplot")
plt.figure(figsize=(12, 6))
sns.lineplot(x=sunspots_series.index, y=sunspots_series)
plt.title('Sunspots Time Series')
plt.xlabel('Year')
plt.ylabel('Sunspot Activity')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


print("\n" + "="*70)
print("[PARTE 4] VISUALIZACOES - SUBCONJUNTO (1749-1763)")
print("="*70 + "\n")

sun2 = sunspots_series.iloc[0:15]

print("Gerando grafico: Time series plot do subconjunto")
plt.figure(figsize=(12, 6))
sun2.plot()
plt.title('Sunspots Subset (1749-1763)')
plt.xlabel('Year')
plt.ylabel('Sunspot Activity')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("Gerando grafico: Histogram do subconjunto")
plt.figure(figsize=(8, 6))
plt.hist(sun2, bins=15, edgecolor='black')
plt.title('Sunspots Subset Distribution')
plt.xlabel('Sunspot Activity')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

print("Gerando grafico: Boxplot do subconjunto")
plt.figure(figsize=(8, 6))
sns.boxplot(y=sun2)
plt.title('Sunspots Subset Boxplot')
plt.ylabel('Sunspot Activity')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("FIM DA EXECUCAO")
print("="*70 + "\n")

