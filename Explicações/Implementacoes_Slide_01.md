Slide 01 - Implementacao de series temporais

O que e uma Serie Temporal?

Uma serie temporal e um conjunto de dados coletados em intervalos regulares de tempo. Usada para:
- Compreender como algo varia ao longo do tempo
- Prever eventos futuros
- Identificar padroes como crescimento, sazonalidade e variacoes

O que este codigo faz?
1. Cria uma serie temporal aleatoria
Gera valores aleatorios distribuidos normalmente ao longo de um periodo de tempo.
2. Le dados de um arquivo CSV
Importa dados de um arquivo externo para analise.
3. Analisa estatisticas
Calcula minimo, maximo, media, mediana e desvio padrao.
4. Visualiza em graficos
Cria graficos para visualizar a serie temporal.
5. Decompos a serie
Separa a serie em tres partes:
- Tendencia: movimento de longo prazo
- Sazonalidade: padrao que se repete regularmente
- Residuo: variacoes aleatorias
6. Testa estacionariedade
Verifica se a serie tem propriedades constantes ao longo do tempo.

Dependencias necessarias
pip install numpy pandas matplotlib statsmodels

Como usar
1. Instale as dependencias:
pip install numpy pandas matplotlib statsmodels
2. Salve o codigo em um arquivo:
series_temporais.py
3. Execute:
python series_temporais.py
4. Resultado:
- 4 graficos diferentes
- Estatisticas da serie
- Decomposicao dos componentes
- Teste de estacionariedade

Resumo das Funcoes
1. criar_serie_temporal_aleatoria()
Gera serie com dados aleatorios normalmente distribuidos.
2. ler_csv()
Importa dados de arquivo CSV.
3. criar_serie_de_csv()
Transforma CSV em serie temporal.
4. plotar_serie()
Cria grafico da serie.
5. analisar_serie()
Calcula estatisticas (minimo, maximo, media, desvio padrao, etc).
6. decompor_serie()
Separa em Tendencia + Sazonalidade + Residuo.
7. testar_estacionariedade()
Verifica se serie e estacionaria usando teste ADF.

Explicacao do Codigo
O codigo implementa funcoes para trabalhar com series temporais.
Começa importando bibliotecas necessarias para calculos numericos,
manipulacao de dados, visualizacao e analise estatistica.

Depois define 7 funcoes que fazem operacoes diferentes com dados temporais.
Por fim, executa 4 exemplos praticos que demonstram como usar cada funcao,
gerando graficos e estatisticas que ajudam a entender o comportamento
dos dados ao longo do tempo.

-



CÓDIGO: 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.api import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
import statsmodels.api as sm
import csv
import warnings

warnings.filterwarnings('ignore')

def criar_serie_temporal_aleatoria(tamanho=60, seed=42, inicio='2012-01', fim='2017-01'):
    np.random.seed(seed)
    dados_aleatorios = np.random.normal(size=tamanho)
    datas = pd.date_range(start=inicio, end=fim, freq='ME')
    serie = pd.Series(dados_aleatorios, index=datas)
    return serie

def ler_csv(nome_arquivo):
    try:
        with open(nome_arquivo, mode='r', encoding='utf-8') as arquivo:
            leitor_csv = csv.reader(arquivo)
            linhas = list(leitor_csv)
        return linhas
    except FileNotFoundError:
        print(f"Erro: Arquivo '{nome_arquivo}' nao encontrado.")
        return None
    except Exception as e:
        print(f"Ocorreu um erro ao ler o arquivo: {e}")
        return None

def criar_serie_de_csv(nome_arquivo, indice_coluna=1, inicio='1884', fim='1939', frequencia='Y'):
    dados = ler_csv(nome_arquivo)
    if dados is None:
        return None
    try:
        coluna_dados = [linha[indice_coluna] for linha in dados]
        valores = [float(valor) for valor in coluna_dados]
        indice_temporal = pd.period_range(start=inicio, end=fim, freq=frequencia)
        serie = pd.Series(valores, index=indice_temporal)
        return serie
    except (ValueError, IndexError) as e:
        print(f"Erro ao processar dados do CSV: {e}")
        return None

def plotar_serie(serie, titulo='Serie Temporal', xlabel='Tempo', ylabel='Valor'):
    plt.figure(figsize=(12, 6))
    serie.plot(linewidth=2, color='steelblue')
    plt.title(titulo, fontsize=14, fontweight='bold')
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def analisar_serie(serie, nome_serie='Serie'):
    print(f"\nAnalise: {nome_serie}")
    print(f"Numero de observacoes: {len(serie)}")
    print(f"Data inicial: {serie.index[0]}")
    print(f"Data final: {serie.index[-1]}")
    print(f"Minimo: {serie.min():.6f}")
    print(f"1o Quartil: {serie.quantile(0.25):.6f}")
    print(f"Mediana: {serie.median():.6f}")
    print(f"Media: {serie.mean():.6f}")
    print(f"3o Quartil: {serie.quantile(0.75):.6f}")
    print(f"Maximo: {serie.max():.6f}")
    print(f"Desvio Padrao: {serie.std():.6f}")
    print(f"Variancia: {serie.var():.6f}\n")

def decompor_serie(serie, modelo='additive', periodo=12):
    try:
        resultado = seasonal_decompose(serie, model=modelo, period=periodo)
        return resultado
    except Exception as e:
        print(f"Erro na decomposicao: {e}")
        return None

def testar_estacionariedade(serie, nome='Serie'):
    resultado = adfuller(serie.dropna())
    print(f"Teste ADF: {nome}")
    print(f"Estatistica: {resultado[0]:.6f}")
    print(f"P-value: {resultado[1]:.6f}")
    if resultado[1] <= 0.05:
        print(f"Estacionaria\n")
    else:
        print(f"Nao-estacionaria\n")

if __name__ == "__main__":
    
    print("\nExemplos de Series Temporais\n")
    
    print("Exemplo 1: Serie Temporal Aleatoria\n")
    serie_aleatoria = criar_serie_temporal_aleatoria(tamanho=60, seed=42)
    print(f"Primeiras 5 observacoes:\n{serie_aleatoria.head()}\n")
    analisar_serie(serie_aleatoria, "Serie Aleatoria")
    plotar_serie(serie_aleatoria, titulo='Serie Temporal Aleatoria')
    
    print("Exemplo 2: Serie com Tendencia e Sazonalidade\n")
    np.random.seed(42)
    t = np.arange(60)
    tendencia = 100 + 2 * t
    sazonalidade = 10 * np.sin(2 * np.pi * t / 12)
    ruido = np.random.normal(0, 2, 60)
    dados = tendencia + sazonalidade + ruido
    
    datas = pd.date_range(start='2012-01', periods=60, freq='ME')
    serie_completa = pd.Series(dados, index=datas)
    
    analisar_serie(serie_completa, "Serie com Tendencia e Sazonalidade")
    plotar_serie(serie_completa, titulo='Serie com Tendencia e Sazonalidade')
    
    print("Exemplo 3: Decomposicao da Serie\n")
    decomposicao = decompor_serie(serie_completa, modelo='additive', periodo=12)
    
    if decomposicao is not None:
        fig, axes = plt.subplots(4, 1, figsize=(12, 10))
        
        serie_completa.plot(ax=axes[0], color='steelblue', linewidth=2)
        axes[0].set_ylabel('Original')
        axes[0].set_title('Decomposicao da Serie Temporal')
        axes[0].grid(True, alpha=0.3)
        
        decomposicao.trend.plot(ax=axes[1], color='darkred', linewidth=2)
        axes[1].set_ylabel('Tendencia')
        axes[1].grid(True, alpha=0.3)
        
        decomposicao.seasonal.plot(ax=axes[2], color='darkgreen', linewidth=2)
        axes[2].set_ylabel('Sazonalidade')
        axes[2].grid(True, alpha=0.3)
        
        decomposicao.resid.plot(ax=axes[3], color='purple', linewidth=1)
        axes[3].set_ylabel('Residuo')
        axes[3].set_xlabel('Tempo')
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    print("Exemplo 4: Teste de Estacionariedade\n")
    testar_estacionariedade(serie_aleatoria, "Serie Aleatoria")
    testar_estacionariedade(serie_completa, "Serie com Tendencia")
    
    print("\nFim da execucao\n")