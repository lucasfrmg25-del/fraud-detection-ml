# Fraud Detection | Detecção de Fraudes

## Project Overview | Visão Geral

**EN:** Exploratory fraud detection project using Python
and supervised Machine Learning.

**PT:** Projeto exploratório de detecção de fraudes utilizando
Python e Machine Learning supervisionado.

## Tech Stack | Tecnologias

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Requests](https://img.shields.io/badge/Requests-20232A?style=for-the-badge&logo=python&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
  
## Methodology | Metodologia
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-8B5CF6?style=for-the-badge)
![Fraud Analytics](https://img.shields.io/badge/Fraud%20Analytics-DC2626?style=for-the-badge)
![Logistic Regression](https://img.shields.io/badge/Logistic%20Regression-059669?style=for-the-badge)
- Data Ingestion | Ingestão de Dados
- Exploratory Data Analysis | Análise Exploratória
- Feature Engineering | Engenharia de Variáveis
- One-Hot Encoding | Codificação de Variáveis
- StandardScaler | Padronização de Dados
- Logistic Regression | Regressão Logística
- Class Weight | Balanceamento de Pesos
- Threshold Adjustment | Ajuste do Limite de Decisão
- Model Evaluation | Avaliação do Modelo


## Model Performance | Desempenho do Modelo

| Metric / Métrica | Threshold 50% | Threshold 15% |
|---|---:|---:|
| Accuracy | 96% | 96% |
| Precision | 0% | 33.33% |
| Recall | 0% | 100% |
| F1-Score | 0% | 50% |
| False Positives | 1 | 2 |
| False Negatives | 1 | 0 |

- AUC-ROC: 0.9592
- Average Precision: 0.3333

## Limitations | Limitações

**EN:** This is an educational project based on a small
sample of 100 synthetic transactions. The results do not
represent validated production performance. The threshold
was adjusted using the test set.

**PT:** Este é um projeto educacional baseado em uma pequena
amostra de 100 transações sintéticas. Os resultados não
representam um desempenho validado para produção. O limite
de decisão foi ajustado utilizando o conjunto de teste.

## Dataset | Base de Dados

**Source / Fonte:** [Fraud Detection Dataset](https://huggingface.co/datasets/Jithnuka/fraud-detection-dataset)

- Total transactions / Total de transações: 100
- Legitimate / Legítimas: 98
- Fraudulent / Fraudulentas: 2
- Fraud rate / Taxa de fraude: 2%
- Data ingestion / Ingestão: Hugging Face API

## Power BI Dashboard | Dashboard Power BI

## How to Run | Como Executar

### Install dependencies | Instalar dependências

```bash
pip install -r requirements.txt
```

### Run the model | Executar o modelo

```bash
python fraud_detection.py
```

Status: In development | Em desenvolvimento.
