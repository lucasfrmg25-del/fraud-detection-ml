import requests
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.metrics import precision_recall_curve, average_precision_score

# Ingestão dos dados

url = "https://datasets-server.huggingface.co/rows?dataset=Jithnuka/fraud-detection-dataset&config=default&split=train&offset=0&length=100"

response = requests.get(url, timeout=30)
response.raise_for_status()

dados = response.json()
df = pd.DataFrame([item['row'] for item in dados['rows']])

df.to_csv('arquivo.csv', index=False)


# Análise exploratória

print(df.head())
print(df.shape)
print(df.dtypes)
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.describe())
print(df.nunique())


# Indicadores transacionais

isfraud = df['isFraud'].value_counts()
total_transacoes = len(df)
fraud_ratio = isfraud / total_transacoes * 100

print('Distribuição das transações:')
print(isfraud)

print('Total de transações:', total_transacoes)

print('Distribuição percentual:')
print(fraud_ratio)


# Visualização dos dados

sns.countplot(data=df, x='isFraud')
plt.title('Distribuição de fraudes')
plt.show()

sns.histplot(data=df, x='amount')
plt.title('Distribuição dos valores transacionados')
plt.show()

sns.boxplot(data=df, x='isFraud', y='amount')
plt.title('Valor transacional por classe')
plt.show()

sns.countplot(data=df, x='type')
plt.title('Transações por modalidade')
plt.show()


# Feature Engineering

df['balance_diff_dest'] = df['newbalanceDest'] - df['oldbalanceDest']
df['high_amount'] = (df['amount'] > 10000).astype(int)

print(df[['oldbalanceDest', 'newbalanceDest', 'balance_diff_dest']].head())
print(df[['amount', 'high_amount']].head())


# Seleção de features

X = df[['type', 'amount', 'oldbalanceOrg', 'oldbalanceDest', 'high_amount']]
y = df['isFraud']


# One-Hot Encoding

X_encoded = pd.get_dummies(X, columns=['type'], dtype=int)

print(X_encoded.head())
print(X_encoded.shape)


# Separação de treino e teste

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.5,
    random_state=42,
    stratify=y
)

print('Treinamento:', X_train.shape)
print('Teste:', X_test.shape)

print(y_train.value_counts())
print(y_test.value_counts())


# Padronização dos dados

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Treinamento do modelo

model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_scaled, y_train)


# Predição

y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)

print(y_pred)
print(y_proba)


# Avaliação do modelo

accuracy = accuracy_score(y_test, y_pred)

print(f'Acurácia: {accuracy:.2%}')
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))


# Probabilidade de fraude

fraud_probability = y_proba[:, 1]

# DataFrame de resultados

resultado = pd.DataFrame({
    'actual_fraud': y_test.values,
    'predicted_fraud': y_pred,
    'fraud_probability': fraud_probability
})

print(resultado)


# Ajuste do Threshold

threshold = 0.15

y_pred_adjusted = (fraud_probability >= threshold).astype(int)

print(y_pred_adjusted)

# Eficácia do modelo

accuracy_adjusted = accuracy_score(y_test, y_pred_adjusted)

print(f'Acurácia ajustada: {accuracy_adjusted:.2%}')

classification_report_adjusted = classification_report(y_test, y_pred_adjusted)

print(classification_report_adjusted)

confusion_matrix_adjusted = confusion_matrix(y_test, y_pred_adjusted)

print(confusion_matrix_adjusted)

# Ajuste de Curva

# Curva ROC

auc_roc = roc_auc_score(y_test, fraud_probability)

fpr, tpr, thresholds = roc_curve(y_test, fraud_probability)

print(f'AUC-ROC: {auc_roc:.2f}')

plt.figure(figsize=(8, 5))
plt.plot(fpr, tpr, label=f'AUC-ROC: {auc_roc:.2f}')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.title('Curva ROC')
plt.xlabel('Taxa de Falso Positivo (FPR)')
plt.ylabel('Taxa de Verdadeiro Positivo (TPR)')
plt.legend(loc='lower right')
plt.show()


# Curva Precision-Recall

precision, recall, thresholds_pr = precision_recall_curve(
    y_test, fraud_probability
)

ap = average_precision_score(y_test, fraud_probability)

print(f'Average Precision: {ap:.2f}')

plt.figure(figsize=(8, 5))
plt.step(recall, precision, where='post', label=f'AP: {ap:.2f}')
plt.axhline(y=y_test.mean(), linestyle='--', color='gray')
plt.title('Curva Precision-Recall')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.legend()
plt.show()

resultado['predicted_fraud_adjusted'] = y_pred_adjusted

resultado.to_csv('fraud_predictions.csv', index=False)

resultado.to_csv('fraud_predictions.csv', index=False)
