import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv('telco.csv')
X = df.drop(columns=['customerID', 'Churn', 'TotalCharges'])
y = df['Churn'].map({'No': 0, 'Yes': 1})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

num = ['tenure', 'MonthlyCharges']
cat = [c for c in X.columns if c not in num]
prep = make_column_transformer(
    (StandardScaler(), num),
    (OneHotEncoder(handle_unknown='ignore'), cat),
    sparse_threshold=0)
model = make_pipeline(prep, LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)

prob = model.predict_proba(X_test)[:, 1]
print('Test AUC', round(roc_auc_score(y_test, prob), 3))
print('Precision at 0.40', round(precision_score(y_test, prob >= 0.4), 3))
print('Recall at 0.40', round(recall_score(y_test, prob >= 0.4), 3))

joblib.dump({'model': model, 'columns': list(X.columns),
             'mean': model[0].transform(X_train).mean(axis=0)},
            'model.joblib')
# customers the model never saw, for the demo
df.loc[X_test.index].drop(columns='Churn').to_csv('sample_customers.csv', index=False)
