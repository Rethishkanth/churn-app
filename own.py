import pandas as pd
import streamlit as st
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def page(threshold):
    file = st.file_uploader('Past customers, including who left', type='csv', key='own')
    if not file:
        st.info('Upload one row per customer with a column showing whether they left.')
        return
    df = pd.read_csv(file)
    df.columns = [' '.join(c.split()) for c in df.columns]
    cols = list(df.columns)
    guess = next((i for i, c in enumerate(cols) if 'churn' in c.lower()), len(cols) - 1)
    target = st.selectbox('Churn column', cols, index=guess)
    values = sorted(df[target].dropna().unique(), key=str)
    if len(values) != 2:
        st.error('The churn column must have exactly two values.')
        return
    left = st.selectbox('Value that means the customer left', values, index=1)
    others = [c for c in cols if c != target]
    id_col = st.selectbox('Customer ID column (optional)', ['None'] + others)
    skip = st.multiselect('Leave out columns only known after someone leaves',
                          [c for c in others if c != id_col])

    df = df.dropna(subset=[target])
    df = df.drop_duplicates(subset=[c for c in df.columns if c != id_col])
    X = df.drop(columns=[target] + skip + ([id_col] if id_col != 'None' else []))
    y = (df[target] == left).astype(int)
    if y.value_counts().min() < 20:
        st.error('You need at least 20 customers who left and 20 who stayed.')
        return
    for c in X.select_dtypes(exclude='number'):
        as_number = pd.to_numeric(X[c], errors='coerce')
        if as_number.notna().mean() > 0.95:
            X[c] = as_number
    num = list(X.select_dtypes('number'))
    cat = [c for c in X if c not in num]
    X[cat] = X[cat].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    prep = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num),
        (OneHotEncoder(handle_unknown='ignore', min_frequency=10), cat))
    models = {
        'Logistic regression': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=42)}
    pipes = {n: make_pipeline(prep, m) for n, m in models.items()}
    # pick the model using training data only
    scores = {n: cross_val_score(p, X_train, y_train, cv=5, scoring='roc_auc').mean()
              for n, p in pipes.items()}
    best = max(scores, key=scores.get)
    prob = pipes[best].fit(X_train, y_train).predict_proba(X_test)[:, 1]
    flag = prob >= threshold

    st.subheader(f'{best} scored best')
    a, b, c = st.columns(3)
    a.metric('Test AUC', f'{roc_auc_score(y_test, prob):.3f}')
    b.metric('Precision', f'{precision_score(y_test, flag, zero_division=0):.0%}')
    c.metric('Leavers caught', f'{recall_score(y_test, flag):.0%}')

    ids = df.loc[X_test.index, id_col] if id_col != 'None' else X_test.index + 1
    out = pd.DataFrame({'Customer' if id_col != 'None' else 'Row': ids,
                        'Churn probability': prob.round(2),
                        'Actually left': y_test.values.astype(bool)})
    out = out[flag].sort_values('Churn probability', ascending=False)
    st.write('Flagged customers from the 20% held back for testing:')
    st.dataframe(out, hide_index=True)
    st.download_button('Download list', out.to_csv(index=False), 'flagged.csv')

    st.subheader('Score current customers')
    new = st.file_uploader('Customers who have not left yet', type='csv', key='new')
    if not new:
        return
    now = pd.read_csv(new)
    now.columns = [' '.join(c.split()) for c in now.columns]
    missing = set(X.columns) - set(now.columns)
    if missing:
        st.error(f"Add these columns to your file: {', '.join(sorted(missing))}")
        return
    Z = now[list(X.columns)].copy()
    for c in num:
        Z[c] = pd.to_numeric(Z[c], errors='coerce')
    Z[cat] = Z[cat].astype(str)
    # retrain the chosen model on all past customers
    risk = pipes[best].fit(X, y).predict_proba(Z)[:, 1]
    has_id = id_col in now.columns
    result = pd.DataFrame({'Customer' if has_id else 'Row':
                           now[id_col] if has_id else now.index + 1,
                           'Churn probability': risk.round(2)})
    result = result[risk >= threshold].sort_values('Churn probability', ascending=False)
    st.metric('Likely to leave', len(result))
    st.dataframe(result, hide_index=True)
    st.download_button('Download at-risk customers', result.to_csv(index=False),
                       'likely_to_leave.csv')
