import joblib
import pandas as pd
import streamlit as st

import own
import style

st.set_page_config(page_title='Signal Watch', layout='wide')


@st.cache_resource
def load():
    return joblib.load('model.joblib')


saved = load()
model, cols = saved['model'], saved['columns']

style.header()

mode = st.sidebar.radio('Mode', ['Telco model', 'Train on your own data'])
if mode != 'Telco model':
    own.page(st.sidebar.slider('Flag customers above this churn probability',
                               0.1, 0.7, 0.4, 0.05))
    st.stop()

with st.sidebar:
    file = st.file_uploader('Customer CSV', type='csv')
    sample = st.toggle('Use sample customers', value=True)
    threshold = st.slider('Flag customers above this churn probability',
                          0.1, 0.7, 0.4, 0.05)

if not file and not sample:
    st.info('Upload a CSV or turn on the sample customers.')
    st.stop()

df = pd.read_csv(file or 'sample_customers.csv')
missing = set(cols + ['customerID']) - set(df.columns)
if missing:
    st.error(f"Add these columns to your file: {', '.join(sorted(missing))}")
    st.stop()

prob = model.predict_proba(df[cols])[:, 1]

# how far each column pushes a customer's risk above average
contrib = (model[0].transform(df[cols]) - saved['mean']) * model[1].coef_[0]
names = [n.split('__')[1].split('_')[0] for n in model[0].get_feature_names_out()]
by_col = pd.DataFrame(contrib, columns=names).T.groupby(level=0).sum().T
reason = [f'{c}: {df[c].iloc[i]}' for i, c in enumerate(by_col.idxmax(axis=1))]

out = pd.DataFrame({
    'Customer': df['customerID'],
    'Churn probability': prob,
    'Monthly revenue at risk': prob * df['MonthlyCharges'],
    'Main reason': reason,
})
out = out[prob >= threshold].sort_values('Monthly revenue at risk', ascending=False)

a, b, c = st.columns(3)
a.metric('Customers checked', f'{len(df):,}')
b.metric('Flagged', f'{len(out):,}')
c.metric('Monthly revenue at risk', f"{out['Monthly revenue at risk'].sum():,.0f}")

if out.empty:
    st.info('No one is above this level. Lower the slider to see more customers.')
    st.stop()

st.dataframe(out, hide_index=True, width='stretch', column_config={
    'Churn probability': st.column_config.ProgressColumn(
        format='%.2f', min_value=0, max_value=1),
    'Monthly revenue at risk': st.column_config.NumberColumn(format='%.1f'),
})
st.download_button('Download list', out.to_csv(index=False), 'at_risk.csv')
