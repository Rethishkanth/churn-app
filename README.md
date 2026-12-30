# Churn early warning

Ranks telecom customers by the monthly revenue at risk and shows the main reason.

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Limits
Trained only on the public IBM Telco sample. Reasons describe what the model
relies on, not proven causes.
