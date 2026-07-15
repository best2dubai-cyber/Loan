# Loan Approval Classifier

This workspace contains a small pipeline to train classification models to predict loan approval and a Streamlit app to make interactive predictions.

Quick start

1. Create and activate the virtual environment (already done earlier):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install requirements:

```bash
pip install -r requirements.txt
```

3. Train models (creates `models/` with saved pipelines and `scores.json`):

```bash
python train.py
```

4. Run the Streamlit app:

```bash
streamlit run app.py
```

> For Streamlit Community Cloud deployment, push the repo to GitHub and connect it in the Streamlit dashboard. If deployment fails due to Python version, use Python 3.11.
