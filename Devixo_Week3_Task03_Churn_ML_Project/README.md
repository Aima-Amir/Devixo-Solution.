# Devixo Solutions AI/ML Internship — Week 3 Task 03
## End-to-End Machine Learning Project: Customer Churn Prediction

### Project Structure
- `train_pipeline.py` — Complete end-to-end training script (Part 1 to Part 4)
- `app.py` — Interactive Streamlit prediction web interface (Bonus)
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — Dataset (7,068 raw rows -> 7,043 cleaned rows)
- `best_churn_model.joblib` — Serialized best model pipeline (Joblib)
- `best_churn_model.pkl` — Serialized best model pipeline (Pickle)
- `requirements.txt` — Python dependencies

### Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the end-to-end training & evaluation pipeline:
   ```bash
   python train_pipeline.py
   ```
3. Launch the Streamlit prediction interface:
   ```bash
   streamlit run app.py
   ```
