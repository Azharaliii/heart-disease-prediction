# Heart Disease Risk Prediction

A machine learning model that estimates heart disease risk from 13 routine medical measurements, with a Streamlit app to try it.

> **Disclaimer:** Learning project only. Not a medical device and not for diagnosis.

## Dataset

[Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) (Kaggle, based on UCI). 1025 rows, but 723 were duplicates, so **302 unique patients** are used. Download `heart.csv` and place it next to the notebook.

## Approach

- Removed duplicates before splitting (avoids data leakage)
- Scaling + one-hot encoding in a scikit-learn `Pipeline`
- Compared Logistic Regression, KNN, SVM, Random Forest, Gradient Boosting with cross-validation
- Tuned the best model (Logistic Regression) with `GridSearchCV`
- Lowered the decision threshold to **0.45** so fewer sick patients are missed

## Results (held-out test set, 61 patients)

| ROC-AUC | Recall | Precision | Accuracy |
|---|---|---|---|
| 0.905 | 0.848 | 0.824 | 0.820 |

Caught 28 of 33 sick patients. Most important features: `ca`, `sex`, `thal`, `slope`.

## Run it

```bash
git clone https://github.com/Azharaliii/heart-disease-prediction.git
cd heart-disease-prediction
pip install -r requirements.txt
streamlit run app.py
```

For the notebook (`ml-lab-project.ipynb`), also run `pip install matplotlib seaborn jupyter`.

## Files

- `ml-lab-project.ipynb`: EDA, models, tuning, evaluation
- `app.py`: Streamlit app (needs `heart_model.pkl`)
- `heart_model.pkl` / `heart_model.joblib`: saved model

<img width="879" height="787" alt="image" src="https://github.com/user-attachments/assets/f1215e07-12af-4d42-adec-2ca72a0b8336" />

<img width="866" height="743" alt="image" src="https://github.com/user-attachments/assets/f90ce046-4f8c-40ab-b83a-c47f02ad2dab" />

