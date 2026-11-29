# Heart Disease Prediction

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

## Limitations

Small dataset, so scores are only estimates. Data is not representative of every population (including Pakistan). A "lower risk" result does not rule out heart disease.

## Contributing

Fork, create a branch, make your change, open a Pull Request. Ideas: XGBoost/LightGBM, SHAP explanations, unit tests, deployment.

## Author

Azhar Ali Soomro ([@Azharaliii](https://github.com/Azharaliii))
