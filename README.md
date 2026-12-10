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
<img width="1845" height="872" alt="image" src="https://github.com/user-attachments/assets/2aaef3d2-54f7-46b3-bc0c-ed1ea1f40abc" />
<img width="1648" height="779" alt="image" src="https://github.com/user-attachments/assets/7e66a076-9287-43bf-ae7f-e383da49c537" />
<img width="1744" height="813" alt="image" src="https://github.com/user-attachments/assets/0721dbd8-efb1-4984-a1e3-f7636fffe9b3" />
<img width="1841" height="764" alt="image" src="https://github.com/user-attachments/assets/06e90c2f-dbbd-4fb2-a25b-b43ef7f2d356" />


## Created by 
### Name : Azhar Ali  | cms id :023-24-0521
### Name : Arshad Ali  | cms id :023-24-0029
