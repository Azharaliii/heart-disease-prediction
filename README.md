# Heart Disease Risk Prediction

Live Demo: https://human-heart-disease-risk-prediction.streamlit.app/

Video Demo: https://drive.google.com/drive/folders/1kbYC6jjKO_lM7h9GZxeAM4ksW2WzhkkX

Linkedin post: https://lnkd.in/p/dDaqSvDU

A machine learning model that estimates heart disease risk from 13 routine medical measurements, with a Streamlit app to try it.

> **Disclaimer:** This is a learning project. It is not a medical device and must not be used for diagnosis.

---

## Overview

| | |
|---|---|
| **Task** | Binary classification (heart disease: yes / no) |
| **Final model** | Logistic Regression (tuned with `GridSearchCV`) |
| **Decision threshold** | 0.45 (lowered from 0.50 to miss fewer sick patients) |
| **Data** | 302 unique patients, 13 features |
| **App** | Streamlit |

---

## Dataset

[Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) (Kaggle, based on UCI).

The file has 1025 rows, but 723 are duplicates. After removing them, **302 unique patients** remain (138 without disease, 164 with disease).

To run the notebook, download `heart.csv` and place it next to it.

### Features

| Feature | Meaning |
|---|---|
| `age` | Age in years |
| `sex` | 0 = female, 1 = male |
| `cp` | Chest pain type (0-3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (0 / 1) |
| `restecg` | Resting ECG result (0-2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (0 / 1) |
| `oldpeak` | ST depression after exercise |
| `slope` | Slope of the peak-exercise ST segment (0-2) |
| `ca` | Major vessels coloured by fluoroscopy (0-4) |
| `thal` | Thalassemia test code (0-3) |

---

## Approach

1. **Removed duplicates before splitting**, so identical patients cannot appear in both train and test (prevents data leakage).
2. **Preprocessing in a scikit-learn `Pipeline`:** scaling for numeric features, one-hot encoding for categorical ones.
3. **Compared five models** with cross-validation: Logistic Regression, KNN, SVM (RBF), Random Forest, Gradient Boosting.
4. **Tuned the best model** (Logistic Regression) with `GridSearchCV`.
5. **Chose the threshold 0.45** using out-of-fold predictions on the training set, trading a little precision for higher recall.

---

## Results

Evaluated on a held-out test set of **61 patients**.

| ROC-AUC | Recall | Precision | Accuracy |
|:---:|:---:|:---:|:---:|
| 0.905 | 0.848 | 0.824 | 0.820 |

**Confusion matrix**

| | Predicted: no disease | Predicted: disease |
|---|:---:|:---:|
| **Actual: no disease** | 22 | 6 |
| **Actual: disease** | 5 | 28 |

The model caught **28 of 33** sick patients.

**Most important features** (permutation importance): `ca`, `sex`, `thal`, `slope`.

---

## Run it

```bash
git clone https://github.com/Azharaliii/heart-disease-prediction.git
cd heart-disease-prediction
pip install -r requirements.txt
streamlit run app.py
```

To run the notebook (`ml-lab-project.ipynb`), also install:

```bash
pip install matplotlib seaborn jupyter
```

---

## Project structure

```
heart-disease-prediction/
├── ml-lab-project.ipynb     # EDA, model comparison, tuning, evaluation
├── app.py                   # Streamlit app (needs heart_model.pkl)
├── heart_model.pkl          # Saved model used by the app
├── heart_model.joblib       # Same model, joblib format
└── requirements.txt         # App dependencies
```

---

## App preview

<img width="1845" height="872" alt="App home and model snapshot" src="https://github.com/user-attachments/assets/2aaef3d2-54f7-46b3-bc0c-ed1ea1f40abc" />
<img width="1648" height="779" alt="Patient assessment form" src="https://github.com/user-attachments/assets/7e66a076-9287-43bf-ae7f-e383da49c537" />
<img width="1744" height="813" alt="Screening result" src="https://github.com/user-attachments/assets/0721dbd8-efb1-4984-a1e3-f7636fffe9b3" />
<img width="1841" height="764" alt="App screenshot" src="https://github.com/user-attachments/assets/06e90c2f-dbbd-4fb2-a25b-b43ef7f2d356" />

---

## Limitations

- Small dataset (302 patients), so results are estimates and can change with a different split.
- Trained on a UCI-based dataset only; not clinically validated.
- The threshold of 0.45 favours recall, so expect some false alarms.

---

## Authors

| Name | CMS ID |
|---|---|
| Azhar Ali | 023-24-0521 |
| Arshad Ali | 023-24-0029 |
