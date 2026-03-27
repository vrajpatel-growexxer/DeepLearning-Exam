# Readmission-DL — City General Hospital 30-day Readmission Prediction

**Student name: VRAJ PATEL**
**Student ID: 1122**
**Submission date: 27/03/2026**

---

## Problem

Predict whether a patient will be readmitted within 30 days of discharge using structured clinical data from City General Hospital (3,800 training records, 950 test records).

---

## My model

**Architecture:**
The model is a fully connected neural network (FNN) with the following architecture:

* **Input Layer**: The number of input features depends on the dataset after preprocessing.
* **Hidden Layer 1**: 128 neurons with **ReLU** activation.
* **Hidden Layer 2**: 64 neurons with **ReLU** activation.
* **Hidden Layer 3**: 32 neurons with **ReLU** activation.
* **Output Layer**: 1 neuron with a **sigmoid** activation for binary classification (0 or 1, indicating whether a patient will be readmitted).
* **Regularization**: **Dropout (0.3)** after each hidden layer to prevent overfitting.

**Key Preprocessing Decisions:**

* I handled missing data by filling numerical features with the mean ensuring that no data was lost during the preprocessing.
* I replaced invalid `age` values (999) with the median of the valid `age` data to avoid skewing the model with outliers.
* Dropped the unecessary columns like `patient_id` and `admission_date`.


**How I handled class imbalance:**
* I calculated **class weights** based on the class distribution and used them in the **binary cross-entropy loss function** to penalize misclassifications of the minority class (`1.0`, readmitted). This ensures the model pays more attention to the minority class.

---

## Results on validation set

| Metric | Value |
|--------|-------|
| AUROC | 0.8792 |
| F1 (minority class) | 0.5645 |
| Precision (minority) | 0.6250 |
| Recall (minority) | 0.5147 |
| Decision threshold used | 0.5 |

---

## How to run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model (optional — pretrained weights included)

```bash
python notebooks/solution.ipynb  # or run cells in order
```

### 3. Run inference on the test set

```bash
python src/predict.py --input data/test.csv --output data/predictions.csv
```

The output CSV will contain two columns: `patient_id` and `readmission_probability`.

---

## Repository structure

```
readmission-dl/
├── data/
│   ├── train.csv
│   └── test.csv
├── notebooks/
│   └── solution.ipynb
├── src/
│   └── predict.py
├── DECISIONS.md
├── requirements.txt
└── README.md
```

---

## Limitations and honest assessment

</br>

* With more time, I can experiment with more advance models on this architecture.
* Implementing the K-fold cross validation can provide more robust evaluation of the model by reducing the overfitting.
* This model can fail imbalance data.
