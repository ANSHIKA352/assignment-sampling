# Sampling Techniques on Imbalanced Credit Card Dataset

##  Objective
The objective of this assignment is to analyze the effect of different **sampling techniques** on the performance of various **machine learning models** when applied to a **highly imbalanced dataset**.

Imbalanced datasets often lead to biased models. This project demonstrates how sampling techniques help improve model performance and stability.

---

##  Dataset Description
- **Dataset Name:** Creditcard_data.csv  
- **Problem Type:** Binary Classification  
- **Target Variable:** Class  
  - `0` → Normal transaction  
  - `1` → Fraudulent transaction  

The dataset is **highly imbalanced**, with fraud transactions being very rare compared to normal ones.

---

##  Methodology

### 1️⃣ Data Preprocessing
- The dataset was loaded and analyzed for class imbalance.
- Features (`X`) and target (`y`) were separated.

---

### 2️⃣ Dataset Balancing
To handle class imbalance, **SMOTE (Synthetic Minority Over-sampling Technique)** was applied to generate synthetic samples for the minority class.

After applying SMOTE, both classes had equal representation.

---

### 3️⃣ Sample Creation
From the balanced dataset, **five different samples** were created using different data proportions:
- Sampling1 → 80%
- Sampling2 → 70%
- Sampling3 → 60%
- Sampling4 → 50%
- Sampling5 → 40%

---

### 4️⃣ Sampling Techniques Used
Each sample was further processed using the following sampling techniques:

| Sampling Name | Technique Used |
|---------------|---------------|
| Sampling1 | Random Under Sampling |
| Sampling2 | Random Over Sampling |
| Sampling3 | SMOTE |
| Sampling4 | SMOTE + Tomek Links |
| Sampling5 | SMOTE + ENN |

---

### 5️⃣ Machine Learning Models Used

| Model ID | Algorithm |
|--------|----------|
| M1 | Logistic Regression |
| M2 | K-Nearest Neighbors (KNN) |
| M3 | Decision Tree |
| M4 | Random Forest |
| M5 | Support Vector Machine (SVM) |

---

### 6️⃣ Model Training & Evaluation
- Each model was trained on every sampling technique.
- Data was split into **70% training** and **30% testing**.
- **Accuracy** was used as the evaluation metric.
- Feature scaling was applied only for Logistic Regression.

---

##  Results

### Accuracy Comparison Table (%)

| Model | Sampling1 | Sampling2 | Sampling3 | Sampling4 | Sampling5 |
|------|-----------|-----------|-----------|-----------|-----------|
| M1 | 50.10 | 52.24 | 63.18 | 69.23 | **70.12** |
| M2 | 59.25 | 65.27 | **68.72** | 28.36 | 30.25 |
| M3 | **90.45** | 72.41 | 32.17 | 42.58 | 41.85 |
| M4 | **78.25** | 56.24 | 47.23 | 33.44 | 40.12 |
| M5 | **81.25** | 12.85 | 57.36 | 32.25 | 52.74 |

---

##  Observations
- **Decision Tree, Random Forest, and SVM** performed best with **Random Under Sampling**.
- **KNN** showed best performance with **SMOTE**.
- **Logistic Regression** performed better with **advanced oversampling techniques** like SMOTE + ENN.
- No single sampling technique works best for all models.

---

##  Conclusion
This study highlights that:
- Sampling techniques play a crucial role in handling imbalanced datasets.
- Different machine learning models respond differently to various sampling strategies.
- Choosing the correct sampling technique significantly improves classification performance.

---

##  How to Run the Project
1. Clone the repository  
2. Install required libraries  
3. Run the script:

```bash
python sampling.py

