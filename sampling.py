
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek, SMOTEENN

data = pd.read_csv("Creditcard_data.csv")

print("Original Dataset Distribution:")
print(data['Class'].value_counts())
print("-" * 40)

X = data.drop('Class', axis=1)
y = data['Class']


smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X, y)

print("Balanced Dataset Distribution:")
print(y_balanced.value_counts())
print("-" * 40)

sample_sizes = [0.8, 0.7, 0.6, 0.5, 0.4]
samples = []

for size in sample_sizes:
    X_s, _, y_s, _ = train_test_split(
        X_balanced, y_balanced,
        train_size=size,
        random_state=42
    )
    samples.append((X_s, y_s))

samplers = [
    RandomUnderSampler(random_state=42),   # Sampling1
    RandomOverSampler(random_state=42),    # Sampling2
    SMOTE(random_state=42),                # Sampling3
    SMOTETomek(random_state=42),           # Sampling4
    SMOTEENN(random_state=42)              # Sampling5
]

sampling_names = [
    "Sampling1",
    "Sampling2",
    "Sampling3",
    "Sampling4",
    "Sampling5"
]

models = {
    "M1": LogisticRegression(max_iter=3000),
    "M2": KNeighborsClassifier(),
    "M3": DecisionTreeClassifier(random_state=42),
    "M4": RandomForestClassifier(random_state=42),
    "M5": SVC()
}

results = pd.DataFrame(
    index=models.keys(),
    columns=sampling_names
)

scaler = StandardScaler()

for (X_s, y_s) in samples:
    for sampler, s_name in zip(samplers, sampling_names):

        
        X_res, y_res = sampler.fit_resample(X_s, y_s)

        
        X_train, X_test, y_train, y_test = train_test_split(
            X_res, y_res,
            test_size=0.3,
            random_state=42
        )

        for m_name, model in models.items():

            
            if m_name == "M1":
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)

                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)

            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred) * 100
            results.loc[m_name, s_name] = round(acc, 2)


print("\nFINAL ACCURACY TABLE (%):")
print(results)


results.to_csv("accuracy_results.csv")
print("\nResults saved as accuracy_results.csv")
