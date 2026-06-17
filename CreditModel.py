import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import f1_score, roc_auc_score

# -------------------------------
# CREATE SYNTHETIC DATASET
# -------------------------------

np.random.seed(42)

data = []

for i in range(100):
    income = np.random.randint(20000, 150000)
    debt = np.random.randint(0, 80000)
    credit_history = np.random.randint(0, 11)
    late_payments = np.random.randint(0, 11)
    employment_years = np.random.randint(0, 21)

    score = (
        income / 10000
        + credit_history * 2
        + employment_years
        - debt / 10000
        - late_payments * 2
    )

    creditworthy = 1 if score > 15 else 0

    data.append([
        income,
        debt,
        credit_history,
        late_payments,
        employment_years,
        creditworthy
    ])

dataset = pd.DataFrame(
    data,
    columns=[
        "Income",
        "Debt",
        "CreditHistory",
        "LatePayments",
        "EmploymentYears",
        "Creditworthy"
    ]
)

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------

dataset["DebtToIncomeRatio"] = dataset["Debt"] / dataset["Income"]

X = dataset.drop("Creditworthy", axis=1)
y = dataset["Creditworthy"]

# -------------------------------
# TRAIN TEST SPLIT
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# MODELS
# -------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

best_model = None
best_auc = 0

print("\nMODEL PERFORMANCE\n")

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
    else:
        auc = 0

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("=" * 50)
    print(name)
    print("=" * 50)
    print(f"Accuracy  : {accuracy:.2f}")
    print(f"Precision : {precision:.2f}")
    print(f"Recall    : {recall:.2f}")
    print(f"F1 Score  : {f1:.2f}")
    print(f"ROC-AUC   : {auc:.2f}")

    if auc > best_auc:
        best_auc = auc
        best_model = model

# -------------------------------
# USER INPUT
# -------------------------------

print("\nENTER CUSTOMER DETAILS\n")

income = float(input("Income: "))
debt = float(input("Debt: "))
credit_history = int(input("Credit History Score (0-10): "))
late_payments = int(input("Number of Late Payments: "))
employment_years = int(input("Employment Years: "))

debt_to_income = debt / income

user_data = pd.DataFrame(
    [[
        income,
        debt,
        credit_history,
        late_payments,
        employment_years,
        debt_to_income
    ]],
    columns=[
        "Income",
        "Debt",
        "CreditHistory",
        "LatePayments",
        "EmploymentYears",
        "DebtToIncomeRatio"
    ]
)

prediction = best_model.predict(user_data)[0]

probability = best_model.predict_proba(user_data)[0][1]

print("\nRESULT")
print("-" * 40)

if prediction == 1:
    print("Credit Status : CREDITWORTHY")
else:
    print("Credit Status : NOT CREDITWORTHY")

print(f"Approval Probability : {probability*100:.2f}%")