import kagglehub
import pandas as pd
import numpy as np
import os
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


path = kagglehub.dataset_download("uciml/pima-indians-diabetes-database")
file_path = os.path.join(path, "diabetes.csv")
df = pd.read_csv(file_path)

X = df.drop('Outcome', axis=1)
y = df['Outcome']

numerical_feature = X.select_dtypes(include=['int64', 'float64']).columns
categorical_feature = X.select_dtypes(include=['object']).columns


num_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale', StandardScaler())
])

cat_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='most_frequent')),
    ('encode', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', num_pipe, numerical_feature),
    ('cat', cat_pipe, categorical_feature)
])


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


Logis = LogisticRegression(max_iter=1000)
rand = RandomForestClassifier(n_estimators=300, max_depth=3, random_state=42)
gradient = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

voting = VotingClassifier([
    ('lr', Logis),
    ('r', rand),
    ('gra', gradient)
])

stacking = StackingClassifier([
    ('r', rand),
    ('gra', gradient)
], final_estimator=RidgeClassifier())

model_to_train = {
    'Logistic': Logis,
    'RandomForest': rand,
    'GradientBoosting': gradient,
    'Voting': voting,
    'Stacking': stacking
}


result = []

for name, model in model_to_train.items():
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    result.append({
        "model": name,
        "accuracy": acc,
        "classification_report": report
    })


results_df = pd.DataFrame(result).sort_values("accuracy", ascending=False)
print(results_df[["model", "accuracy"]])


cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[0, 1], yticklabels=[0, 1])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

plt.figure(figsize=(6, 4))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.show()


for name, model in model_to_train.items():
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    scores = cross_val_score(pipe, X, y, cv=5, scoring='accuracy')
    print(f"{name} Accuracy (CV): {scores.mean():.4f} ± {scores.std():.4f}")


rf_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier(random_state=42))
])

param_grid = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [None, 10, 20],
    'model__min_samples_split': [2, 5]
}

grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=2
)

grid_search.fit(X_train, y_train)
print("Best CV Accuracy:", grid_search.best_score_)


for name, model in model_to_train.items():
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    pipe.fit(X_train, y_train)

    filename = f"{name}_model.pkl"
    with open(filename, "wb") as f:
        pickle.dump(pipe, f)

    print(f"{name} model saved as {filename}")
