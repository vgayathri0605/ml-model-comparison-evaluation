import pandas as pd
import pickle
from sklearn.model_selection import train_test_split

from src.models.train_model import train_models
from src.evaluation.evaluate import evaluate_model

# Load dataset
df = pd.read_csv("src/data/train.csv")

# Select useful columns
df = df[["Pclass", "Sex", "Age", "Fare", "Survived"]]

# Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Convert categorical → numeric
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# Features & target
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train models
models = train_models(X_train, y_train)

# Create results dictionary
results = {}

# Evaluate models
for name, model in models.items():
    y_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    results[name] = metrics

# Print results
for model_name, metric_values in results.items():
    print(f"\nModel: {model_name}")
    for metric, value in metric_values.items():
        print(f"{metric}: {value:.4f}")

# Select best model
best_model_name = None
best_score = 0

for model_name, metrics in results.items():
    if metrics["accuracy"] > best_score:
        best_score = metrics["accuracy"]
        best_model_name = model_name

print("\nBest Model:")
print(f"{best_model_name} with accuracy {best_score:.4f}")

# Get best model object
best_model = models[best_model_name]

# Save model
with open("best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("\nBest model saved as best_model.pkl")