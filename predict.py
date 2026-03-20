import pickle
import pandas as pd

# Load saved model
with open("best_model.pkl", "rb") as f:
    model = pickle.load(f)

# Sample input (same format as training)
sample_data = pd.DataFrame({
    "Pclass": [3],
    "Sex": [0],   # male = 0, female = 1
    "Age": [22],
    "Fare": [7.25]
})

# Make prediction
prediction = model.predict(sample_data)

print("Prediction:", prediction)

if prediction[0] == 1:
    print("Survived")
else:
    print("Did Not Survive")