import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("student_data.csv")

# Input and Output
X = data[["Hours"]]
y = data["Marks"]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict marks for 7.5 study hours
prediction = model.predict([[7.5]])

print("Predicted Marks:", prediction[0])

# Graph
plt.scatter(X, y, color="blue")
plt.plot(X, model.predict(X), color="red")

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")

plt.show()