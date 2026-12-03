
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# Load dataset
data = {
    "Experience": [1,2,3,4,5,6,7,8,9,10],
    "Salary": [30000,40000,50000,60000,70000,
               80000,90000,100000,110000,120000]
}

df = pd.DataFrame(data)
print(df)

# Input and Output
X = df[["Experience"]]
y = df["Salary"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# Test model
y_pred = model.predict(X_test)

# Evaluation
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

# User input
experience = float(input("\nEnter your Experience: "))

new_data = pd.DataFrame({
    "Experience": [experience]
})

salary = model.predict(new_data)

print(f"Predicted Salary: Rs {salary[0]:.2f}")

# Visualization
plt.scatter(X["Experience"], y, color="blue")
plt.plot(X["Experience"], model.predict(X), color="red")

plt.xlabel("Experience")
plt.ylabel("Salary")
plt.title("Employee Salary Prediction")

plt.show()
