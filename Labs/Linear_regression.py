# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix, classification_report

# 1
# Load Iris dataset
iris = load_iris()
X = iris.data  # Features
y = iris.target  # Target: species

random_state = np.random.randint(0, 100)

# Split data into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

# Predict with Linear Regression
y_pred_lin = lin_reg.predict(X_test)
y_pred_lin_class = np.round(y_pred_lin).astype(int)

print(y_pred_lin_class)

mse = mean_squared_error(y_test, y_pred_lin)
print(f"Linear Regression Mean Squared Error: {mse:.4f}")

# 2

accuracy = accuracy_score(y_test, y_pred_lin_class)
print(f"Linear Regression Misclassification Error: {1 - accuracy:.4f}")

# 3

new_X = np.empty((150,14), dtype=np.ndarray)
for i in range(4):
    new_X[:,i] = X[:,i]

k = 4
for i in range(4):
    for j in range(i, 4):
        new_X[:,k] = X[:,i] * X[:,j]
        k += 1


X_train, X_test, y_train, y_test = train_test_split(new_X, y, test_size=0.2, random_state=random_state)
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

# Predict with Linear Regression
y_pred_lin = lin_reg.predict(X_test)
y_pred_lin_class = np.round(y_pred_lin).astype(int)

print(y_pred_lin_class)

mse = mean_squared_error(y_test, y_pred_lin)
print(f"Linear Regression Mean Squared Error: {mse:.4f}")

accuracy = accuracy_score(y_test, y_pred_lin_class)
print(f"Linear Regression Misclassification Error: {1 - accuracy:.4f}")