"""
Polynomial Regression: Office Prices
https://www.hackerrank.com/challenges/predicting-office-space-price/problem
"""

import numpy as np




# get data from the file and feed data var

data = []
testData = []

with open('data.txt', 'r') as file:
    content = file.read()

content = content.splitlines()

cols, rows = map(int, content[0].split())

for i in range(1, rows + 1):
    # extract line as str
    line = content[i].split()
    # turn line into float data
    line = list(map(float, line))
    data.append(line)

testRows = int(content[rows+1])

for i in range(rows + 2, rows + 1 + testRows + 1):
    # extract line as str
    line = content[i].split()
    # turn line into float data
    line = list(map(float, line))
    testData.append(line)


data = np.array(data)
testData = np.array(testData)








featues = data[:, :2]
prices = data[:, 2]


x1 = featues[:,0]
x2 = featues[:,1]

X_poly = np.column_stack([
    np.ones(len(x1)),   # bias term
    x1,
    x2,
    x1**2,
    x1*x2,
    x2**2
])

# 2. Solve for coefficients (Normal Equation)
theta = np.linalg.inv(X_poly.T @ X_poly) @ X_poly.T @ prices

# 3. Predictions on test data
x1_t = testData[:,0]
x2_t = testData[:,1]

X_test_poly = np.column_stack([
    np.ones(len(x1_t)),
    x1_t,
    x2_t,
    x1_t**2,
    x1_t*x2_t,
    x2_t**2
])

pred = X_test_poly @ theta







for x in (pred):
    print(round(x, 2))

