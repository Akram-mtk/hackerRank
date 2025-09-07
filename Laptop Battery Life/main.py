"""
Laptop Battery Life
https://www.hackerrank.com/challenges/battery/problem
"""

import numpy as np


timeCharged = float(input("how long did you charge your pc ?\n"))



# get data
with open("trainingdata.txt", "r") as file:
    data = file.read().splitlines()
    data = [line.split(",") for line in data]

# convert each element from str to float
data = [[float(x) for x in row] for row in data]

    


trainData = np.array(data[0:100])
# order data
trainData = trainData[trainData[:, 0].argsort()]


# find where the regression change behavior (where it became constant)
breakPoint = len(trainData) - 1
while(breakPoint > 0 and trainData[breakPoint, 1] - trainData[breakPoint-1, 1] < 0.001):
    breakPoint -= 1




feature = trainData[:breakPoint, 0]
label = trainData[:breakPoint, 1]


coeffs = np.polyfit(feature, label, deg=1)   # quadratic fit



if(timeCharged < trainData[breakPoint, 0]):
    print(np.polyval(coeffs, timeCharged))
else:
    print(trainData[:, 1].max())

