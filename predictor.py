# library imports
import pandas as pd 
from sklearn.linear_model import LinearRegression

# data set reading
mydata = pd.read_csv("data.csv")
x = mydata[["age", "height", "weight", "gender"]]
y = mydata[["calories"]]

# model creation and training
model = LinearRegression()
model.fit(x,y)

cf = model.coef_
print("Coefficient = ", cf)
intercept = model.intercept_
print("Intercept = ", intercept)

# predicting new value
age = int(input("Enter your age:"))
height = int(input("Enter your height(cm):"))
weight = int(input("Enter your weight(kg):"))
gender = int(input("Enter your gender:"))
new_calories = model.predict([[age, height, weight, gender]])
print("Predicted calories = ", new_calories)

