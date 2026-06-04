import pandas as pd

df = pd.read_csv("sales_data.csv")
print(df.head())

print(df.isnull().sum())

print(df.duplicated().sum())

df = df.drop_duplicates()

print(df.describe())

import seaborn as sns
import matplotlib.pyplot as plt

sns.heatmap(df.corr(),annot=True,cmap='Blues')
plt.show()

sns.pairplot(df)
plt.show()

X = df[['TV','Radio','Newspaper']]

y = df['Sales']

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train,y_train)

predictions = model.predict(X_test)

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

mae = mean_absolute_error(y_test,predictions)
mse = mean_squared_error(y_test,predictions)
r2 = r2_score(y_test,predictions)

print(mae)
print(mse)
print(r2)

coefficients = pd.DataFrame({
    'Feature':X.columns,
    'Coefficient':model.coef_
})

print(coefficients)

import joblib

joblib.dump(model, 'sales_model.pkl')
print("Model saved successfully!")
