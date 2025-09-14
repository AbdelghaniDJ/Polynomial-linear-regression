# polynomial regression

# %%
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# import the dataset 

dataset = pd.read_csv('Position_Salaries.csv')

X = dataset.iloc[: , 1:2].values
y = dataset.iloc[: , 2].values
# %%
"""
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(missing_values=np.nan,strategy="mean")
imputer.fit(X[: , 1:3])
X[: , 1:3] = imputer.transform(X[:,1:3])
"""
# Encoding Categorical Data
"""
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

labelencoder_X = LabelEncoder()
X[:,0] = labelencoder_X.fit_transform(X[:,0])
onehotencoder = ColumnTransformer([("Country", OneHotEncoder(), [0])], remainder = "passthrough")
X = onehotencoder.fit_transform(X)


labelencoder_y = LabelEncoder()
y = labelencoder_y.fit_transform(y)
"""
# splitting the data into training set and test set
"""
from sklearn.model_selection import train_test_split


X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state = 0)

# Feature Scalling

from sklearn.preprocessing import StandardScaler

sc_X = StandardScaler()

X_train = sc_X.fit_transform(X_train)

X_test = sc_X.transform(X_test)
"""
"""
from sklearn.cross_validation import train_test_split
X_train, X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random)"""

# fitting polynomial regression to the dataset
# %%
from sklearn.linear_model import LinearRegression
lin_reg = LinearRegression()
lin_reg.fit(X,y)


from sklearn.preprocessing import PolynomialFeatures 

poly_reg = PolynomialFeatures(degree=4)
X_poly = poly_reg.fit_transform(X)

lin_regg = LinearRegression()
lin_regg.fit(X_poly,y)
# %%

plt.scatter(X, y, color='red')
plt.plot(X, lin_reg.predict(X),color='blue')
plt.title("truth or fluff (linear regression)")
plt.xlabel('position level')
plt.ylabel('salary')
plt.show()   
# %%
"""
X_grid = np.arange(min(X) , max(X), 0.1)
X_grid = X_grid.reshape(len(X_grid),1)"""
plt.scatter(X, y, color='red')
plt.plot(X, lin_regg.predict(poly_reg.fit_transform(X)),color='blue')
plt.title("truth or bluff (polunomial regression")
plt.xlabel('position level')
plt.ylabel('salary')
plt.show()   
# %%
lin_reg.predict([[6.5]])

# %%
lin_regg.predict(poly_reg.fit_transform([[6.5]]))
