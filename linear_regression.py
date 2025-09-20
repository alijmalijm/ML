import pandas as pd 
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import sklearn.metrics as met
from sklearn.linear_model import LinearRegression

df1=pd.read_csv('G:\پانداس\تمرین های پانداس\movies.csv')
df1.dropna()
df1.head(2)
df1['score'].fillna(df1['score'].mean(),inplace=True)
df1['votes'].fillna(df1['votes'].mean(),inplace=True)
df1['budget'].fillna(df1['budget'].mean(),inplace=True)
df1['gross'].fillna(df1['gross'].mean(),inplace=True)

plt.figure(figsize=(10,4))

#plt.scatter(df1['votes'],df1['budget'],s=10)
plt.scatter(df1['score'],df1['gross'],color='r',s=10)

X=df1[['budget','score','votes']].values
Y=df1['gross'].values
m=len(Y)
print(np.isnan(X).any())

th0=0
th1=0
th2=0
th3=0


alp=0.000001
epoch=10000
X = (X - X.mean(axis=0)) / X.std(axis=0)
Y = (Y - Y.mean()) / Y.std()

for i in range(epoch):
    yp=  th0 + th1*X[:,0] + th2*X[:,1] + th3*X[:,2]
    ee= yp-Y

    d0=1/m * np.sum(ee)
    d1=1/m * np.sum(ee * X[:,0])
    d2=1/m * np.sum(ee * X[:,1])
    d3=1/m * np.sum(ee * X[:,2])

    th0=th0-alp * d0
    th1=th1-alp * d1
    th2=th2-alp * d2
    th3=th3-alp * d3

print(th1,th2,th3,th0)