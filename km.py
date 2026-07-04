import numpy as np 
import pandas as pd 
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt 


df=pd.read_csv("Mall_Customers.csv")
# print(df.head())
print(df.isnull().sum())
X=df[['Annual Income (k$)','Spending Score (1-100)']]
# print(df.columns)
plt.scatter(df['Annual Income (k$)'],df['Spending Score (1-100)'])
plt.show()
km=KMeans(n_clusters=5,random_state=42)
y_predicted=km.fit_predict(X)
print(y_predicted)
plt.scatter(df['Annual Income (k$)'],df['Spending Score (1-100)'],c=y_predicted)
plt.scatter(km.cluster_centers_[:,0],km.cluster_centers_[:,1],s=250,c='red',marker='X')
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation")
plt.show()
sse = []
for i in range(1, 11):
    km = KMeans(n_clusters=i,random_state=42)
    km.fit(X)
    sse.append(km.inertia_)
plt.plot(range(1, 11),sse,marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("SSE")
plt.title("Elbow Method")
plt.show()