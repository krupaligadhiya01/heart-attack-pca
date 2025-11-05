import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Read dataset
df = pd.read_csv("Heart Attack Data Set.csv")

# Select only numeric columns
X = df.select_dtypes(include=['float64','int64'])

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA model
pca = PCA(n_components=2)
pc = pca.fit_transform(X_scaled)

# Plot
plt.figure()
plt.scatter(pc[:,0], pc[:,1])
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('PCA Scatter Plot')
plt.show()
