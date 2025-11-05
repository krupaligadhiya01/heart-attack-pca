import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Step 1: Load dataset
data = pd.read_csv(r"C:\Users\DELL\OneDrive\Desktop\306\Heart Attack Data Set.csv")
print("First 5 rows:\n", data.head())

# Step 2: Separate features and target
y = data['target']
X = data.drop('target', axis=1)

# Step 3: Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Apply PCA (2 components for easy visualization)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Step 5: Show explained variance ratio
print("\nExplained variance ratio:", pca.explained_variance_ratio_)

# Step 6: Plot PCA scatter plot
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='plasma', s=60, edgecolor='k')
plt.title("PCA - 2D Projection of Heart Attack Data")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label='Target')
plt.show()

# Step 7: Scree plot (explained variance by each component)
pca_full = PCA().fit(X_scaled)
plt.figure(figsize=(7,5))
plt.plot(range(1, len(pca_full.explained_variance_ratio_)+1),
         pca_full.explained_variance_ratio_, marker='o')
plt.title("Scree Plot - PCA Explained Variance")
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.show()
