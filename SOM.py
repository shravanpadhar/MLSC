# 1) Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler
from minisom import MiniSom

# 2) Load dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
print("Shape:", X.shape)
print(X.head())

# 3) Dataset information
X.info()
print(X.describe())

# 4) Check missing values
print("Missing values:")
print(X.isnull().sum())

# 5) Normalize data to the range 0 to 1
scaler = MinMaxScaler()
X_norm = scaler.fit_transform(X)
print(X_norm[:5])

# 6) Initialize the SOM
som = MiniSom(x=10, y=10, input_len=4, sigma=1.5,
              learning_rate=0.5, random_seed=42)
som.pca_weights_init(X_norm)

# 7) Train the SOM
som.train_random(X_norm, 10000, verbose=True)
print("Quantization Error:", som.quantization_error(X_norm))
print("Topographic Error:", som.topographic_error(X_norm))

# 8) Visualize the U-Matrix
plt.figure(figsize=(8, 6))
plt.pcolor(som.distance_map().T, cmap='bone_r')
plt.colorbar(label='Distance between neurons')
plt.title('SOM U-Matrix')
plt.xlabel('SOM X')
plt.ylabel('SOM Y')
plt.show()