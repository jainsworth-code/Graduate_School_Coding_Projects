import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
#from ucimlrepo import fetch_ucirepo
# pip install ucimlrepo


# Load in Diabetes dataset from UC Irvine Repository
# UCI repo code
# fetch dataset 
#cdc_diabetes_health_indicators = fetch_ucirepo(id=891) 
  
# data (as pandas dataframes) 
#x = cdc_diabetes_health_indicators.data.features 
#y = cdc_diabetes_health_indicators.data.targets 
  
# metadata 
#print(cdc_diabetes_health_indicators.metadata) 
  
# variable information 
#print(cdc_diabetes_health_indicators.variables) 


# Load in .csv Dataset
data = pd.read_csv('diabetes_binary_5050split_health_indicators_BRFSS2015.csv')
#data = pd.read_csv('test_diabetes_split.csv')

# Seperate the Features from the Target
# Features (20) All rows and columns except the target rows and columns
x = data.iloc[:,1:] # Reads everything but the feature in the first row (target feature)
#x = data.iloc[:, :,-1] # Reads everything but the last feature (target feature)

# Target is in the first column (1) Only the rows in the first column
y = data.iloc[:,0] # The target data is at the beginning of the dataset
#y = data.iloc[:,-1] # The target data is at the end of the dataset

# Split the Diabetes dataset into training and testing data
#x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2)
# 80% of the data is used for training and 20% of the data is used for testing.

# Calculate and save the correlation matrix
correlation_matrix  = x.corr()
correlation_matrix.to_csv('knn_correlation_matrix_jpn.csv')

# Calculate and save the covariance matrix
covariance_matrix = x.cov()
covariance_matrix.to_csv('knn_covariance_matrix_jpn.csv')

# Correlation Matrix Heatmap
#plt.figure(figsize=(12,10))
#sns.heatmap(correlation_matrix, annot = True, cmap = 'coolwarm', fmt = '.2f')
#plt.title("Correlation Matrix")
#plt.show()

# Covariance Matrix Heatmap
#plt.figure(figsize=(12,10))
#sns.heatmap(covariance_matrix, annot = True, cmap = 'coolwarm', fmt = '.2f')
#plt.title("Covariance Matrix")
#plt.show()

knn_original = KNeighborsClassifier(n_neighbors = 5)
knn_original.fit(x_train, y_train)
y_pred_original = knn_original.predict(x_test)
accuracy_original = accuracy_score(y_test, y_pred_original)

print(f'Accuracy with Original Data (no norm/PCA): {accuracy_original: .4f}\n')

# Standard Scaling
standard_scaler = StandardScaler()
x_train_standard = standard_scaler.fit_transform(x_train)
x_test_standard = standard_scaler.transform(x_test)

knn_original_standard = KNeighborsClassifier(n_neighbors = 5)
knn_original_standard.fit(x_train_standard, y_train)
y_pred_original_standard = knn_original_standard.predict(x_test_standard)
accuracy_original_standard = accuracy_score(y_test, y_pred_original_standard)

# Min-Max Scaling
min_max_scaler = MinMaxScaler()
x_train_min_max = min_max_scaler.fit_transform(x_train)
x_test_min_max = min_max_scaler.transform(x_test)

knn_original_min_max = KNeighborsClassifier(n_neighbors = 5)
knn_original_min_max.fit(x_train_min_max, y_train)
y_pred_original_min_max = knn_original_min_max.predict(x_test_min_max)
accuracy_original_min_max = accuracy_score(y_test, y_pred_original_min_max)

# Robust Scaling
robust_scaler = RobustScaler()
x_train_robust = robust_scaler.fit_transform(x_train)
x_test_robust = robust_scaler.transform(x_test)

knn_original_robust = KNeighborsClassifier(n_neighbors = 5)
knn_original_robust.fit(x_train_robust, y_train)
y_pred_original_robust = knn_original_robust.predict(x_test_robust)
accuracy_original_robust = accuracy_score(y_test, y_pred_original_robust)

def apply_pca_knn(x_train, x_test, y_train, y_test, n_components = 0.95):
	pca = PCA(n_components = n_components)
	x_train_pca = pca.fit_transform(x_train)
	x_test_pca = pca.transform(x_test)

	# Save PCA-transformed data to CSV
	#pd.DataFrame(x_train_pca, columns = [f'PC{i+1}' for i in range(n_components)]).to_csv('x_train_pca.csv', index = False)
	#pd.DataFrame(x_test_pca, columns = [f'PC{i+1}' for i in range(n_components)]).to_csv('x_test_pca.csv', index = False)

	# Display PCA components and explained variance
	components_df = pd.DataFrame(pca.components_, columns = x.columns, index = [f'PC{i+1}' for i in range(n_components)])
	components_df.to_csv('pca_components_knn.csv', index = True)
	#print("PCA Conponents:")
	#print(components_df)

	knn = KNeighborsClassifier(n_neighbors = 5)
	knn.fit(x_train_pca, y_train)
	y_pred_pca = knn.predict(x_test_pca)
	accuracy = accuracy_score(y_test, y_pred_pca)

	return accuracy, pca.explained_variance_ratio_


# Standard Scaling
#standard_scaler = StandardScaler()
#x_train_standard = standard_scaler.fit_transform(x_train)
#x_test_standard = standard_scaler.transform(x_test)

accuracy_standard, variance_standard = apply_pca_knn(x_train_standard, x_test_standard, y_train, y_test)
print(f'Accuracy with Original Standard Scaling: {accuracy_original_standard: .4f}')
print(f'Accuracy with PCA Standard Scaling: {accuracy_standard: .4f}')
print(f'Explained variance ratio: {variance_standard}\n')

# Min-Max Scaling
#min_max_scaler = MinMaxScaler()
#x_train_min_max = min_max_scaler.fit_transform(x_train)
#x_test_min_max = min_max_scaler.transform(x_test)

accuracy_min_max, variance_min_max = apply_pca_knn(x_train_min_max, x_test_min_max, y_train, y_test)
print(f'Accuracy with Original Min Max Scaling: {accuracy_original_min_max: .4f}')
print(f'Accuracy with PCA Min Max Scaling: {accuracy_min_max: .4f}')
print(f'Explained variance ratio: {variance_min_max}\n')

# Robust Scaling
#robust_scaler = RobustScaler()
#x_train_robust = robust_scaler.fit_transform(x_train)
#x_test_robust = robust_scaler.transform(x_test)

accuracy_robust, variance_robust = apply_pca_knn(x_train_robust, x_test_robust, y_train, y_test)
print(f'Accuracy with Original Robust Scaling: {accuracy_original_robust: .4f}')
print(f'Accuracy with robust Scaling and PCA: {accuracy_robust: .4f}')
print(f'Explained variance ratio: {variance_robust}\n')

# Save the results to CSV
results_df = pd.DataFrame({
	"Metric": ["Original Accuracy (Standard)", "PCA Accuracy (Standard)", "Explained Variance Ratio (Standard)",
				"Original Accuracy (MinMax)", "PCA Accuracy (MinMax)", "Explained Variance Ratio (MinMax)", 
				"Original Accuracy (Robust)", "PCA Accuracy (Robust)", "Explained Variance Ratio (Robust)"],
	"Value": [accuracy_original_standard, accuracy_standard, variance_standard.tolist(),
			accuracy_original_min_max, accuracy_min_max, variance_min_max.tolist(),
			accuracy_original_robust, accuracy_robust, variance_robust.tolist()]
	})

results_df.to_csv("scaling_accuracy_and_pca_results_w-wo.csv", index = False)