import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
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
correlation_matrix.to_csv('ann_correlation_matrix_jpn.csv')

# Calculate and save the covariance matrix
covariance_matrix = x.cov()
covariance_matrix.to_csv('ann_covariance_matrix_jpn.csv')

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


# Create a Artificial Neural Network function
def create_ann(input_shape):
	model = tf.keras.Sequential() #Stacks layers in ANN
	model.add(tf.keras.layers.Dense(128, activation = 'sigmoid', input_shape = (input_shape,))) # Creates a dense layer with 128 nodes
	model.add(tf.keras.layers.Dense(64, activation = 'sigmoid')) # Creates another dense hidden layer with 64 nodes
	model.add(tf.keras.layers.Dense(1, activation = 'sigmoid')) # Creates the output layer in the ANN with 1 node.
	model.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy']) # Compiles the ANN model
	return model

model_original = create_ann(x_train.shape[1])
model_original.fit(x_train, y_train, epochs = 100, batch_size = 32, verbose = 0)
y_pred_original = model_original.predict(x_test)
y_pred_original = (y_pred_original > 0.5).astype(int)

# Accuracy
accuracy_original = accuracy_score(y_test, y_pred_original)
#print(f'Accuracy with Original Dataset: {accuracy_original: 0.4f}\n')

z_score_scaler = StandardScaler()
x_train_z_score = z_score_scaler.fit_transform(x_train)
x_test_z_score = z_score_scaler.transform(x_test)

# Train the ANN model with Z-Score normalized data
model_z_score = create_ann(x_train_z_score.shape[1])
model_z_score.fit(x_train_z_score, y_train, epochs = 100, batch_size = 32, verbose = 0)
y_pred_z_score = model_z_score.predict(x_test_z_score)
y_pred_z_score = (y_pred_z_score > 0.5).astype(int)

# Min/Max Normalization
min_max_scaler = MinMaxScaler()
x_train_min_max = min_max_scaler.fit_transform(x_train)
x_test_min_max = min_max_scaler.transform(x_test)

# Train the ANN model with Min/Max norm data
model_min_max = create_ann(x_train_min_max.shape[1])
model_min_max.fit(x_train_min_max, y_train, epochs = 100, batch_size = 32, verbose = 0)
y_pred_min_max = model_min_max.predict(x_test_min_max)
y_pred_min_max = (y_pred_min_max > 0.5).astype(int)

# Interquartile Range (IQR) Normalization
iqr_scaler = RobustScaler()
x_train_iqr = iqr_scaler.fit_transform(x_train)
x_test_iqr = iqr_scaler.transform(x_test)

# Train the ANN model with IQR norm data
model_iqr = create_ann(x_train_iqr.shape[1])
model_iqr.fit(x_train_iqr, y_train, epochs = 100, batch_size = 32, verbose = 0)
y_pred_iqr = model_iqr.predict(x_test_iqr)
y_pred_iqr = (y_pred_iqr > 0.5).astype(int)



############### ANN with PCA ###############
pca = PCA(n_components = 20)

x_train_original_pca = pca.fit_transform(x_train)
x_test_original_pca = pca.transform(x_test)

# Train the ANN with PCA and Z-score data
model_original_pca = create_ann(x_train_original_pca.shape[1])
model_original_pca.fit(x_train_original_pca, y_train, epochs = 100, batch_size = 32, verbose = 0)
y_pred_original_pca = model_original_pca.predict(x_test_original_pca)
y_pred_original_pca = (y_pred_original_pca > 0.5).astype(int)

# Accuracy
accuracy_original = accuracy_score(y_test, y_pred_original)
accuracy_original_pca = accuracy_score(y_test, y_pred_original_pca)
print(f'Accuracy with Original Dataset: {accuracy_original: 0.4f}')
print(f'Accuracy with PCA on Original Dataset: {accuracy_original_pca: 0.4f}\n')

# Save predictions to a CSV file
original_pca_predictions_df = pd.DataFrame({'True Labels': y_test, 'Predictions': y_pred_original_pca.flatten()})
original_pca_predictions_df.to_csv('ann_pca_predictions_original.csv', index = False)
original_predictions_df = pd.DataFrame({'True Labels': y_test, 'Predictions': y_pred_original.flatten()})
original_predictions_df.to_csv('ann_predictions_original.csv', index = False)

x_train_z_score_pca = pca.fit_transform(x_train_z_score)
x_test_z_score_pca = pca.transform(x_test_z_score)

# Train the ANN with PCA and Z-score data
model_z_score_pca = create_ann(x_train_z_score_pca.shape[1])
model_z_score_pca.fit(x_train_z_score_pca, y_train, epochs = 100, batch_size = 32, verbose = 0)
y_pred_z_score_pca = model_z_score_pca.predict(x_test_z_score_pca)
y_pred_z_score_pca = (y_pred_z_score_pca > 0.5).astype(int)

# Accuracy
accuracy_z_score = accuracy_score(y_test, y_pred_z_score)
accuracy_z_score_pca = accuracy_score(y_test, y_pred_z_score_pca)
print(f'Accuracy with Z-Score Normalization: {accuracy_z_score: 0.4f}')
print(f'Accuracy with Z-Score and PCA: {accuracy_z_score_pca: 0.4f}\n')

# Save predictions to a CSV file
z_score_pca_predictions_df = pd.DataFrame({'True Labels': y_test, 'Predictions': y_pred_z_score_pca.flatten()})
z_score_pca_predictions_df.to_csv('ann_pca_predictions_z_score.csv', index = False)
z_score_predictions_df = pd.DataFrame({'True Labels': y_test, 'Predictions': y_pred_z_score.flatten()})
z_score_predictions_df.to_csv('ann_predictions_z_score.csv', index = False)
#print(f'Predictions saved to ann_pca_predictions.csv')

#pca = PCA(n_components = 10)
x_train_min_max_pca = pca.fit_transform(x_train_min_max)
x_test_min_max_pca = pca.transform(x_test_min_max)

# Train the ANN with PCA and Z-score data
model_min_max_pca = create_ann(x_train_min_max_pca.shape[1])
model_min_max_pca.fit(x_train_min_max_pca, y_train, epochs = 100, batch_size = 32, verbose = 0)
y_pred_min_max_pca = model_min_max_pca.predict(x_test_min_max_pca)
y_pred_min_max_pca = (y_pred_min_max_pca > 0.5).astype(int)

# Accuracy
accuracy_min_max = accuracy_score(y_test, y_pred_min_max)
accuracy_min_max_pca = accuracy_score(y_test, y_pred_min_max_pca)
print(f'Accuracy with Min-Max Normalization: {accuracy_min_max: 0.4f}')
print(f'Accuracy with Min-Max and PCA: {accuracy_min_max_pca: 0.4f}\n')

# Save predictions to a CSV file
min_max_pca_predictions_df = pd.DataFrame({'True Labels': y_test, 'Predictions': y_pred_min_max_pca.flatten()})
min_max_pca_predictions_df.to_csv('ann_pca_predictions_min_max.csv', index = False)
min_max_predictions_df = pd.DataFrame({'True Labels': y_test, 'Predictions': y_pred_min_max.flatten()})
min_max_predictions_df.to_csv('ann_predictions_min_max.csv', index = False)

#pca = PCA(n_components = 10)
x_train_iqr_pca = pca.fit_transform(x_train_iqr)
x_test_iqr_pca = pca.transform(x_test_iqr)

# Train the ANN with PCA and Z-score data
model_iqr_pca = create_ann(x_train_iqr_pca.shape[1])
model_iqr_pca.fit(x_train_iqr_pca, y_train, epochs = 100, batch_size = 32, verbose = 0)
y_pred_iqr_pca = model_iqr_pca.predict(x_test_iqr_pca)
y_pred_iqr_pca = (y_pred_iqr_pca > 0.5).astype(int)

# Accuracy
accuracy_iqr = accuracy_score(y_test, y_pred_iqr)
accuracy_iqr_pca = accuracy_score(y_test, y_pred_iqr_pca)
print(f'Accuracy with IQR Normalization: {accuracy_iqr: 0.4f}')
print(f'Accuracy with IQR and PCA: {accuracy_iqr_pca: 0.4f}')

# Save predictions to a CSV file
iqr_pca_predictions_df = pd.DataFrame({'True Labels': y_test, 'Predictions': y_pred_iqr_pca.flatten()})
iqr_pca_predictions_df.to_csv('ann_pca_predictions_iqr.csv', index = False)
iqr_predictions_df = pd.DataFrame({'True Labels': y_test, 'Predictions': y_pred_iqr.flatten()})
iqr_predictions_df.to_csv('ann_predictions_iqr.csv', index = False)

#z_score_pca_output_file = "ann_pca_predictions.csv"
#predictions_df = pd.DataFrame({"Prediction": y_pred_z_score_pca.flatten()})
#predictions_df.to_csv(z_score_pca_output_file, index = False)
#print(f'Predictions saved to {z_score_pca_output_file}')
