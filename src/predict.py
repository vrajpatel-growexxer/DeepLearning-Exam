#!/home/grow-lt-361/Code/readmission-dl/.venv/bin/python

import argparse
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

# Define the model class (same as the one used during training)
class ReadmissionModel(nn.Module):
    def __init__(self, input_dim):
        super(ReadmissionModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 1)  # Output layer for binary classification
        self.dropout = nn.Dropout(0.3)  # Dropout to reduce overfitting

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.relu(self.fc3(x))
        x = torch.sigmoid(self.fc4(x))
        return x

# Function to preprocess the input data (test.csv)
def preprocess_data(input_file):
    # Load the CSV file
    df = pd.read_csv(input_file)

    # Extract patient_id if present (needed for output)
    patient_ids = df['patient_id'].values if 'patient_id' in df.columns else np.arange(len(df))

    # Drop 'patient_id' column (if present)
    df.drop(columns=['patient_id'], inplace=True, errors='ignore')

    # Replace invalid age values (999) with the median of valid ages
    df['age'] = df['age'].replace(999, df['age'].median())

    # Handle missing values by filling numerical columns with mean and categorical columns with mode
    numerical_columns = df.select_dtypes(include=['float64', 'int64']).columns
    categorical_columns = df.select_dtypes(include=['object']).columns
    
    df[numerical_columns] = df[numerical_columns].fillna(df[numerical_columns].mean())
    for col in categorical_columns:
        df[col] = df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else df[col].iloc[0])

    # Drop 'admission_date' as it's no longer needed
    df.drop(columns=['admission_date'], inplace=True)

    # Separate features (X)
    X = df

    # Apply preprocessing to categorical and numerical features
    numerical_columns = X.select_dtypes(include=['float64', 'int64']).columns
    categorical_columns = X.select_dtypes(include=['object']).columns

    # Scale numerical features
    numerical_transformer = StandardScaler()
    X_numerical = numerical_transformer.fit_transform(X[numerical_columns])

    # One-Hot encode categorical features
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')
    X_categorical = categorical_transformer.fit_transform(X[categorical_columns]).toarray()

    # Combine numerical and categorical features
    X_processed = np.hstack([X_numerical, X_categorical])

    # Convert to PyTorch tensor
    X_tensor = torch.tensor(X_processed, dtype=torch.float32)

    return X_tensor, patient_ids

# Function to load the model and make predictions
def predict(input_file):
    # Load the model
    model = ReadmissionModel(input_dim=25)  # Set input_dim as needed (make sure to match input size)
    model.load_state_dict(torch.load('readmission_model.pth'))
    model.eval()  # Set model to evaluation mode

    # Preprocess the input data
    X_tensor, patient_ids = preprocess_data(input_file)

    # Make predictions
    with torch.no_grad():
        y_pred = model(X_tensor)
        y_pred = (y_pred > 0.5).float()  # Convert to binary predictions (0 or 1)

    return patient_ids, y_pred.numpy()

# Argument parsing function
def parse_args():
    parser = argparse.ArgumentParser(description="Make predictions on new data using the trained model.")
    parser.add_argument('--input', type=str, help="Path to the input CSV file (test.csv).", required=True)
    parser.add_argument('--output', type=str, help="Path to save the output predictions (prediction.csv).", required=True)
    return parser.parse_args()

if __name__ == "__main__":
    # Parse arguments
    args = parse_args()

    # Make predictions and get patient IDs
    patient_ids, predictions = predict(args.input)

    # Create a DataFrame with patient IDs and predictions
    prediction_df = pd.DataFrame({
        'patient_id': patient_ids,
        'readmitted_30d': predictions.flatten()  # Flatten predictions to ensure they are in the correct shape
    })

    # Save predictions to CSV
    prediction_df.to_csv(args.output, index=False)

    print(f"Predictions saved to {args.output}")