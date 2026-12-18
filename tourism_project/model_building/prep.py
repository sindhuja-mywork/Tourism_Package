
# For data manipulation
import pandas as pd
import sklearn

# For data preprocessing and train-test split
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Dataset path
DATASET_PATH = "tourism_project/data/tourism.csv"

# Load the dataset
df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully.")
print(f"Original Dataset Shape: {df.shape}")

# 1. Drop index (first column) and CustomerID (second column)
df.drop(columns=['Unnamed: 0', 'CustomerID'], inplace=True)

print("Dropped Unnamed: 0 and CustomerID columns.")

# 2. Rectify Gender column
df['Gender'] = df['Gender'].replace({
    'Fe male': 'Female'
})

# 3. Rectify MaritalStatus column
df['MaritalStatus'] = df['MaritalStatus'].replace({
    'Unmarried': 'Single'
})

print("Gender and MaritalStatus values rectified.")

# 4. Encode categorical columns
categorical_columns = [
    'TypeofContact',
    'Occupation',
    'Gender',
    'ProductPitched',
    'MaritalStatus',
    'Designation'
]

label_encoder = LabelEncoder()

for col in categorical_columns:
    df[col] = label_encoder.fit_transform(df[col].astype(str))

print("Categorical columns encoded successfully.")

# 5. Define target variable
target_col = 'ProdTaken'

# Split into X (features) and y (target)
X = df.drop(columns=[target_col])
y = df[target_col]

# 6. Perform 70-30 train-test split
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# 7. Save train-test datasets
Xtrain.to_csv("tourism_project/data/Xtrain.csv", index=False)
Xtest.to_csv("tourism_project/data/Xtest.csv", index=False)
ytrain.to_csv("tourism_project/data/ytrain.csv", index=False)
ytest.to_csv("tourism_project/data/ytest.csv", index=False)

print("\nData preparation completed successfully!")

print(f"Training Features Shape: {Xtrain.shape}")
print(f"Testing Features Shape: {Xtest.shape}")
print(f"Training Target Shape: {ytrain.shape}")
print(f"Testing Target Shape: {ytest.shape}")

print("\nData prepared: Train/Test splits written.")
