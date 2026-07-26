import pandas as pd
df = pd.read_csv("dataset/employee_data.csv")
print(df.head())
print("\nDataset Information:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())
from sklearn.preprocessing import LabelEncoder
department_encoder = LabelEncoder()
performance_encoder = LabelEncoder()
df["Department"] = department_encoder.fit_transform(df["Department"])
df["Performance"] = performance_encoder.fit_transform(df["Performance"])
print("\nEncoded Dataset:")
print(df.head())
X = df[[
    "Department",
    "Experience",
    "Attendance",
    "Projects",
    "Training",
    "Feedback"
]]
y = df["Performance"]
print("\nFeatures (X):")
print(X.head())
print("\nTarget (y):")
print(y.head())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
df = pd.read_csv("dataset/employee_data.csv")
print(df.shape)