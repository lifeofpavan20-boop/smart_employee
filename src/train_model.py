import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
df = pd.read_csv("dataset/employee_data.csv")
le_dept = LabelEncoder()
le_perf = LabelEncoder()

df["Department"] = le_dept.fit_transform(df["Department"])
df["Performance"] = le_perf.fit_transform(df["Performance"])
X = df.drop(["Employee_ID","Performance"], axis=1)
y = df["Performance"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
import joblib
joblib.dump(model, "models/performance_model.pkl")
joblib.dump(le_dept, "models/department_encoder.pkl")
joblib.dump(le_perf, "models/performance_encoder.pkl")

print("Model saved successfully!")