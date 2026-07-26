import pandas as pd
import random
import os

random.seed(42)

departments = ["IT", "HR", "Finance", "Sales", "Marketing"]
data = []

for i in range(1, 1001):
    experience = random.randint(0, 20)
    attendance = random.randint(70, 100)
    projects = random.randint(1, 15)
    training = random.randint(0, 50)
    feedback = round(random.uniform(2.5, 5.0), 1)
    department = random.choice(departments)

    score = (
        experience * 2 +
        attendance * 0.3 +
        projects * 3 +
        training * 0.2 +
        feedback * 10
    )

    if score >= 90:
        performance = "Excellent"
    elif score >= 75:
        performance = "Good"
    elif score >= 60:
        performance = "Average"
    else:
        performance = "Poor"

    # This MUST be inside the for loop
    data.append([
        i,
        department,
        experience,
        attendance,
        projects,
        training,
        feedback,
        performance
    ])

columns = [
    "Employee_ID",
    "Department",
    "Experience",
    "Attendance",
    "Projects",
    "Training",
    "Feedback",
    "Performance"
]

df = pd.DataFrame(data, columns=columns)

os.makedirs("dataset", exist_ok=True)
df.to_csv("dataset/employee_data.csv", index=False)

print(df.shape)
print(df.head())