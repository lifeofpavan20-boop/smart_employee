from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("models/performance_model.pkl")
dept_encoder = joblib.load("models/department_encoder.pkl")
perf_encoder = joblib.load("models/performance_encoder.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    department = request.form["department"]
    experience = int(request.form["experience"])
    attendance = int(request.form["attendance"])
    projects = int(request.form["projects"])
    training = int(request.form["training"])
    feedback = float(request.form["feedback"])

    department = dept_encoder.transform([department])[0]

    data = pd.DataFrame(
        [[department, experience, attendance, projects, training, feedback]],
        columns=[
            "Department",
            "Experience",
            "Attendance",
            "Projects",
            "Training",
            "Feedback"
        ]
    )

    prediction = model.predict(data)
    result = perf_encoder.inverse_transform(prediction)[0]

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)