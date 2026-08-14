from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained ML model
model = joblib.load("salary_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get values from HTML form
    experience = float(request.form["experience"])
    test_score = float(request.form["test_score"])
    interview_score = float(request.form["interview_score"])

    # ML prediction
    prediction = model.predict([
        [experience, test_score, interview_score]
    ])

    salary = prediction[0]

    return render_template(
        "index.html",
        prediction=f"₹{salary:,.2f}"
    )


if __name__ == "__main__":
    app.run(debug=True)