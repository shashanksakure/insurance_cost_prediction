import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load the trained linear regression model
MODEL_PATH = "linear_model_insurance.pkl"

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
else:
    model = None

# Single-file HTML template with responsive layout and modern styling
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Medical Insurance Cost Predictor</title>
    <style>
        :root {
            --bg-color: #f4f7fe;
            --card-bg: #ffffff;
            --primary: #4318ff;
            --primary-hover: #3311db;
            --text-dark: #2b3674;
            --text-muted: #a3edba;
            --border-color: #e0e5f2;
            --accent-green: #01b574;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }

        body {
            background-color: var(--bg-color);
            color: var(--text-dark);
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            padding: 20px;
        }

        .container {
            background: var(--card-bg);
            width: 100%;
            max-width: 650px;
            border-radius: 20px;
            padding: 40px;
            box-shadow: 0px 18px 40px rgba(112, 144, 176, 0.12);
        }

        .header {
            text-align: center;
            margin-bottom: 30px;
        }

        .header h1 {
            font-size: 26px;
            font-weight: 700;
            color: var(--text-dark);
            margin-bottom: 8px;
        }

        .header p {
            font-size: 14px;
            color: #707ebe;
        }

        .form-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }

        @media (max-width: 600px) {
            .form-grid {
                grid-template-columns: 1fr;
            }
        }

        .form-group {
            display: flex;
            flex-direction: column;
        }

        .form-group.full-width {
            grid-column: 1 / -1;
        }

        label {
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 8px;
            color: var(--text-dark);
        }

        input, select {
            width: 100%;
            padding: 12px 16px;
            border-radius: 12px;
            border: 1px solid var(--border-color);
            background-color: #f8fafc;
            font-size: 14px;
            color: var(--text-dark);
            outline: none;
            transition: all 0.2s ease-in-out;
        }

        input:focus, select:focus {
            border-color: var(--primary);
            background-color: #ffffff;
            box-shadow: 0 0 0 3px rgba(67, 24, 255, 0.1);
        }

        .btn-submit {
            margin-top: 10px;
            padding: 14px;
            background-color: var(--primary);
            color: white;
            border: none;
            border-radius: 12px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: background-color 0.2s ease;
        }

        .btn-submit:hover {
            background-color: var(--primary-hover);
        }

        .result-box {
            margin-top: 25px;
            padding: 20px;
            border-radius: 14px;
            background-color: #eefbf5;
            border: 1px solid #b7f4d3;
            text-align: center;
        }

        .result-box h2 {
            font-size: 16px;
            color: var(--accent-green);
            margin-bottom: 5px;
        }

        .result-box .price {
            font-size: 28px;
            font-weight: 700;
            color: #0d6842;
        }

        .error-box {
            margin-top: 25px;
            padding: 15px;
            border-radius: 12px;
            background-color: #ffebeb;
            border: 1px solid #ffcdd2;
            color: #c62828;
            text-align: center;
            font-size: 14px;
        }
    </style>
</head>
<body>

<div class="container">
    <div class="header">
        <h1>Insurance Charges Predictor</h1>
        <p>Enter patient details to estimate medical insurance costs</p>
    </div>

    <form method="POST" action="/predict">
        <div class="form-grid">
            <div class="form-group">
                <label for="age">Age</label>
                <input type="number" id="age" name="age" min="18" max="100" placeholder="e.g. 35" required value="{{ form_data.get('age', '') }}">
            </div>

            <div class="form-group">
                <label for="sex">Sex</label>
                <select id="sex" name="sex" required>
                    <option value="0" {% if form_data.get('sex') == '0' %}selected{% endif %}>Female</option>
                    <option value="1" {% if form_data.get('sex') == '1' %}selected{% endif %}>Male</option>
                </select>
            </div>

            <div class="form-group">
                <label for="bmi">BMI</label>
                <input type="number" step="0.1" id="bmi" name="bmi" placeholder="e.g. 27.5" required value="{{ form_data.get('bmi', '') }}">
            </div>

            <div class="form-group">
                <label for="children">Children</label>
                <input type="number" id="children" name="children" min="0" max="10" placeholder="e.g. 2" required value="{{ form_data.get('children', '') }}">
            </div>

            <div class="form-group">
                <label for="smoker">Smoker</label>
                <select id="smoker" name="smoker" required>
                    <option value="0" {% if form_data.get('smoker') == '0' %}selected{% endif %}>No</option>
                    <option value="1" {% if form_data.get('smoker') == '1' %}selected{% endif %}>Yes</option>
                </select>
            </div>

            <div class="form-group">
                <label for="region">Region</label>
                <select id="region" name="region" required>
                    <option value="0" {% if form_data.get('region') == '0' %}selected{% endif %}>Northeast</option>
                    <option value="1" {% if form_data.get('region') == '1' %}selected{% endif %}>Northwest</option>
                    <option value="2" {% if form_data.get('region') == '2' %}selected{% endif %}>Southeast</option>
                    <option value="3" {% if form_data.get('region') == '3' %}selected{% endif %}>Southwest</option>
                </select>
            </div>

            <div class="form-group full-width">
                <button type="submit" class="btn-submit">Calculate Insurance Cost</button>
            </div>
        </div>
    </form>

    {% if prediction_text %}
        <div class="result-box">
            <h2>Estimated Annual Cost</h2>
            <div class="price">${{ prediction_text }}</div>
        </div>
    {% endif %}

    {% if error_text %}
        <div class="error-box">
            {{ error_text }}
        </div>
    {% endif %}
</div>

</body>
</html>
"""

@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML_TEMPLATE, form_data={})

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template_string(
            HTML_TEMPLATE,
            error_text="Model file 'linear_model_insurance.pkl' not found. Please place it in the same directory.",
            form_data=request.form
        )

    try:
        # Extract features in exact order expected by the model: ['age', 'sex', 'bmi', 'children', 'smoker', 'region']
        age = float(request.form.get("age"))
        sex = float(request.form.get("sex"))
        bmi = float(request.form.get("bmi"))
        children = float(request.form.get("children"))
        smoker = float(request.form.get("smoker"))
        region = float(request.form.get("region"))

        features = np.array([[age, sex, bmi, children, smoker, region]])
        
        # Predict medical cost
        prediction = model.predict(features)[0]
        formatted_price = f"{max(0, prediction):,.2f}"

        return render_template_string(
            HTML_TEMPLATE,
            prediction_text=formatted_price,
            form_data=request.form
        )
    except Exception as e:
        return render_template_string(
            HTML_TEMPLATE,
            error_text=f"Error in processing input: {str(e)}",
            form_data=request.form
        )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
