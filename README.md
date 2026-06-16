# Heart Disease Prediction API

## Project Overview

This project develops an end-to-end Machine Learning solution for predicting the likelihood of heart disease based on patient health indicators.

The workflow covers:

* Exploratory Data Analysis (EDA)
* Data Preprocessing
* Feature Scaling
* Machine Learning Model Training
* Hyperparameter Optimization
* Model Evaluation
* FastAPI Deployment
* Docker Containerization

The final model is deployed as a REST API that allows users to submit patient information and receive a heart disease risk prediction.

---

## Business Problem

Heart disease remains one of the leading causes of death worldwide.

Early identification of high-risk patients can improve treatment outcomes, support preventive care, and reduce healthcare costs.

This project demonstrates how machine learning can assist healthcare professionals by providing data-driven risk predictions.

Potential benefits include:

* Early disease detection
* Clinical decision support
* Better patient monitoring
* Reduced healthcare costs
* Improved healthcare analytics

---

## Dataset

The dataset contains medical records collected from patients and includes several cardiovascular health indicators.

### Target Variable

* **0** → No Heart Disease
* **1** → Heart Disease

### Original Features

* Age
* Sex
* Chest Pain Type
* Resting Blood Pressure
* Cholesterol
* Fasting Blood Sugar
* Resting ECG
* Maximum Heart Rate Achieved
* Exercise Induced Angina
* Oldpeak
* ST Slope
* Number of Major Vessels
* Thalassemia

---

## Exploratory Data Analysis (EDA)

The dataset was analyzed to:

* Understand feature distributions
* Explore class balance
* Detect potential outliers
* Investigate correlations between variables
* Identify patterns related to heart disease

Several visualizations were created to better understand patient characteristics and disease risk factors.

---

## Data Preprocessing

The following preprocessing steps were applied:

* Missing value inspection
* Duplicate value inspection
* Feature selection
* Feature scaling using StandardScaler
* Train-Test Split

These steps improve model performance and ensure reliable predictions.

---

## Machine Learning Models

Several classification algorithms were evaluated:

* Logistic Regression
* Decision Tree
* Random Forest

### Final Model

**Random Forest Classifier**

Reasons for selection:

* Strong predictive performance
* Robustness to noisy data
* Ability to model non-linear relationships
* Reduced overfitting risk
* Good feature importance interpretation

---

## Hyperparameter Optimization

GridSearchCV was used to identify the optimal Random Forest configuration.

This process improved model performance by systematically evaluating multiple parameter combinations.

---

## Model Evaluation

The model was evaluated using multiple classification metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

Using multiple metrics provides a more complete assessment of classification performance than accuracy alone.

---

## Key Insights

Feature importance analysis identified several influential predictors of heart disease risk.

Top contributing features include:

* Chest Pain Type
* Maximum Heart Rate Achieved
* Exercise Induced Angina
* Oldpeak
* Number of Major Vessels

These features demonstrated strong predictive value in the final model.

---

## API Deployment

The trained Random Forest model is deployed using FastAPI.

### Endpoint

**POST /predict**

The API accepts patient health information and returns a heart disease risk prediction.

### Example Request

```json
{
  "age": 52,
  "gender": "male",
  "chest_pain_type": "non_anginal_pain",
  "resting_blood_pressure": 130,
  "cholesterol": 240,
  "fasting_blood_sugar": "normal",
  "resting_ecg": "normal",
  "max_heart_rate": 150,
  "exercise_induced_angina": "no",
  "oldpeak": 1.2,
  "st_slope": "flat",
  "major_vessels": 0,
  "thalassemia": "normal"
}
```

### Example Response

```json
{
  "prediction": 1,
  "risk": "High Risk"
}
```

---

## User-Friendly API Design

Unlike the original dataset encoding, the API accepts human-readable values instead of numerical codes.

Examples:

* gender → male / female
* fasting_blood_sugar → normal / high
* exercise_induced_angina → yes / no
* chest_pain_type → descriptive categories

This improves usability and makes the API easier to understand and integrate.

---

## API Features

| Field                   | Description                       |
| ----------------------- | --------------------------------- |
| age                     | Patient age                       |
| gender                  | male / female                     |
| chest_pain_type         | Chest pain category               |
| resting_blood_pressure  | Resting blood pressure            |
| cholesterol             | Serum cholesterol level           |
| fasting_blood_sugar     | normal / high                     |
| resting_ecg             | ECG result                        |
| max_heart_rate          | Maximum heart rate achieved       |
| exercise_induced_angina | yes / no                          |
| oldpeak                 | ST depression induced by exercise |
| st_slope                | ST segment slope                  |
| major_vessels           | Number of major vessels           |
| thalassemia             | Thalassemia test result           |

---

## Interactive API Documentation

FastAPI automatically generates interactive Swagger documentation.

Run the API:

```bash
python -m uvicorn api.app:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

Users can test the prediction endpoint directly from the browser.

---

## API Demo

![API Demo](reports/figures/api_demo.png)

---

## Docker Support

The project includes Docker support for containerized deployment.

### Build Docker Image

```bash
docker build -t heart-disease-api .
```

### Run Docker Container

```bash
docker run -p 8000:8000 heart-disease-api
```

---

## Project Structure

```text
heart-disease-prediction/

├── api/
│   └── app.py
│
├── data/
│   └── heart.csv
│
├── models/
│   ├── best_model.pkl
│   ├── optimized_model.pkl
│   └── scaler.pkl
│
├── notebooks/
│   └── heart.ipynb
│
├── reports/
│   └── figures/
│       └── api_demo.png
│
├── Dockerfile
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Random Forest
* GridSearchCV
* Joblib
* FastAPI
* Uvicorn
* Docker

---

## Business Impact

Accurate heart disease prediction can support healthcare providers by identifying high-risk patients earlier and enabling preventive interventions.

Potential benefits include:

* Improved patient outcomes
* Earlier diagnosis
* Better resource allocation
* Reduced healthcare costs
* Data-driven clinical decisions

---

## Project Storytelling

A healthcare organization wants to identify patients at risk of heart disease using historical medical data.

Patient information was collected, cleaned, analyzed, and used to train multiple machine learning models.

A Random Forest classifier was selected as the final model and deployed through a FastAPI service, enabling real-time risk prediction through a REST API.

The project demonstrates how machine learning can move beyond analysis and become a deployable healthcare decision-support tool.

---

## Conclusion

This project delivers a complete machine learning workflow from data exploration and model development to deployment and API serving.

The final solution combines:

* Machine Learning
* Model Evaluation
* FastAPI Deployment
* Docker Containerization

to provide a practical and deployable heart disease prediction system.

---

## Author

**Farid Faridzmn**

Machine Learning Portfolio Project
