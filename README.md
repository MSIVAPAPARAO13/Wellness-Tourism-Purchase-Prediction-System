# 📊 Wellness Tourism Purchase Prediction System

A machine learning-based application that predicts whether a customer is likely to purchase a **wellness tourism package** by analyzing customer demographics, travel behavior, and interaction-related information.

The project implements a complete **end-to-end machine learning workflow** — from data preprocessing and feature engineering to model comparison, business-oriented threshold optimization, model serialization, and real-time Flask deployment.

---

## 🚀 Project Overview

Tourism businesses often need to identify customers who are most likely to purchase specific travel packages.

This project uses machine learning to estimate a customer's **purchase probability** and convert that probability into an actionable prediction.

### Workflow

```text
Raw Customer Data
       ↓
Data Cleaning
       ↓
Feature Engineering
       ↓
Categorical Encoding
       ↓
Numerical Scaling
       ↓
Train / Test Split
       ↓
Multiple ML Models
       ↓
Model Evaluation
       ↓
XGBoost Selection
       ↓
Probability Threshold Optimization
       ↓
Model Serialization
       ↓
Flask Web Application
       ↓
Real-Time Purchase Prediction
```

---

## ✨ Key Features

* 📊 End-to-end Machine Learning Pipeline
* 🧹 Data Cleaning and Preprocessing
* ⚙️ Feature Engineering
* 🔤 Categorical Feature Encoding
* 📏 Numerical Feature Scaling
* 🤖 Multiple Machine Learning Model Comparison
* 📈 ROC-AUC Evaluation
* 📊 Accuracy and F1-Score Evaluation
* 🔍 Overfitting Analysis
* 🎯 Business-Oriented Probability Threshold Optimization
* 🏆 XGBoost Final Model
* 💾 Model and Preprocessor Serialization
* 🌐 Flask Web Application
* 📋 Real-Time Customer Prediction
* 📊 Interactive Chart.js Performance Dashboard

---

## 🧠 Machine Learning Models

Multiple classification algorithms are evaluated before selecting the final model.

The project compares:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. AdaBoost
6. XGBoost

### Final Model

**XGBoost Classifier**

XGBoost is selected as the final model based on the project's model evaluation and business decision requirements.

---

## ⚙️ Data Preprocessing

The machine learning pipeline includes preprocessing for both numerical and categorical features.

### Numerical Features

Numerical variables are standardized using:

```text
StandardScaler
```

### Categorical Features

Categorical variables are transformed using:

```text
OneHotEncoder
```

### Combined Preprocessing

The preprocessing workflow is organized using:

```text
ColumnTransformer
```

This ensures that the same preprocessing pipeline used during training can also be reused during prediction.

---

## 🔧 Feature Engineering

The project performs feature engineering to create more useful model inputs from the available customer and travel information.

One of the derived features is:

```text
TotalVisiting
```

which combines relevant visitor-related information into a single feature.

Feature engineering helps transform raw customer attributes into features that are more suitable for machine learning.

---

## 📊 Model Evaluation

The models are evaluated using multiple metrics instead of relying on a single score.

### Evaluation Metrics

* Accuracy
* F1-Score
* ROC-AUC
* ROC Curve
* Train ROC-AUC
* Test ROC-AUC

### Overfitting Analysis

Train and test performance are compared to identify potential overfitting and evaluate how well each model generalizes to unseen data.

---

## 🎯 Business-Oriented Threshold Optimization

A standard binary classifier often uses:

```text
0.50
```

as the probability threshold.

This project uses a business-driven threshold of:

```text
0.35
```

### Decision Logic

```text
Predicted Probability >= 0.35
        ↓
     Purchase

Predicted Probability < 0.35
        ↓
   Not Purchase
```

This makes the prediction process configurable according to business objectives rather than relying only on the default classification threshold.

---

## 💾 Model Serialization

The final trained model and preprocessing pipeline are saved and reused during inference.

This avoids retraining the model every time a prediction is requested.

Conceptually:

```text
Training
   ↓
XGBoost Model
   ↓
Save Model
   ↓
Save Preprocessor
   ↓
Flask Application
   ↓
Load Saved Artifacts
   ↓
Predict New Customer
```

---

## 🌐 Flask Web Application

The project includes a Flask-based web application for real-time predictions.

### Prediction Workflow

```text
User enters customer details
          ↓
Flask receives form data
          ↓
Input preprocessing
          ↓
Saved preprocessing pipeline
          ↓
Saved XGBoost model
          ↓
Purchase probability
          ↓
Business threshold
          ↓
Prediction result
```

The application provides a user-friendly interface for entering customer information and receiving a purchase prediction.

---

## 📊 Interactive Dashboard

The project includes a model-performance visualization dashboard using **Chart.js**.

The dashboard can present model evaluation information such as:

* Accuracy
* F1-Score
* ROC-AUC

This makes model comparison easier to interpret from a business perspective.

---

## 🛠️ Tech Stack

### Programming Language

* Python

### Data Processing

* Pandas
* NumPy

### Machine Learning

* Scikit-learn
* XGBoost

### Web Application

* Flask
* HTML
* CSS

### Visualization

* Chart.js

### Model Persistence

* Pickle

### Version Control

* Git
* GitHub

---

## 📁 Project Structure

```text
Wellness-Tourism-Purchase-Prediction-System/
│
├── dataset/
│   └── dataset.csv
│
├── model/
│   ├── model.pkl
│   └── preprocessor.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   └── js/
│
├── train_model.py
├── application.py
├── requirements.txt
├── README.md
└── .gitignore
```

> Adjust folder/file names above to match the exact structure in your repository if any names differ.

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/MSIVAPAPARAO13/Wellness-Tourism-Purchase-Prediction-System.git
```

### 2. Navigate to the Project

```bash
cd Wellness-Tourism-Purchase-Prediction-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### macOS / Linux

```bash
source venv/bin/activate
```

---

## 📦 Install Dependencies

```bash
pip install -r requirements.txt
```

If required dependencies are not already listed, install:

```bash
pip install pandas numpy scikit-learn xgboost flask matplotlib
```

---

## 🧪 Train the Model

Run the model training pipeline:

```bash
python train_model.py
```

The training process includes:

```text
Data Loading
      ↓
Data Cleaning
      ↓
Feature Engineering
      ↓
Preprocessing
      ↓
Model Training
      ↓
Model Comparison
      ↓
Evaluation
      ↓
XGBoost Selection
      ↓
Model Serialization
```

---

## 🌐 Run the Flask Application

Start the application:

```bash
python application.py
```

Open the local application in your browser using the URL displayed by Flask, typically:

```text
http://127.0.0.1:5000
```

---

## 🔮 Prediction Example

A new customer's information is passed to the trained pipeline.

```text
Customer Data
     ↓
Preprocessor
     ↓
XGBoost Model
     ↓
Purchase Probability
     ↓
Threshold = 0.35
     ↓
Will Purchase / Will Not Purchase
```

---

## 🎯 Business Use Case

The system can help wellness tourism companies:

* Identify high-potential customers
* Improve customer targeting
* Support marketing campaign decisions
* Reduce unnecessary marketing expenditure
* Prioritize customers based on predicted purchase probability
* Improve conversion-oriented customer segmentation

---

## 💡 Why This Project?

This project demonstrates the complete lifecycle of a machine learning solution:

```text
Problem Definition
       ↓
Data Preparation
       ↓
Feature Engineering
       ↓
Model Training
       ↓
Model Evaluation
       ↓
Business Decision Optimization
       ↓
Model Deployment
       ↓
Real-Time Prediction
```

It goes beyond simply training a model by connecting the machine learning workflow to a real web application.

---

## 🔐 API Keys / External Services

The core prediction workflow does **not require an external API key**.

The Flask application performs inference locally using the serialized machine learning model and preprocessing pipeline.

```text
External API Keys:
None required
```

---

## 📌 Important ML Concepts Demonstrated

* Supervised Learning
* Binary Classification
* Ensemble Learning
* Gradient Boosting
* XGBoost
* Feature Engineering
* Data Preprocessing
* One-Hot Encoding
* Feature Scaling
* Model Comparison
* ROC-AUC
* F1-Score
* Accuracy
* ROC Curve
* Overfitting Analysis
* Probability Threshold Optimization
* Model Serialization
* Flask Deployment

---

## 🔮 Future Improvements

* 📈 Add advanced hyperparameter optimization
* 🔍 Add SHAP-based feature explainability
* 📊 Add customer segmentation
* 🎯 Add precision/recall analysis
* 📱 Improve responsive UI
* 📉 Add prediction probability visualization
* 🔐 Add authentication and user management
* ☁️ Deploy the application to AWS/Render/Railway
* 🗄️ Store prediction history in a database
* 📊 Add business analytics and customer dashboards

---

## 👨‍💻 Author

**Siva Paparao Medisetti**

GitHub:
https://github.com/MSIVAPAPARAO13

Project Repository:
https://github.com/MSIVAPAPARAO13/Wellness-Tourism-Purchase-Prediction-System

---

## ⭐ Project Highlights

> **An end-to-end machine learning application that predicts wellness tourism purchase intent using multiple classification models, selects XGBoost through comparative evaluation, applies business-driven probability thresholding, and exposes the final model through a Flask web application.**

---

## 📄 License

This project is developed for educational and portfolio purposes.
