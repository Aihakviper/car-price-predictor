  Car Price Predictor

A machine learning project designed to accurately predict the market price of used cars based on their features. This project leverages a robust pipeline for data preprocessing,
feature engineering, and model training, culminating in submissions to a Kaggle competition.


 Project Overview

This project tackles a classic regression problem in machine learning: predicting a continuous value (car price) from a set of features. The workflow encompasses the full data science lifecycle, 
from exploratory data analysis and feature engineering to model selection, hyperparameter tuning, and deployment via Kaggle submissions.


Best Score: 19514.95

Dataset

The dataset contains information about used cars, with the following key features:

| Feature | Description | Type |
| :--- | :--- | :--- |
| `id` | Unique identifier for each car | Numerical |
| `brand` | Manufacturer of the car (e.g., Toyota, BMW) | Categorical |
| `model` | Specific model name | Categorical |
| `model_year` | Year the car was manufactured | Numerical |
| `milage` | Distance the car has been driven (in miles or km) | Numerical |
| `fuel_type` | Type of fuel the car uses (e.g., Petrol, Diesel, Electric) | Categorical |
| `engine` | Engine size (e.g., in liters or cubic centimeters) | Numerical |
| `transmission` | Type of transmission (e.g., Manual, Automatic) | Categorical |
| `ext_col` | Exterior color of the car | Categorical |
| `int_col` | Interior color of the car | Categorical |
| `accident` | Whether the car has been in an accident (Binary) | Categorical |
| `clean_title` | Whether the car has a clean title (Binary) | Categorical |
| `price` | **Target Variable:** The market price of the car | Numerical |

 Installation & Setup

1.  Clone the repository:
    ```bash
    git clone https://github.com/your-username/car-price-predictor.git
    cd car-price-predictor
    ```

2.  Create a virtual environment (recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

 Dependencies

The project requires the following Python libraries:
*   `pandas` & `numpy` for data manipulation
*   `scikit-learn` for machine learning and pipeline construction
*   `xgboost` for the gradient boosting model
*   `matplotlib` & `seaborn` for data visualization
*   `jupyter` for running the notebook (optional)

 Usage

 1. Exploration and Training
The main logic for data loading, preprocessing, and model training is contained in the Jupyter notebook or Python script.

Run the training pipeline:
```bash
python train_model.py
