# Bike Sharing Demand Prediction

This project predicts daily bike rental demand using machine learning and historical bike-sharing data. The objective is to identify the key factors that influence bike rentals and build a regression model capable of accurately forecasting demand.

## Overview

The project uses the Boom Bike dataset containing temporal, weather, and environmental features such as season, month, temperature, humidity, windspeed, holidays, and working days.

The workflow includes:

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Feature engineering and encoding
* Feature selection using RFE and VIF analysis
* Linear Regression modeling
* Model evaluation using R² score and residual analysis

## Dataset

Boom Bike Dataset (Kaggle):

https://www.kaggle.com/datasets/santhraul/boom-bike-dataset

The dataset contains daily bike rental records along with weather and calendar-related attributes.

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Statsmodels

## Key Findings

The final model identified the following major factors affecting bike demand:

* Temperature (+)
* Year (+)
* Humidity (-)
* Windspeed (-)
* Spring Season (-)
* Severe Weather Conditions (-)

The model achieved an **R² score of approximately 0.80**, explaining nearly 80% of the variation in daily bike rentals.

## Project Files

```text
dataset_fix.py            # Data cleaning and preprocessing
bike_sharing_demand.py    # EDA, feature selection, modeling, and evaluation
Bike Sharing Demand Prediction.pdf
```

## Run the Project

```bash
pip install -r requirements.txt
python dataset_fix.py
python bike_sharing_demand.py
```

## Report

A detailed report containing methodology, visualizations, feature selection, model evaluation, and conclusions is included in this repository.

## References

* Boom Bike Dataset (Kaggle): https://www.kaggle.com/datasets/santhraul/boom-bike-dataset
* Scikit-learn Documentation: https://scikit-learn.org/
* Statsmodels Documentation: https://www.statsmodels.org/
