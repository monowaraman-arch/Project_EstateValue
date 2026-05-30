# Real Estate Price Prediction

This project predicts house prices using a machine learning model trained on a real estate dataset. The workflow includes data cleaning, exploratory data analysis, feature selection, model comparison, and deployment through a Flask web application.

## Project Overview

The dataset contains housing-related features such as average number of rooms, crime rate, tax rate, pupil-teacher ratio, pollution level, and other area-based indicators. The target column is `MEDV`, which represents the house price value.

After cleaning the dataset, missing values in the `RM` column were filled using the mean value. Several regression models were tested, and Random Forest gave the best performance among the tested algorithms.

## Selected Features

The final model uses these 7 selected input features:

- `RM` - average number of rooms
- `LSTAT` - percentage of lower-status population
- `PTRATIO` - pupil-teacher ratio
- `INDUS` - non-retail business area
- `TAX` - property tax rate
- `NOX` - nitric oxide concentration
- `CRIM` - crime rate

## Model

The trained model is saved as:

```text
real_estate_model.pkl
```

The Flask app loads this saved model and uses it to predict the house price based on user input.

## Files

```text
data.csv                 Dataset
Untitled-1.ipynb         Jupyter notebook for analysis and model training
real_estate_model.pkl    Saved trained Random Forest model
app.py                   Flask web application
templates/index.html     Web page template
static/style.css         Website styling
README.md                Project documentation
```

## How to Run

Install the required libraries if needed:

```bash
pip install flask pandas scikit-learn joblib
```

Run the Flask app:

```bash
python app.py
```

Then open this URL in your browser:

```text
http://127.0.0.1:5000/
```

## Web App

The website provides a simple form where users enter property information. After submitting the form, the app displays the predicted house price from the trained Random Forest model.

## Screenshot

![Real Estate Price Predictor](Screenshots/Screenshot%202026-05-30%20193941.png)

## Result

Random Forest was selected as the final model because it gave the best performance during model comparison, with an R2 score of about `0.68`.
