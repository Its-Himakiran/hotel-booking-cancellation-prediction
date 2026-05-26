# Hotel Booking Cancellation Prediction

A classification project comparing machine learning and deep learning models to predict hotel booking cancellations using historical reservation data.

## Repository Name
`hotel-booking-cancellation-prediction`

## Description
This project analyzes hotel booking data and builds predictive models to determine whether a reservation will be canceled. It includes data preprocessing, exploratory data analysis, multiple machine learning classifiers, a deep learning model, and a comparison of model performance.

## Project Contents
- `Himakiran_HotelBooking_ML_DL_Project.ipynb`: The main notebook containing the full workflow.
  - Data upload and loading
  - Data cleaning and preprocessing
  - Encoding categorical data and scaling
  - Train/test split
  - Model training for Logistic Regression, Decision Tree, Random Forest, KNN, and a Deep Learning model
  - Accuracy evaluation and confusion matrix for the best model
  - Comparison chart of model accuracies

## Key Steps
1. Load and clean the dataset
2. Remove personally identifiable information and leakage columns
3. Handle missing values
4. Encode categorical features using `LabelEncoder`
5. Scale features using `StandardScaler`
6. Train and evaluate several ML models
7. Train a deep neural network with TensorFlow/Keras
8. Compare model accuracies and identify the best model

## Requirements
- Python 3.x
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- tensorflow

## How to Run
1. Open the notebook `Himakiran_HotelBooking_ML_DL_Project.ipynb` in Jupyter or Colab.
2. Upload the hotel booking dataset when prompted.
3. Run all cells.

## Notes
- The notebook is designed for interactive execution, especially in Google Colab.
- The dataset should contain an `is_canceled` target column.
- Some columns are dropped for privacy and leak prevention before modeling.

## Outcome
The notebook prints the accuracy of each model, displays a confusion matrix for the Random Forest model, and shows a bar chart comparing model performance. It also identifies the best-performing model based on test accuracy.
