# Student Academic Risk Prediction

## Project Overview

This project uses machine learning to predict whether a secondary school student may be academically at risk based on demographic, family, social and school-related information.

The project uses the UCI Student Performance dataset and implements a binary classification model.

## Objective

To identify students who may need additional academic support before their performance deteriorates.

## Dataset

- Source: UCI Student Performance Dataset
- Number of observations: 649
- Number of input features: 30
- Target variable: Academic risk status

**Target definition:**
- At Risk: Final grade (G3) below 10.
- Not At Risk: Final grade (G3) of 10 or above.

The final grade was excluded from the model's input features to prevent target leakage.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SHAP
- Streamlit
- Joblib

## Machine Learning Approach

The project involved:

1. Data exploration and preprocessing.
2. Handling numerical and categorical variables.
3. Feature scaling and one-hot encoding.
4. Training a Logistic Regression classifier.
5. Addressing class imbalance using class weights.
6. Evaluating different classification thresholds.
7. Model evaluation using precision, recall, F1-score and a confusion matrix.
8. Feature importance analysis and SHAP interpretation.
9. Saving and loading the trained model.
10. Building an interactive Streamlit application.

## Model Performance

The final model used a classification threshold of 0.40.

| Metric | Result |
|---|---:|
| Accuracy | 75.38% |
| Precision (At Risk) | 34.21% |
| Recall (At Risk) | 65.00% |
| F1-score (At Risk) | 44.83% |

The model identified 13 out of 20 at-risk students in the test set.

## Application

The Streamlit application allows users to enter student information and receive:

- A predicted academic risk category.
- An estimated probability of being at risk.

## Running the Application Locally

1. Clone this repository.
2. Navigate to the project directory.
3. Create and activate a Python virtual environment.
4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Run the application:

```bash
python -m streamlit run app.py
```

## Limitations

- The dataset is relatively small.
- The classes are imbalanced.
- The model may produce false positives and false negatives.
- Predictions are estimates and should not replace professional academic assessment.

## Future Improvements

- Evaluate additional classification algorithms.
- Improve prediction performance.
- Explore additional student-related features.
- Deploy the application online.

## Author

BSc Mathematics and Computer Science Student
Imani Wanjiru

## Disclaimer

This project is for educational and research purposes. Predictions should be used as an early-warning aid, not as definitive judgments about students.
