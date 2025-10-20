# Credit Card Fraud Detection Project

## Setting up the environment

uv venv

uv pip install -r requirements.txt

thats it

## Objective

The goal is to predict which credit card transaction is fraudulent or not. The main difficulty will be in the incredibly biased dataset. 
I will be using the [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023)
I will be randomly taking 980 non-fradulent transactions and 20 fradulent transactions for a total of only 1000 data points.
One thing to note about the dataset is that the categories are anonymized and standardized except for amount, though I will be normalizing it amount anyway.

My plan is to go through 3 approaches, the first one will be a standard neural network, the second one will be a gradient boosted decision tree, and the third one will be a Pipeline approach.
autoencoders xgboost
At the end, both approaches will be tested against the entire dataset, not including the initial 1000.

## Dataset Processing

The dataset has 284315 fraudulent and non-fradulent transactions each.
The dataset will be split into one with a 980:20 split and the other with the rest (567630) transactions.
Amount will be standardized.

## NN Approach

6 Layer NN, Linear and ReLU repeating.
Hidden layer sizes: 128, 64, 32, 16.
Accuracy Test Curve:

![NN_accuracy_curves](images/NN_accuracy_curves.png)

Seems good right? Nope. All of its accuracy is coming from it predicting every point as non-fraudulent.
The recall of class 1 (Percentage of fraudulent test points predicted correctly) is 0.
We can see this when we run the model on the larger dataset. NN Test Accuracy = 0.499 and NN Test F1-score = 0.332


## Gradient Boosted Decision Tree Approach

XGBoost with a maximum depth of 6 and subsample of 0.8.
Accuracy Test Curve:

![XGBoost_accuracy_curves](images/XGBoost_accuracy_curves.png)

Hmm not bad. How does it actually perform on the fradulent data though?
The recall of class 1 (Percentage of fraudulent test points predicted correctly) is 0.5 (2 out of the 4 fraudlent test cases were predicted).
When we run the model on the larger dataset, we get these metrics.

Accuracy:  0.8765
Precision: 0.9997
Recall:    0.7537
F1-score:  0.8594

The recall of class 1 of the larger dataset (Percentage of fraudulent test points predicted correctly) is 0.7537 (75% of the fraudlent test cases were predicted).
283263 non-fraudulent test cases were predicted correctly, 72 were not. 214266 fraudulent test cases were predicted correctly, 70029 were not.


## Pipeline Approach

Can we do even better than this by model chaining (using the output of one model as the input to another)?
Standard Scaler to SMOTE to Random Forest Classifier.
Standard Scaler normalizes all of the data, SMOTE addresses imbalanced datasets by creating new synthetic data points for the minority class, and Random Forest Classifier is an ensemble learning method that combines multiple decision trees's predictions to create a more accurate and robust model.

On the test set it performs suspiciously well. All 196 of the non-fradulent test cases were correctly predicted and all 4 of the non-fraudlent test cases were correctly predicted.
Let's see how it performs on the larger dataset.

For class 0: precision = 0.93, recall = 0.92, f1-score = 0.91, ROC-AUC: 0.9781.
The recall of class 1 of the larger dataset (Percentage of fraudulent test points predicted correctly) is 0.8313 (83% of the fraudlent test cases were predicted).

283110 non-fraudulent test cases were predicted correctly, 225 were not. 236329 fraudulent test cases were predicted correctly, 47966 were not.

## Conclusions

pipeline and smote is strong and marvel rivals needs role queue