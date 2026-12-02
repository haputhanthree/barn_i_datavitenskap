# Classifying Red and White Wines

Can a model distinguish red wine from white wine using measurements such as acidity, alcohol content, and density? This [Python notebook](wine-quality-classification.ipynb) compares seven classifiers on that task. The prediction target is the dataset’s `type` column. The quality rating is one of the inputs.

## Approach and results

After removing rows with missing values, the notebook splits 6,463 wines into 4,847 training samples and 1,616 test samples. It fits a standard scaler on the training data and applies it to the test data.

| Classifier | Test accuracy |
|---|---:|
| Hard-voting ensemble | 99.07% |
| Support vector classifier | 98.95% |
| Random forest | 98.89% |
| K-nearest neighbors | 98.76% |
| Logistic regression | 98.64% |
| Neural network | 98.14% |
| Decision tree | 96.29% |

On the notebook’s saved test split, the ensemble classified two more wines correctly than the support vector classifier. These results describe a single split with random seed 123. For class-level interpretation, pandas encodes red as 0 and white as 1, while the plotted confusion matrices display those labels in reverse order.

## Run the notebook

1. Download `winequalityN.csv` from the [Wine Quality dataset on Kaggle](https://www.kaggle.com/datasets/rajyellow46/wine-quality).
2. Open the notebook in Jupyter with pandas, NumPy, Matplotlib, seaborn, scikit-learn, and TensorFlow installed.
3. Set `dataPath` in the first data-loading cell to the location of the CSV, then run the cells in order.
