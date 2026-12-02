# Wine Quality Prediction

In autumn 2022, Group 4 studied whether wine chemistry and wine type could predict a wine’s quality category. The project was part of DAT121, *Introduction Course for Data Scientists*, at the Norwegian University of Life Sciences (NMBU).

**Group members** — Amila Prasanna Haputhanthri, Bikesh Shrestha, Navneet Sharma, and Razieh Kaveh.

## Course project — Predicting wine quality

The group converted the observed quality scores (3–9) into two classes: **normal** for scores of 5 or below and **best** for scores of 6 or above. We explored feature distributions and correlations, removed rows with missing values, and capped outliers using z-score or interquartile-range thresholds according to each feature’s skewness. Ten principal components captured more than 90% of the variance.

We compared decision trees, random forests, k-nearest neighbors, support vector machines, AdaBoost, and Gaussian naïve Bayes. The final report records **81.43% accuracy** for the tuned random forest, the highest of the six classifiers.

## Repository notebook — Identifying red and white wines

Can a model distinguish red wine from white wine using measurements such as acidity, alcohol content, and density? This [Python notebook](wine-quality-classification.ipynb) compares seven classifiers on that task. The prediction target is the dataset’s `type` column. The quality rating is one of the inputs.

### Notebook results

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

### Run the notebook

1. Download `winequalityN.csv` from the [Wine Quality dataset on Kaggle](https://www.kaggle.com/datasets/rajyellow46/wine-quality).
2. Open the notebook in Jupyter with pandas, NumPy, Matplotlib, seaborn, scikit-learn, and TensorFlow installed.
3. Set `dataPath` in the first data-loading cell to the location of the CSV, then run the cells in order.
