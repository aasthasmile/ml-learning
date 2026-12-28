# ML Learning

## Regression Model

Training error keeps falling as polynomial degree increases (`x`, `x²`, …, `x¹⁰`). That can be misleading if it is your only measure. Cross-validation (CV) error helps reveal when a model starts memorizing the training data.

| Degree | Curve shape | Training error | CV error | Diagnosis |
|---:|---|---|---|---|
| 1 | Straight line | Higher | Higher | Too simple (high bias) |
| 2–3 | Gentle bend | Low | Lowest | Good fit |
| 10 | Wiggles through every training point | Lowest | Rises | Memorized the training set (high variance) |

### Evaluate Polynomial Degrees

For each degree from 1 to 10, the code:

1. Adds polynomial features (`x`, `x²`, …, `xᵈ`).
2. Scales the features, fitting the mean and standard deviation on the training data only.
3. Trains a linear model.
4. Computes the training error.
5. Applies the same fitted transformations to the CV set and computes the CV error.

```python
train_mses, cv_mses = [], []

for degree in range(1, 11):
    # Fit transforms on the training data only.
    poly = PolynomialFeatures(degree, include_bias=False)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(poly.fit_transform(x_train))

    # Train the model.
    model = LinearRegression().fit(X_train, y_train)

    # Apply the same transforms to the CV set.
    X_cv = scaler.transform(poly.transform(x_cv))

    train_mses.append(
        mean_squared_error(y_train, model.predict(X_train)) / 2
    )
    cv_mses.append(
        mean_squared_error(y_cv, model.predict(X_cv)) / 2
    )

utils.plot_train_cv_mses(
    range(1, 11),
    train_mses,
    cv_mses,
    title="Degree of polynomial vs. train and CV MSEs",
)
```

## Classification Model

For classification, follow the same train/CV workflow without adding polynomial features. Fit the scaler on the training data only, train a classifier, and apply the same scaler to the CV set. Use classification error (the fraction of incorrect predictions) instead of MSE.

For each classifier configuration being evaluated:

1. Scale the training features, fitting the mean and standard deviation on the training data only.
2. Train a classification model.
3. Compute the training classification error.
4. Apply the same fitted scaler to the CV set and compute the CV classification error.

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = LogisticRegression(max_iter=1000).fit(X_train_scaled, y_train)

X_cv_scaled = scaler.transform(X_cv)

train_error = 1 - accuracy_score(y_train, model.predict(X_train_scaled))
cv_error = 1 - accuracy_score(y_cv, model.predict(X_cv_scaled))
```
