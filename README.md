# ML Learning



##Training set/ Test Set/ ##Cross Validation Set

Pointers:

1. Training error always keeps falling as the polynomial degree x, x², ... x¹⁰ rises, which would mislead you if it were your only measure. The CV(Cross Validaton) error is what reveals when the model has started memorizing.

Degree	Curve shape	Train error	CV error	Diagnosis
1	Straight line	Higher	Higher	Too simple (high bias)
2 to 3	Gentle bend	Low	Lowest	Good fit
10	Wiggles through every training flower	Lowest	Rises	Memorized the training set (high variance)


Follow this -> For each polynomial degree from 1 to 10, it repeats the same five steps:

1.Add polynomial features (x, x², ... xᵈ).
2.Scale them (learn the mean/std on training data).
3.Train a linear model.
4.Compute the training error.
5.Apply the same transforms to the CV set and compute the CV error.


train_mses, cv_mses = [], []

for degree in range(1, 11):
    # Fit transforms on training data only
    poly = PolynomialFeatures(degree, include_bias=False)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(poly.fit_transform(x_train))

    # Train
    model = LinearRegression().fit(X_train, y_train)

    # Apply the SAME transforms to the CV set
    X_cv = scaler.transform(poly.transform(x_cv))

    train_mses.append(mean_squared_error(y_train, model.predict(X_train)) / 2)
    cv_mses.append(mean_squared_error(y_cv, model.predict(X_cv)) / 2)

utils.plot_train_cv_mses(range(1, 11), train_mses, cv_mses,
                         title="degree of polynomial vs. train and CV MSEs")
