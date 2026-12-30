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

Compare candidate classifiers using training and CV error.

1. Scale features using training statistics.
2. Train with logits-aware loss.
3. Convert logits to probabilities.
4. Threshold probabilities into class labels.
5. Compare training and CV errors.
6. Test the best model.

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.optimizers import Adam
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# 1. Create train, cross-validation, and test sets.
X, y = make_moons(n_samples=1500, noise=0.22, random_state=42)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y
)
X_cv, X_test, y_cv, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# 2. Scale features. Fit only on the training set.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_cv = scaler.transform(X_cv)
X_test = scaler.transform(X_test)

# 3. Build fresh instances of candidate architectures.
def build_models(input_dim: int):
    model_small = Sequential(
        [
            Dense(16, activation="relu", input_shape=(input_dim,)),
            Dense(1, activation="linear"),  # Logits, not probabilities.
        ],
        name="model_small",
    )

    model_medium = Sequential(
        [
            Dense(32, activation="relu", input_shape=(input_dim,)),
            Dense(16, activation="relu"),
            Dense(1, activation="linear"),
        ],
        name="model_medium",
    )

    model_large = Sequential(
        [
            Dense(64, activation="relu", input_shape=(input_dim,)),
            Dense(32, activation="relu"),
            Dense(16, activation="relu"),
            Dense(1, activation="linear"),
        ],
        name="model_large",
    )

    return [model_small, model_medium, model_large]


def eval_misclassification_error(model, X_data, y_data, threshold=0.5):
    logits = model.predict(X_data, verbose=0)
    probs = tf.math.sigmoid(logits).numpy().reshape(-1)
    preds = (probs >= threshold).astype(int)
    return np.mean(preds != y_data)


# 4. Train each candidate and compare training and CV error.
models = build_models(input_dim=X_train.shape[1])
results = []

for model in models:
    model.compile(
        optimizer=Adam(learning_rate=1e-2),
        loss=BinaryCrossentropy(from_logits=True),
    )

    model.fit(
        X_train,
        y_train,
        epochs=60,
        batch_size=32,
        verbose=0,
    )

    train_err = eval_misclassification_error(model, X_train, y_train)
    cv_err = eval_misclassification_error(model, X_cv, y_cv)
    results.append((model.name, train_err, cv_err, model))

print(f"{'Model':<14} {'Train Err':>10} {'CV Err':>10}")
print("-" * 36)
for name, train_err, cv_err, _ in results:
    print(f"{name:<14} {train_err:>10.4f} {cv_err:>10.4f}")

# 5. Select by CV error, then evaluate once on the test set.
best_name, best_train_err, best_cv_err, best_model = min(
    results, key=lambda result: result[2]
)
test_err = eval_misclassification_error(best_model, X_test, y_test)

sample_logits = best_model.predict(X_cv[:5], verbose=0)
sample_probs = tf.math.sigmoid(sample_logits).numpy().reshape(-1)
print(f"\nBest model: {best_name} | Test Err: {test_err:.4f}")
print("Sample CV probabilities:", np.round(sample_probs, 3))
```

## Decision Tree

A decision tree chooses a feature split that reduces uncertainty about the class. In this cat example, `p₁` is the fraction of cats at a node, and `H(p₁)` is the binary entropy at that node.

```mermaid
flowchart TD
    root(("All Animals<br/>H(p₁, root)"))
    split(("Ear Shape?"))
    pointy(("Pointy ears<br/>w_left · H(p₁, left)"))
    round(("Floppy / round ears<br/>w_right · H(p₁, right)"))

    root --> split
    split --> pointy
    split --> round
```

The information gain is the entropy before the split minus the weighted entropy of its two branches:

$$
\begin{aligned}
\text{IG} &= H(p_{1,\text{root}}) \\
&\quad - \left(
w_{\text{left}} \cdot H(p_{1,\text{left}})
+ w_{\text{right}} \cdot H(p_{1,\text{right}})
\right)
\end{aligned}
$$

Here, `w_left` and `w_right` are the fractions of examples that go to each branch. A larger information gain means the split does a better job separating cats from non-cats.

### Pre-pruning Stopping Criteria

Stop growing a branch when any of these conditions is met:

1. **Pure node:** All examples belong to one class, so entropy or impurity is zero.
2. **Maximum depth:** The tree has reached its `max_depth` limit.
3. **Minimum samples to split:** The node has fewer than `min_samples_split` examples, or there are no features left to split on.
4. **Minimum gain or leaf size:** The best available information gain is below its threshold, or a proposed split would create a leaf with fewer than `min_samples_leaf` examples.

## Bias/Variance

| J_train | J_cv | Diagnosis |
|---|---|---|
| High | High | High Bias |
| Low | High | High Variance |
| High | Much higher | High Bias + High Variance |
| Low | Low | Good fit |

### High Variance: 3 Fixes

1. Get more training data.
2. Try fewer features (lower-degree polynomials).
3. Increase λ (regularization), pushing weights toward 0.

### High Bias: 3 Fixes

1. Do not add training data; it will converge to high error.
2. Add more features (higher-degree polynomials).
3. Decrease λ (regularization).
