
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

# Reproducibility
rng = np.random.default_rng(42)

# Generate covariate-response data around a sine curve
n = 80
X = np.sort(rng.uniform(0, 2 * np.pi, size=n)).reshape(-1, 1)

def true_regression_function(x):
    return np.sin(x)

noise_std = 0.3
y = true_regression_function(X.ravel()) + rng.normal(0, noise_std, size=n)

# Fit an intentionally overfitting decision tree
tree = DecisionTreeRegressor(max_depth=12, min_samples_leaf=1, random_state=42)
tree.fit(X, y)

# Prediction grid
X_grid = np.linspace(0, 2 * np.pi, 1000).reshape(-1, 1)
y_true = true_regression_function(X_grid.ravel())
y_tree = tree.predict(X_grid)

# Plot
plt.style.use('default')
plt.figure(figsize=(10, 6))

plt.scatter(X, y, alpha=0.7)
plt.plot(X_grid, y_true, linewidth=2)
plt.step(
    X_grid.ravel(),
    y_tree,
    where="post",
    linewidth=2,
)

#plt.xlabel("x")
#plt.ylabel("y")
plt.legend()
#plt.grid(True, alpha=0.3)
plt.savefig("out.pdf", bbox_inches="tight", transparent=True)
plt.show()













