import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import KBinsDiscretizer


iris_data = load_iris()

print(iris_data)
data = iris_data.data[:, :2]
target = iris_data.target

plt.scatter(data[:, 0], data[:, 1], c=target)

plt.title('Choose two separators', size=14)
plt.xlabel('sepal length in cm')
plt.ylabel('sepal width in cm')
plt.show()

left_separator = float(input('left separator: '))
right_separator = float(input('right separator: '))
print()

print(f'Comparison for user-provided breaks')
ratio0 = 100 * np.sum((data[:, 0] < left_separator)[target == 0]) / np.sum(target == 0)
print(f'{iris_data.target_names[0]}: {ratio0}%')
ratio1 = 100 * np.sum(((data[:, 0] > left_separator) & (data[:, 0] < right_separator))[target == 1]) / np.sum(target == 1)
print(f'{iris_data.target_names[1]}: {ratio1}%')
ratio2 = 100 * np.sum((data[:, 0] > right_separator)[target == 2]) / np.sum(target == 2)
print(f'{iris_data.target_names[2]}: {ratio2}%')
print()

x_vals, y_vals = np.meshgrid(
    np.linspace(data[:, 0].min(), data[:, 0].max(), 100),
    np.linspace(data[:, 1].min(), data[:, 1].max(), 100),
)
grid = np.c_[x_vals.ravel(), y_vals.ravel()]

plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)

plt.vlines([left_separator, right_separator], y_vals.min() - 0.1, y_vals.max() + 0.1, colors='C1', linestyles='dashed')
plt.scatter(data[:, 0], data[:, 1], c=target)

plt.title('user-provided breaks', size=14)
plt.xlabel('sepal length in cm')
plt.ylabel('sepal width in cm')

precentages = []
strategies = ['uniform', 'quantile', 'kmeans']

for i, strategy in enumerate(strategies, 1):
    discretizer = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy=strategy, subsample=None)
    discretizer.fit(data)
    grid_encoded = discretizer.transform(grid)[:, 0].reshape(x_vals.shape)

    prediction = discretizer.transform(data)[:,0]

    print(f'Comparison for {strategy}')
    for j in range(3):
        ratio = 100 * np.sum((prediction == target)[target == j]) / np.sum(target == j)
        print(f'{iris_data.target_names[j]}: {ratio}%')
    print()

    first_one = np.where(grid_encoded[0] == 1)[0][0]
    first_two = np.where(grid_encoded[0] == 2)[0][0]

    plt.subplot(2, 2, i + 1)
    plt.vlines([x_vals[0][i] for i in (first_one, first_two)], y_vals.min() - 0.1, y_vals.max() + 0.1, colors='C1', linestyles='dashed')
    plt.scatter(data[:, 0], data[:, 1], c=target)

    plt.title(f'{strategy}', size=14)
    plt.xlabel('sepal length in cm')
    plt.ylabel('sepal width in cm')

plt.tight_layout()
plt.show()