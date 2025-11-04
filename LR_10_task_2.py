

import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import mean_squared_error, explained_variance_score
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

# ---- Завантаження даних житла ----
boston_ok = True
try:
    from sklearn.datasets import load_boston  # може бути недоступним у нових версіях
    housing = load_boston()
    X, y = housing.data, housing.target
    feature_names = housing.feature_names
    dataset_name = "Boston Housing"
except Exception:
    # Запасний варіант (сучасний і підтримуваний)
    from sklearn.datasets import fetch_california_housing
    housing = fetch_california_housing()
    X, y = housing.data, housing.target
    feature_names = housing.feature_names
    dataset_name = "California Housing"
    boston_ok = False

# Перемішування для надійності
X, y = shuffle(X, y, random_state=7)

# ---- Train / Test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=7
)

# ---- Модель AdaBoost на базі дерева рішень ----
regressor = AdaBoostRegressor(
    estimator=DecisionTreeRegressor(max_depth=4),
    n_estimators=400,
    random_state=7
)
regressor.fit(X_train, y_train)

# ---- Оцінка якості ----
y_pred = regressor.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
evs = explained_variance_score(y_test, y_pred)

print("\nADABOOST REGRESSOR  —", dataset_name)
print("Mean squared error =", round(mse, 3))
print("Explained variance score =", round(evs, 3))

# ---- Важливість ознак ----
importances = regressor.feature_importances_.astype(float)

# Нормалізація до 0..100%
importances = 100.0 * (importances / importances.max())

# Сортування за спаданням важливості
idx_sorted = np.flipud(np.argsort(importances))
sorted_names = np.array(feature_names)[idx_sorted]
sorted_vals = importances[idx_sorted]

# ---- Діаграма важливостей ----
plt.figure(figsize=(10, 6))
pos = np.arange(len(sorted_vals)) + 0.5
plt.bar(pos, sorted_vals, align='center')
plt.xticks(pos, sorted_names, rotation=45, ha='right')
plt.ylabel('Важливість ознаки, % (нормовано)')
plt.title(f'Важливість ознак (AdaBoostRegressor, {dataset_name})')
plt.tight_layout()

# За потреби можна зберегти рисунок у файл для звіту:
# plt.savefig('LR_10_task_2_feature_importances.png', dpi=150)

plt.show()
