
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error

# -----------------------------
# 1. Завантаження даних
# -----------------------------
input_file = 'traffic_data.txt'
data = []
with open(input_file, 'r') as f:
    for line in f.readlines():
        items = line.strip().split(',')
        data.append(items)

data = np.array(data)
print("Загальна кількість записів:", len(data))

# -----------------------------
# 2. Перетворення рядкових даних у числові
# -----------------------------
label_encoders = []
X_encoded = np.empty(data.shape)

for i, item in enumerate(data[0]):
    if item.replace('.', '', 1).isdigit():
        X_encoded[:, i] = data[:, i]
    else:
        le = preprocessing.LabelEncoder()
        X_encoded[:, i] = le.fit_transform(data[:, i])
        label_encoders.append(le)

X = X_encoded[:, :-1].astype(float)
y = X_encoded[:, -1].astype(float)

# -----------------------------
# 3. Поділ на навчальні і тестові дані
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=5
)

# -----------------------------
# 4. Навчання моделі ExtraTreesRegressor
# -----------------------------
params = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0}
regressor = ExtraTreesRegressor(**params)
regressor.fit(X_train, y_train)

# -----------------------------
# 5. Оцінка ефективності
# -----------------------------
y_pred = regressor.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print("\nMean Absolute Error:", round(mae, 2))

# -----------------------------
# 6. Тестування на одному прикладі
# -----------------------------
test_datapoint = ['Saturday', '10:20', 'Atlanta', 'no']
test_encoded = np.empty(len(test_datapoint))

count = 0
for i, item in enumerate(test_datapoint):
    if item.replace('.', '', 1).isdigit():
        test_encoded[i] = float(item)
    else:
        test_encoded[i] = label_encoders[count].transform([item])[0]
        count += 1

predicted_traffic = int(regressor.predict([test_encoded])[0])
print("Predicted traffic:", predicted_traffic)

# -----------------------------
# 7. (необов'язково) Приблизна візуалізація
# -----------------------------
import matplotlib.pyplot as plt

plt.figure(figsize=(6, 4))
plt.scatter(y_test, y_pred, c='blue', alpha=0.6, label='Прогноз')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)],
         color='red', linestyle='--', label='Ідеальне передбачення')
plt.xlabel("Фактичні значення")
plt.ylabel("Передбачені значення")
plt.title("Прогнозування інтенсивності дорожнього руху (ExtraTreesRegressor)")
plt.legend()
plt.tight_layout()
plt.show()
