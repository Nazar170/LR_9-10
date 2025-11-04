


import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from utilities import visualize_classifier  # з попереднього завдання

# -----------------------------
# Завантаження вхідних даних
# -----------------------------
input_file = 'data_imbalance.txt'
data = np.loadtxt(input_file, delimiter=',')

# X — дві ознаки, y — мітка класу (0 або 1)
X, y = data[:, :-1], data[:, -1]

# -----------------------------
# Поділ на два класи для візуалізації
# -----------------------------
class_0 = np.array(X[y == 0])
class_1 = np.array(X[y == 1])

# -----------------------------
# Вхідні дані (для звіту)
# -----------------------------
plt.figure()
plt.scatter(class_0[:, 0], class_0[:, 1], s=75,
            facecolors='black', edgecolors='black',
            linewidth=1, marker='o', label='Class-0')
plt.scatter(class_1[:, 0], class_1[:, 1], s=75,
            facecolors='white', edgecolors='black',
            linewidth=1, marker='o', label='Class-1')
plt.title('Вхідні дані')
plt.legend(loc='best')

# -----------------------------
# Train / Test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=5
)

# -----------------------------
# Налаштування класифікатора
# Параметр "balance" у командному рядку вмикає class_weight='balanced'
# -----------------------------
params = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0}

if len(sys.argv) > 1:
    if sys.argv[1] == 'balance':
        params['class_weight'] = 'balanced'
    else:
        raise TypeError("Невірний аргумент. Використовуйте: balance")

classifier = ExtraTreesClassifier(**params)

# -----------------------------
# Навчання та візуалізація
# -----------------------------
classifier.fit(X_train, y_train)

# Межі на train (не обов’язково у звіт, але корисно подивитись)
visualize_classifier(classifier, X_train, y_train, 'Training dataset')

# Прогноз на тесті + ВІЗУАЛІЗАЦІЯ ДЛЯ ЗВІТУ
y_test_pred = classifier.predict(X_test)
visualize_classifier(classifier, X_test, y_test, 'Тестовий набір даних')

# -----------------------------
# Текстові метрики (у терміналі зробити скрін для звіту)
# За замовчуванням можуть з’являтися попередження про нулі у метриках
# Їх можна приглушити CLI-прапором:  -W ignore
# -----------------------------
class_names = ['Class-0', 'Class-1']

print("\n" + "#" * 40)
print("\nКласифікатор на навчальному наборі даних\n")
print(classification_report(y_train, classifier.predict(X_train),
                            target_names=class_names))
print("#" * 40 + "\n")

print("\nКласифікатор на тестовому наборі даних\n")
print(classification_report(y_test, y_test_pred,
                            target_names=class_names))
print("#" * 40 + "\n")

# Показати всі графіки
plt.show()
