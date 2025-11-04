

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report
from utilities import visualize_classifier


def main():
    # ---------- Завантаження даних ----------
    input_file = 'data_random_forests.txt'
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1]

    # Для звіту: розбивка на класи та графік "Вхідні дані"
    class_0 = np.array(X[y == 0]); class_1 = np.array(X[y == 1]); class_2 = np.array(X[y == 2])
    plt.figure()
    plt.scatter(class_0[:, 0], class_0[:, 1], s=75, facecolors='white', edgecolors='black', marker='s')
    plt.scatter(class_1[:, 0], class_1[:, 1], s=75, facecolors='white', edgecolors='black', marker='o')
    plt.scatter(class_2[:, 0], class_2[:, 1], s=75, facecolors='white', edgecolors='black', marker='^')
    plt.title('Вхідні дані')

    # ---------- Train/Test ----------
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5)

    # ---------- Сітка параметрів ----------
    parameter_grid = [
        {'n_estimators': [100], 'max_depth': [2, 4, 7, 12, 16]},
        {'max_depth': [4], 'n_estimators': [25, 50, 100, 250]},
    ]

    metrics = ['precision_weighted', 'recall_weighted']

    # ---------- Пошук для кожної метрики ----------
    for metric in metrics:
        print(f"\n##### Searching optimal parameters for: {metric}")

        gs = GridSearchCV(
            estimator=ExtraTreesClassifier(random_state=0),
            param_grid=parameter_grid,
            cv=5,
            scoring=metric,
            n_jobs=-1,
            refit=True  # після пошуку best_estimator_ буде натренований на всьому train
        )
        gs.fit(X_train, y_train)

        # Таблиця результатів сітки (сучасний API: cv_results_)
        print("\nGrid scores for the parameter grid:")
        means = gs.cv_results_['mean_test_score']
        stds  = gs.cv_results_['std_test_score']
        params = gs.cv_results_['params']
        for m, s, p in sorted(zip(means, stds, params), key=lambda t: t[0], reverse=True):
            print(f"{p} --> {m:.3f} (+/- {s:.3f})")

        print("\nBest parameters:", gs.best_params_)

        # Звіт на тестовому наборі для найкращої моделі
        y_pred = gs.predict(X_test)
        print("\nPerformance report (test set):\n")
        print(classification_report(y_test, y_pred, target_names=['Class-0','Class-1','Class-2']))

        # Візуалізації для звіту: межі рішень найкращої моделі
        best_clf = gs.best_estimator_
        visualize_classifier(best_clf, X_train, y_train, f"Training dataset (best by {metric})")
        visualize_classifier(best_clf, X_test,  y_test,  f"Тестовий набір даних (best by {metric})")

    # Показати всі фігури (вхідні дані + 4 графіки меж для двох метрик)
    plt.show()


if __name__ == '__main__':
    main()
