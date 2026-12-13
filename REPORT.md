# Отчёт: лабораторная работа №3

## Данные и подготовка

- `Student_Performance.csv`: целевая переменная `Performance Index`, признак
  `Extracurricular Activities` закодирован как Yes→1 / No→0. Разбиение
  train/test = 80/20, `random_state=42`. Перед градиентным спуском
  признаки стандартизованы по статистикам train.
- `german.csv` (разделитель `;`): целевая переменная `Creditability` (0/1),
  остальные 20 признаков числовые. Stratified split 80/20 с тем же seed.
  Для собственной логистической регрессии, sklearn LogisticRegression и KNN
  используется стандартизация; Decision Tree обучается на исходном масштабе.

## Гипотезы и эксперименты

- Собственная линейная регрессия: batch GD, `learning_rate=0.05`, `epochs=800`,
  нулевая инициализация весов.
- Собственная логистическая регрессия: batch GD + BCE, `learning_rate=0.1`,
  `epochs=1000`.
- Baseline: `LogisticRegression(max_iter=2000)`, `DecisionTreeClassifier(max_depth=6)`,
  `KNeighborsClassifier(n_neighbors=15)`.

## Метрики

Линейная регрессия, test MSE: **4.0826**  
Финал train MSE (последняя эпоха): **4.1697**

| Модель | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Own logistic | 0.8081 | 0.7700 | 0.8013 | 0.8929 | 0.8446 |
| LogisticRegression | 0.8086 | 0.7700 | 0.8013 | 0.8929 | 0.8446 |
| DecisionTree | 0.6488 | 0.6850 | 0.7692 | 0.7857 | 0.7774 |
| KNN | 0.7745 | 0.7650 | 0.7719 | 0.9429 | 0.8489 |

## Выводы

Собственная логистическая регрессия близка к sklearn `LogisticRegression` по
ROC-AUC и F1: оба линейных классификатора хорошо работают на уже закодированных
признаках german credit. Decision Tree чуть слабее по ROC-AUC из-за ограниченной
глубины, KNN зависит от масштаба и локальной плотности и не обгоняет линейные
модели. Итоговая MSE линейной регрессии на Student Performance низкая после
стандартизации и достаточного числа эпох.

## Воспроизводимость

- Seed: `42`
- Команда: `python run_experiments.py`
- Артефакты: `experiment_results.json`, этот `REPORT.md`
- Зависимости: numpy, pandas, scikit-learn
