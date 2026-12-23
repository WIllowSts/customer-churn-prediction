# Customer Churn Prediction

## Project Overview

This project focuses on predicting customer churn in the telecommunications industry using machine learning techniques.

The goal is to identify customers who are likely to leave the company and understand the key factors influencing their decisions.

An end-to-end machine learning workflow was developed, including data exploration, preprocessing, model training, evaluation, and model interpretation.

## Business Problem

Customer churn is an important challenge for telecommunications companies. Identifying customers at risk of leaving allows businesses to develop targeted retention strategies and improve customer relationships.

This project uses historical customer data to predict churn and identify the factors associated with customer attrition.

## Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains 7,043 customer records and 21 original features, including:

- Customer demographics
- Account information
- Internet and phone services
- Contract details
- Payment information
- Customer churn status

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Jupyter Notebook
- Joblib

## Project Workflow

### 1. Data Exploration

- Dataset structure and data quality analysis
- Missing values and duplicate detection
- Customer churn distribution
- Analysis of customer characteristics and churn patterns
- Exploratory data visualizations

### 2. Data Preprocessing

- Conversion of `TotalCharges` to numeric format
- Handling missing values
- Removal of the unique customer identifier
- Train-test split with stratification
- One-Hot Encoding of categorical features

### 3. Model Training

Three classification algorithms were trained and compared:

- Logistic Regression
- Random Forest
- XGBoost

### 4. Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### 5. Model Interpretation

- XGBoost feature importance
- SHAP summary analysis
- Identification of key churn-related patterns

### 6. Threshold Optimization

The classification threshold was selected using a validation set.

The selected threshold of 0.35 improved Recall and F1-score compared with the default threshold of 0.5.

### 7. Prediction Module

A separate Python module was developed to load the trained model and predict churn for new customer records.

## Model Performance
## Exploratory Data Analysis

### Customer Churn Distribution

![Customer Churn Distribution](reports/figures/churn_distribution.png)

### Churn Rate by Contract Type

![Churn Rate by Contract](reports/figures/churn_by_contract.png)

## Model Interpretability

### XGBoost Feature Importance

![Feature Importance](reports/figures/feature_importance.png)

### SHAP Summary Plot

![SHAP Summary](reports/figures/shap_summary.png)

## Threshold Optimization

### Threshold Comparison

![Threshold Comparison](reports/figures/threshold_comparison.png)

### Final Confusion Matrix

![Final Confusion Matrix](reports/figures/final_confusion_matrix.png)

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8416 |
| Random Forest | 0.7686 | 0.5556 | 0.6417 | 0.5955 | 0.8202 |
| XGBoost | 0.8084 | 0.6722 | 0.5428 | 0.6006 | 0.8450 |

### Final XGBoost Evaluation

The final model was evaluated using the independent test set.

| Metric | Threshold 0.5 | Threshold 0.35 |
|---|---:|---:|
| Accuracy | 0.8084 | 0.7764 |
| Precision | 0.6722 | 0.5624 |
| Recall | 0.5428 | 0.7112 |
| F1-score | 0.6006 | 0.6281 |

The threshold of 0.35 was selected to improve the balance between Precision and Recall, with a particular focus on identifying more customers at risk of churn.

## Key Findings

- Month-to-month contracts are strongly associated with customer churn.
- Customers with shorter tenure are more likely to leave.
- Higher monthly charges are associated with increased churn risk.
- Customers without Online Security and Tech Support tend to have higher churn risk.
- The selected threshold improves the model's ability to identify customers who leave.

These findings represent statistical and model-based associations, not causal relationships.

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_model_training.ipynb
│
├── models/
│
├── reports/
│   └── figures/
│
├── src/
│   └── predict.py
│
├── test_prediction.py
├── .gitignore
├── requirements.txt
└── README.md
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the prediction example

```bash
python test_prediction.py
```

The prediction module loads the saved model, preprocessing object, and classification threshold to generate churn predictions for new customer records.

## Future Improvements

- Hyperparameter tuning
- Cross-validation
- Additional feature engineering
- Business-oriented threshold optimization
- Model monitoring and performance tracking
- Deployment as a REST API or web application

## Author

Data Analytics and Machine Learning Portfolio Project.

# Прогнозирование оттока клиентов

## Обзор проекта

Этот проект направлен на прогнозирование оттока клиентов в телекоммуникационной отрасли с использованием методов машинного обучения.

Цель состоит в том, чтобы выявить клиентов, которые с высокой вероятностью покинут компанию, и понять ключевые факторы, влияющие на их решения.

Был разработан комплексный процесс машинного обучения, включающий изучение данных, их предварительную обработку, обучение модели, оценку и интерпретацию результатов.

## Бизнес-задача

Отток клиентов — серьёзная проблема для телекоммуникационных компаний. Выявление клиентов, которые могут уйти, позволяет компаниям разрабатывать целевые стратегии удержания и улучшать отношения с клиентами.

В рамках этого проекта используются исторические данные о клиентах для прогнозирования оттока и выявления факторов, связанных с уходом клиентов.

## Набор данных

**Набор данных IBM о клиентах, склонных к оттоку**

Набор данных содержит 7043 записи о клиентах и 21 исходный признак, в том числе:

- демографические данные клиентов
- информация об учётных записях
- услуги интернета и телефонной связи
- сведения о контрактах
- платёжная информация
- статус оттока клиентов

## Технологии

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Jupyter Notebook
- Joblib

## Рабочий процесс проекта

### 1. Изучение данных

- Анализ структуры и качества данных
- Выявление пропущенных значений и дубликатов
- Распределение оттока клиентов
- Анализ характеристик клиентов и закономерностей оттока
- Визуализация данных

### 2. Предварительная обработка данных

- Преобразование `TotalCharges` в числовой формат
- Обработка пропущенных значений
- Удаление уникального идентификатора клиента
- Разделение на обучающую и тестовую выборки с помощью стратификации
- Одноразовое кодирование категориальных признаков

### 3. Обучение модели

Были обучены и сравнены три алгоритма классификации:

- Логистическая регрессия
- Случайный лес
- XGBoost

### 4. Оценка модели

Модели оценивались по:

- точности
- прецизионности
- полноте
- F1-мере
- площади под ROC-кривой

### 5. Интерпретация модели

- Важность признаков в XGBoost
- Сводный анализ SHAP
- Выявление ключевых закономерностей, связанных с оттоком клиентов

### 6. Оптимизация порогового значения

Пороговое значение для классификации было выбрано с помощью проверочной выборки.

Выбранный порог 0,35 улучшил показатели полноты и F1-меры по сравнению с порогом по умолчанию 0,5.

### 7. Модуль прогнозирования

Для загрузки обученной модели и прогнозирования оттока новых клиентов был разработан отдельный модуль на Python.

## Эффективность модели

## Исследовательский анализ данных

### Распределение оттока клиентов

![Распределение оттока клиентов](reports/figures/churn_distribution.png)

### Коэффициент оттока по типу договора

![Коэффициент оттока по типу договора](reports/figures/churn_by_contract.png)

## Интерпретируемость модели

### Важность признаков в XGBoost

![Важность признаков](reports/figures/feature_importance.png)

### Сводная диаграмма SHAP

![Сводная диаграмма SHAP](reports/figures/shap_summary.png)

## Оптимизация пороговых значений

### Сравнение пороговых значений

![Сравнение пороговых значений](reports/figures/threshold_comparison.png)

### Итоговая матрица неточностей

![Итоговая матрица неточностей](reports/figures/final_confusion_matrix.png)
### Сравнение моделей

| Модель | Точность | Полнота | Точность | F1-мера | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Логистическая регрессия | 0,7381 | 0,5043 | 0,7834 | 0,6136 | 0,8416 |
| Случайный лес | 0,7686 | 0,5556 | 0,6417 | 0,5955 | 0,8202 |
| XGBoost | 0,8084 | 0,6722 | 0,5428 | 0,6006 | 0,8450 |

### Итоговая оценка XGBoost

Финальная модель была протестирована на независимой тестовой выборке. 

| Метрика | Порог 0,5 | Порог 0,35 |
|---|---:|---:|
| Точность | 0,8084 | 0,7764 |
| Полнота | 0,6722 | 0,5624 |
| Точность | 0,5428 | 0,7112 |
| F1-мера | 0,6006 | 0,6281 |

Порог 0,35 был выбран для улучшения баланса между полнотой и точностью, с особым акцентом на выявление большего числа клиентов, подверженных риску оттока. 

## Основные выводы

- Ежемесячные контракты тесно связаны с оттоком клиентов. 
- Клиенты, заключившие договор на короткий срок, с большей вероятностью уйдут. 
- Более высокие ежемесячные платежи связаны с повышенным риском оттока. 
- Клиенты, не оформившие онлайн-защиту и техническую поддержку, как правило, подвержены более высокому риску оттока. 
- Выбранный порог повышает способность модели выявлять клиентов, которые уходят. 

Эти результаты представляют собой статистические и основанные на моделях взаимосвязи, а не причинно-следственные связи. 

## Структура проекта

```text
customer-churn-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_model_training.ipynb
│
├── models/
│
├── reports/
│   └── figures/
│
├── src/
│   └── predict.py
│
├── test_prediction.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Как запустить

### 1. Клонируйте репозиторий

```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Установите зависимости

```bash
pip install -r requirements.txt
```

### 3. Запустите пример с прогнозированием

```bash
python test_prediction.py
```

Модуль прогнозирования загружает сохранённую модель, объект предварительной обработки и порог классификации для прогнозирования оттока для новых записей о клиентах.

## Будущие улучшения

- Настройка гиперпараметров
- Кросс-валидация
- Дополнительная разработка признаков
- Бизнес-ориентированная оптимизация пороговых значений
- Мониторинг модели и отслеживание производительности
- Развёртывание в виде REST API или веб-приложения

## Автор

Портфолио по аналитике данных и машинному обучению.