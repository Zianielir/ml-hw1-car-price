# Предсказание стоимости автомобилей

Домашнее задание №1 (pro): регрессия для предсказания стоимости автомобилей.

- [Ноутбук с экспериментами и сохранёнными результатами](hw1.ipynb)
- [Исходный ноутбук в Colab](https://colab.research.google.com/drive/1gKxQxt8167KtegNcghDnPLhrAEmT8LY5?usp=sharing)
- [Выводы из Markdown-комментариев ноутбука](CONCLUSIONS.md)

## Файлы

| Файл | Содержимое |
| --- | --- |
| `hw1.ipynb` | EDA, предобработка, обучение и сравнение моделей |
| `CONCLUSIONS.md` | Авторские комментарии из ноутбука, в порядке заданий |
| `models/model.pickle` | Экспорт `year_square`: OHE, StandardScaler, Ridge и параметры предобработки |
| `predict.py` | Предобработка исходного CSV и предсказание цены |
| `verify_model.py` | Сверка прогнозов с экспортом из Colab |
| `data/cars_train.csv`, `data/cars_test.csv` | Исходные данные |
| `data/verification.csv` | 931 объект с эталонными прогнозами из Colab |
| `results/metrics_feature_engineering.csv` | Результаты экспериментов с признаками |
| `results/metrics_business.csv` | Бизнес-метрики и ранги моделей |
| `requirements.txt`, `runtime.json` | Версии библиотек и Python при экспорте из Colab |
| `requirements-inference.txt` | Зависимости для загрузки и проверки модели |

## Проверка модели

Команды выполняются из корня репозитория. Проверено на Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inference.txt
python verify_model.py
```

Проверка сравнивает все прогнозы с `expected_prediction` из
`data/verification.csv`: `rtol=1e-10`, `atol=1e-6`.

## Предсказание для CSV

```bash
python predict.py --input data/cars_test.csv --output predictions.csv
```

В результате к исходным строкам добавляется столбец `predicted_price`.
Каждая строка получает прогноз; дубликаты при инференсе сохраняются.

Обязательные столбцы входного файла:

```text
name,year,km_driven,fuel,seller_type,transmission,owner,mileage,engine,max_power,torque,seats
```

Формат значений — как в `data/cars_test.csv`: например, `1248 CC`, `74 bhp`,
`190Nm@ 2000rpm`. Столбец `selling_price` для предсказания не нужен.

## Ноутбук

В репозитории сохранён исходный ноутбук с кодом, Markdown и output’ами.
Для его запуска используется Colab с Python 3.13, как в `runtime.json`.
Последняя заполненная кодовая ячейка экспортирует модель и данные через
`google.colab.files`.

Исходные CSV загружаются в ноутбуке из
[репозитория курса](https://github.com/Murcha1990/MLDS_ML_2022/tree/main/Hometasks/HT1).
Их копии сохранены в `data/`.
