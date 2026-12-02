# Лабораторна робота № 3 — Фільтрація та покращення якості цифрових зображень

Автоматизований підрахунок будівель на супутниковому знімку головного кампусу КПІ ім. Ігоря Сікорського (`data/kpi_bing.png`, Microsoft Bing Maps, масштаб `0.70 м/px`).

## Встановлення
```bash
pip install -r requirements.txt
```

## Запуск
Основний запуск з верифікацією за еталоном:
```bash
python main.py --image data/kpi_bing.png --output output
```

Запуск із повним абляційним дослідженням та підбором гіперпараметрів (Grid Search за F1):
```bash
python main.py --image data/kpi_bing.png --output output --ablation --sweep
```

## Тестування
```bash
python -m unittest discover tests
```
