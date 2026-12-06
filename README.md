# ФруктоАтом

Проект двух студентов для AtomHackAI · НИЯУ МИФИ. Приложение для приёмки фруктов в кафе. Сверяет количество на фото с накладной, показывает рамки и спорные находки, сохраняет историю и выгружает CSV или JSON. Паспорт партии оценивает съедобную массу и калорийность по типовым порциям.

Версия для сдачи — atomhackai-fructoatom-2026-12-05-v3. [Презентация](docs/fructoatom.pptx) · [Пример работы](docs/assets/review.png)

## Запуск

Нужны Python 3.14 и Node.js 22.23.5 или 24.x. Версии библиотек зафиксированы в [requirements.txt](requirements.txt) и [package-lock.json](frontend/package-lock.json). В Windows откройте два PowerShell из корня проекта.

~~~powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app
~~~

~~~powershell
cd frontend
npm ci
npm run dev
~~~

[Сайт](http://127.0.0.1:5173) · [API](http://127.0.0.1:8000/docs). Для Linux или macOS используйте python3.14 и .venv/bin/python. Для запуска достаточно CPU. Готовые веса находятся в weights/best.pt.

## Структура

frontend/src — React. backend/app — FastAPI, распознавание, сверка и экспорт. backend/tests — тесты. ml — данные, обучение и оценка. SQLite и снимки хранятся локально в storage. Порог и вход модели заданы в [конфигурации](backend/app/config.json), параметры сдачи зафиксированы в [freeze.json](docs/freeze.json).

## Данные и обучение

Классы YOLO — 0 apple, 1 banana, 2 pear, 3 orange. Размечены видимые целые плоды, каждый различимый банан считается отдельно. Лимоны, мандарины, дольки и изображения на упаковке служат фоном. Для фоновых кадров используется пустой TXT.

Использованы открытые фото, собственной съёмки нет. Модель C обучена на 3 924 снимках, 159 кадров выделены для внутреннего контроля. Отдельно проверены 202 основных и 59 сложных фото. [Манифест C с источниками и лицензиями](data/manifests/curated_manifest.csv) · [Расширенный пул](data/manifests/release_manifest.csv)

Стартовые веса YOLO26n — weights/stage1.pt, финальные — weights/best.pt. Обучение на RTX 4050 Laptop заняло 62 минуты. Настройки C — 20 эпох, вход 640, batch 8, AdamW, lr0 0,001. [Аргументы](docs/finetune/runs/C/args.yaml) · [Журнал эпох](docs/finetune/runs/C/results.csv)

~~~powershell
python -m ml.finetune --data-dir DATA --output runs --name C --manifest curated_manifest.csv --weights weights/stage1.pt --epochs 20 --patience 10 --imgsz 640 --batch 8 --minutes 63 --hypothesis "Проверка очищенной разметки апельсинов"
~~~

## Качество и тесты

Версия C работает при пороге 0,30 и входе 640. Precision, Recall и F1 усреднены по четырём классам при IoU ≥ 0,50. MAE — среднее абсолютное расхождение количества на фото и класс.

| Набор | Фото | mAP50 | mAP50:95 | Precision | Recall | Macro F1 | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Основной открытый val | 202 | 69,3% | 49,7% | 71,2% | 65,7% | 68,2% | 0,271 |
| Сложный открытый val | 59 | 81,6% | 61,9% | 57,1% | 54,5% | 54,8% | 0,225 |
| Набор организаторов `to_test.rar` | 367 | 86,22% | 68,74% | 88,12% | 81,94% | 84,07% | 0,099 |
| Оригиналы из `to_test.rar` | 287 | 90,74% | 74,63% | 89,98% | 85,25% | 86,92% | 0,094 |

В архиве 0 фоновых кадров и 46 оригиналов, побайтно совпавших с обучающими снимками модели C. Поклассовые результаты, замер через API и команды воспроизведения приведены в отчёте. [Отчёт по набору организаторов](docs/archive_check_2026-12-06.md)

[Поклассовые результаты на открытых выборках](docs/finetune/results_release.json). Для разметки YOLO TXT используйте --labels, для COCO JSON — --coco с путём к файлу. Отчёт по умолчанию сохраняется в runs/judges_score.

~~~powershell
.\.venv\Scripts\python.exe -m ml.score_judges --images "путь к фото" --labels "путь к разметке" --output runs/judges_score
.\.venv\Scripts\python.exe -m pytest -q
~~~

Прошли 23 теста метрик, разметки, API и SQLite. Сборка React и экспорт проверены.

## Демонстрация и источники

Нажмите «Попробовать на примере» и «Проверить поставку». Откройте спорные рамки, затем сохраните приёмку и скачайте CSV из журнала. При перекрытиях модель пропускает отдельные плоды. На фото крупной грозди на дереве модель посчитала всю гроздь как один банан.

Базовая модель — Ultralytics YOLO26n, AGPL-3.0. Справочные порции взяты из FDA. Фото для демонстрации — sonictk, CC BY 2.0. [Ultralytics](https://www.ultralytics.com/license) · [FDA](https://www.fda.gov/food/food-labeling-nutrition/raw-fruits-poster-text-version-accessible-version) · [Фото](https://www.flickr.com/photos/sonictk/397397454)
