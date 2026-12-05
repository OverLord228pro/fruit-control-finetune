# Данные и разметка

ID классов фиксированы во всех источниках.

| ID | Метка | Что размечаем |
|---:|---|---|
| 0 | apple | Видимое яблоко |
| 1 | banana | Каждый различимый банан в связке отдельно |
| 2 | pear | Видимую грушу |
| 3 | orange | Целый апельсин с кожурой |

Из целевых объектов исключаем фрукты на экранах, рисунках и упаковке, а также лимоны, лаймы, мандарины и клементины. Пустой TXT означает просмотренный кадр без целей. Для YOLO TXT каждая строка содержит `class_id x_center y_center width height`, координаты нормализованы к размеру снимка.

Целое яблоко остаётся `apple`, если у него зелёная кожура, пятна или признаки гниения. Модель считает экземпляры, пригодность плодов к употреблению она не оценивает.

## Источники и части

| Источник | Использование | Лицензия и формат |
|---|---|---|
| [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) | train и основной val на исходных частях `train` и `validation`. Часть `test` использована для груш в `val_pear` | CSV боксов. Лицензия и автор фото берутся из метаданных снимка, рамки CC BY 4.0 |
| [mbkinaci](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection) | Оригинальный train (240 фото), оригинальный test (60 фото) | Pascal VOC XML, CC0 по карточке Kaggle |
| [lakshaytyagi01](https://www.kaggle.com/datasets/lakshaytyagi01/fruit-detection) | Только исходный train, классы apple, banana, orange | YOLO TXT, CC0 по карточке Kaggle |
| [LVIS Fruits and Vegetables](https://huggingface.co/datasets/henningheyen/LVIS_Fruits_And_Vegetables) | Поддержан импорт проверенных кадров train, включая негативы citrus | Рамки в `labels/train/*.txt`. Parquet содержит поля image и label с названием части. Карточка пакета Apache-2.0. Для исходных фото проверяется индивидуальная лицензия, у оригинального LVIS фото из COCO |
| [FruitDet](https://huggingface.co/datasets/sirunchained/fruit-dataset-annotation) | Поддержан локальный pear-экспорт, публичная папка pear на проверенной ревизии содержит только `.gitkeep` | YOLO TXT по карточке, CC BY 4.0 |
| [Roboflow Pears v8](https://universe.roboflow.com/fit3146/pears-8p46p/dataset/8) | Поддержан экспорт 49 train, 12 valid, 9 test. В версии v8 аугментации отсутствуют. Реальный экспорт для этого прогона недоступен | YOLOv8 и `data.yaml`, CC BY 4.0 |
| [CVFM](https://www.kaggle.com/datasets/eunpyohong/fruit-object-detection) | Источник найден, в сборку не включён | Kaggle API указывает лицензию Unknown |

Лицензии отдельных изображений COCO перечислены в метаданных оригинального набора. [Условия COCO](https://cocodataset.org/dataset/termsofuse.htm)

У отдельных фото в архивах Kaggle есть водяные знаки сторонних фотобанков. CC0 описывает карточку набора. Исходные архивы и такие фото не публикуются в репозитории.

## Сборка

```bash
.venv-data/bin/python -m ml.prepare_data --download
.venv-data/bin/python -m ml.build_val
.venv-data/bin/python -m ml.check_data
```

Команда сохраняет исходники в `data/public/raw`, публичный train в `data/merged/public`, промежуточный val в `data/public/candidates`, итоговый val в `data/val_sets`. Каталоги с фото игнорируются Git. CSV манифеста содержит источник, лицензию, исходный файл, автора и размеры разметки. Журнал дедупликации содержит обе стороны каждого совпадения. Лимиты по умолчанию — 250 снимков на класс из одного источника и 1 600 публичных кадров на весь train. Для воспроизведения сборки используется seed 42.

FiftyOne загружает `open-images-v7` с `split="validation"`, `label_types=["detections"]` и списком классов. До выгрузки исключаются кадры с `IsGroupOf` или `IsDepiction` у любой целевой рамки. Негативы Open Images имеют разметку Lemon, Carrot, Cucumber или Tomato и пустой TXT. Кадры со смесью Lemon и целевых классов исключаются. Поиск пустых кадров опирается на доступную разметку источника, поэтому пропущенные исходной разметкой фрукты возможны. [FiftyOne Open Images](https://docs.voxel51.com/integrations/open_images.html)

Организаторы разрешили открытые источники для val. В Open Images validation после фильтров мало груш и бананов. Подмножество `val_pear` дополнено грушами из Open Images test и измеряется отдельно. `val_kaggle` содержит оригинальные test-кадры mbkinaci. `val_own` появится при выделении собственных сцен. Точный состав, размер и невыполненные минимумы см. в [отчёте данных](data_report.md).

Похожие кадры ищем по 64-битному pHash, включая поворот и отражение. Порог расстояния Хэмминга — 6. Также учитываем общий исходный ID Open Images и суффиксы версий Roboflow. При совпадении train и val сохраняем val. pHash может пропустить сильную обрезку или другой ракурс одной сцены. Свои серии разделяем по номеру сцены.

## Собственная съёмка

Сохраняйте фото в `data/own/images/scene_XXX_YY.jpg` и проверенные TXT в `data/own/labels`. XXX — номер сцены, YY — кадр внутри сцены. В `data/own/lighting.csv` используйте колонки `file,lighting`, например `scene_001_01.jpg,дневной свет`. Снимайте сцены с разным освещением, фоном и перекрытиями. Требования хакатона — от 200 своих фото, из них от 160 с фруктами и от 40 без. По каждому классу нужно от 60 рамок. В own train нужно от 150 кадров, в том числе от 30 пустых, и от 40 рамок каждого класса.

Предразметку можно сделать COCO-моделью и проверить вручную в CVAT, Label Studio или Roboflow. Изображения чужих датасетов, аугментации и близкие дубли не учитываются как самостоятельная съёмка. При наличии TXT запуск `.venv-data/bin/python -m ml.split_own` отправит все свои сцены в train. Параметр `--val-scenes N` отделяет N целых сцен. Скрипт пересобирает итоговый val и журнал дублей.

## Дополнительные источники

- Для LVIS получите YOLO TXT из `labels/train` указанного репозитория в `data/public/raw/lvis/labels/train`. Команда `.venv-data/bin/python -m ml.prepare_data --lvis-review` создаёт `review_candidates.csv`. В `reviewed.csv` отмечайте `approved=1` только после просмотра кадра и проверки полноты разметки и лицензии. Укажите её в `photo_license`. При сборке добавьте `lvis` к `--sources`. Смешанные кадры с целями и двойниками код отфильтрует автоматически.
- Для Roboflow используется `data/public/raw/roboflow-v8.zip` или переменная окружения `ROBOFLOW_API_KEY` с доступом к скачиванию. Добавьте `roboflow` к `--sources`.
- Для доступного FruitDet-экспорта положите подпапку `data/pear` в `data/public/raw/fruitdet` и добавьте `fruitdet` к `--sources`.
- Чтобы использовать опциональный источник вместе со стандартными, передайте полный список `--sources oi-val oi-pear oi-train mbkinaci lakshay <источник>`.

## Расширенная сборка

[DFV16](https://zenodo.org/records/22783222) содержит фотографии продуктов с рынка и проверенную разметку четырёх нужных классов. Объединяем Apple Red и Apple Yellow в apple. Кадры с Lemon и без целевых классов становятся негативами. Кадры со смесью Lemon и целевых классов исключаем. Скачиваем только требуемые JPEG и TXT из оригинального train по HTTP Range. Лицензия CC BY 4.0, автор Batool Abdulsatar Abdulghani.

[Pear640](https://github.com/ai-agriculture-circuits-and-systems/Pear640) добавляет примеры перекрытия груш на деревьях. Используем исходный список train с зафиксированной ревизии и выбираем один тайл на оригинальный снимок. Лицензия CC BY 4.0. Скачиваем [архив Kaggle v1](https://www.kaggle.com/datasets/projectlzp201910094/pear640).

`.venv-data/bin/python -m ml.expand_data --download --limit 350` добавляет оба источника в `data/expanded`. Лимит относится к числу кандидатов DFV16. По каждому классу одного источника сохраняется ограничение в 250 кадров. Валидируем на том же val. [Отчёт расширения](expanded_data.md)
