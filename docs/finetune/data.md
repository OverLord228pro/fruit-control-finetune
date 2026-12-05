# Данные для дообучения

Исходный список находится в `data/manifests/baseline_manifest.csv`. В новый `data_manifest.csv` входят проверенные пары фото и YOLO TXT. Поле `kind` отличает `positive`, `mixed`, `public_negative` и `own_negative`. Фоновые фото имеют пустой TXT. Имена файлов, ссылки, авторы, лицензии и число рамок сохранены в манифесте.

Дополнительные кадры Open Images V7 выбраны по официальным CSV и загружены по списку ID. На диске хранятся только отобранные фото. Для фото сохранено поле `License` исходных метаданных, для рамок указана CC BY 4.0. Групповые рамки и изображения целей исключены по признакам источника. У новых кадров train исключена комбинация размеченного `orange` с фоновым цитрусом из-за противоречий в исходных классах. Отдельные сложные кадры проверены визуально при составлении `val_hard`. [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html)

Основная проверка `val` сохранена по исходному списку из 202 фотографий. `val_hard` целиком собран из отдельных кадров Open Images validation и test. Из validation после исключения прежнего val осталось 39 кандидатов. Для садовых яблок и смешанных сцен поле test выступает источником независимых от обучения фотографий. В `val_hard_review.json` сохранены выбранные кадры и изменения на очевидных фоновых объектах, например разрезанном грейпфруте, отмеченном как orange. Open Images не выделяет мандарин в использованном справочнике боксов. Лимоны, лаймы, грейпфруты, срезы и яблоки в листве представлены. Доля фотографий с фоновыми цитрусами в этом наборе намеренно высокая.

Из прежних данных сохранены Kaggle Fruit Images for Object Detection (`mbkinaci`, XML в YOLO) и Fruit Detection Dataset (`lakshaytyagi01`, YOLO). У версий Roboflow из прежнего набора учтён общий ID исходника. В CSV для train исключены совпадения с проверочными частями и повторы между источниками. pHash работает с поворотами и отражениями и допуском в 6 бит. Он может пропустить сильную обрезку.

| Источник-кандидат | Решение |
|---|---|
| LVIS Fruits and Vegetables | На карточке указана Apache-2.0 для пакета. Для кадров с нужными метками в доступном экспорте отдельно требуется происхождение каждого фото. |
| CVFM Fruit Object Detection | В метаданных Kaggle лицензия указана как Unknown. Кадры в эту сборку не добавлены. |
| MinneApple | Исходный сервер DRUM вернул 403. Садовые примеры для проверки взяты из Open Images. |

Собственных фото и собственных негативов пока 0. Публичные кадры указаны с исходными авторами и источниками.

| Часть | Фото | Фоновых | Рамки apple | banana | pear | orange |
|---|---:|---:|---:|---:|---:|---:|
| Пул train | 2 836 | 570 | 2 649 | 1 277 | 503 | 4 956 |
| Основной val | 202 | 40 | 128 | 51 | 81 | 129 |
| val_hard | 59 | 37 | 63 | 4 | 0 | 32 |

На вход проверке подано 1 735 новых кадров из Open Images train. Из нового пула исключено 287 кадров, где `orange` конфликтовал с разметкой других цитрусов. Журнал дедупликации содержит 212 исключённых train, из них 8 совпали с кадрами `val` или `val_hard`. Итоговый train вырос на 1 236 фото. Доля груш остаётся ниже желаемой. Ориентир в 10 000 кадров не достигнут. На `val_hard` нулевая поддержка pear, его Recall там неопределён, а основной val включает 81 рамку pear. [Манифест](../../data/manifests/data_manifest.csv) · [Журнал дедупликации](../../data/manifests/finetune_dedup.csv) · [Распределение по источникам](../../data/manifests/finetune_stats.json)

## Воспроизведение

Восстановите базовые кадры из `baseline_manifest.csv`. Рабочий `data-dir` удобно хранить за пределами синхронизируемой папки. При наличии локальных архивов Kaggle передайте их папку параметром `--archives`.

```powershell
python -m ml.restore_baseline --data-dir "путь к data" --download
python -m ml.prepare_finetune --data-dir "путь к data" --base-manifest data/manifests/baseline_manifest.csv --download --hard-selection data/manifests/val_hard_review.json
python -m ml.check_data --data-dir "путь к data" --report docs/finetune/data_checks.md
```

`ml.check_data` возвращает код 1 при невыполнении минимумов собственной съёмки. Сами проверки и размеры частей записываются при любом результате.

## Расширение после первого запуска

- Pear640 получен из зафиксированной ревизии репозитория авторов. Взяты аннотации COCO из исходного train, преобразованные в YOLO. С одной исходной сцены сохраняется один фрагмент. [Pear640](https://github.com/ai-agriculture-circuits-and-systems/Pear640)
- LVIS сопоставлен с оригинальными метаданными COCO. Берутся фотографии с CC BY 2.0 или CC BY-SA 2.0, рамки общих классов дополнительно сверяются между источниками. При ручном просмотре обнаружены рамки на логотипе Apple, изображениях и нарезанных плодах. Убраны просмотренные сомнительные кадры и сцены с более чем 30 рамками. [LVIS Fruits and Vegetables](https://huggingface.co/datasets/henningheyen/LVIS_Fruits_And_Vegetables) · [COCO](https://cocodataset.org/#termsofuse)
- DFV16 содержит целые фрукты с рынка и смешанные сцены. Из официального train используются скачанные пары JPEG + TXT. Чистые лимонные негативы получают пустой TXT. [DFV16](https://zenodo.org/records/22783222)
- Набор Johnatan VQ добавляет яблоки и апельсины, размеченные в Label Studio. Выгрузка закреплена ревизией `7d00aa4b6417858053e53d95f5685cc414c2b9ba`. [Набор и лицензия](https://huggingface.co/datasets/johnatanvq/fruits-dataset)

| Добавленный источник | Кадры в train |
|---|---:|
| Pear640 | 59 |
| LVIS с подтверждением COCO | 208 |
| Johnatan VQ | 148 |
| DFV16 | 712 |

Расширенный пул содержит 3 963 фото, включая 689 фоновых. Рамок по классам `apple`, `banana`, `pear`, `orange` — 3 566, 1 688, 1 766 и 5 433 соответственно. Два val сохранены по прежним спискам фото. Манифест расширения можно передать в обучение через `--manifest supplemental_manifest.csv`. [Список кадров](../../data/manifests/supplemental_manifest.csv) · [Распределение](../../data/manifests/supplemental_stats.json)

Перед запуском подготовьте кэш исходных архивов. `--download` позволяет получить Pear640 и метаданные COCO. Кэш LVIS доступен как отдельный [архив Kaggle](https://www.kaggle.com/datasets/henningheyen/lvis-fruits-and-vegetables-dataset). В локальном прогоне Zenodo успел отдать 714 полных пар DFV16, из них после дедупликации осталось 712. Использован `--dfv-cache-only`.

```powershell
python -m ml.expand_finetune --data-dir "путь к data" --download --lvis-zip "путь к kaggle-lvis.zip" --lvis-excluded data/manifests/lvis_excluded.txt --hf-revision 7d00aa4b6417858053e53d95f5685cc414c2b9ba --dfv-limit 1020 --dfv-cache-only
```

## Садовые и магазинные кадры для B

- AppleGrowthVision добавил 144 кадра с яблоками в саду. Выбраны опубликованные рамки на кадрах с 1–25 плодами и по одному снимку на группу камер. Остальные 6 совпали с существующими кадрами по визуальному хэшу. [AppleGrowthVision](https://huggingface.co/datasets/Voxel51/AppleGrowthVision)
- Из PackEat вручную просмотрены 165 изображений. У 117 подтверждены сами плоды и подходящая разметка. Полигоны яблок, бананов и груш переведены в прямоугольники. Кадры с виноградом и киви дают пустой TXT. Соответствие классов проверялось по фотографии, так как порядок ID масок отличается от порядка строк в `taxonomy.csv`. [PackEat, CC BY 4.0](https://zenodo.org/records/16901178)

Итоговый пул B содержит 4 224 уникальных по применённой проверке кадра с 5 639 рамками apple, 1 763 banana, 1 818 pear и 5 433 orange. В нём 714 фоновых кадров. Основной val и `val_hard` те же. [Манифест B](../../data/manifests/retail_manifest.csv) · [Распределение](../../data/manifests/retail_stats.json)

Для повтора используйте объединённый архив `segmentation_train.zip`, полученный соединением частей `001`–`009` в порядке номеров из карточки PackEat. Поместите его в `public/raw/packeat` внутри локального `data-dir`.

```powershell
python -m ml.expand_finetune --data-dir "путь к data" --base-manifest supplemental_manifest.csv --output-name retail --download --orchard-limit 150 --packeat-review data/manifests/packeat_review.json
```

## Контроль разметки апельсинов

Просмотрены 384 кадра train, у которых по манифесту есть рамки `orange`. Включены 20 случайных кадров из каждого из шести источников и все остальные доступные кадры этого класса из `lakshay`, `mbkinaci` и `lvis_coco` за вычетом внутреннего контроля. В 141 кадре нашлись явные нарушения протокола. Результат относится к этой выборке.

| Причина исключения | Кадры |
|---|---:|
| Долька, срез или плод без кожуры | 69 |
| Рисунок или упаковка | 29 |
| Общая рамка, пропущенная рамка или дубль | 28 |
| Рамка на другом объекте | 15 |

Исключения применяются к отдельному манифесту `curated_manifest.csv`. В нём 4 083 тренировочных кадра, из них 714 фоновых. Рамок по классам `apple`, `banana`, `pear`, `orange` — 5 614, 1 746, 1 818 и 4 980. Соотношение фоновых цитрусов к фотографиям с апельсинами 689/912. Оба val и 159 кадров внутреннего контроля сохранены. [Исключения и причины](../../data/manifests/citrus_excluded.csv) · [Манифест](../../data/manifests/curated_manifest.csv) · [Проверка](data_checks_curated.md)

```powershell
python -m ml.curate_finetune --data-dir "путь к data" --output "путь к data/manifests/curated_manifest.csv"
```
