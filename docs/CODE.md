# Код «Фруктового контроля»

Команды выполняются из корня проекта в активированном окружении Python. Параметр `--data-dir` указывает на локальную папку с `manifests`, размеченными фото и TXT. Тяжёлые данные хранятся отдельно.

## Аудит

### `ml/audit_baseline.py`

- `observations(data, rows, model, cfg, device)` читает фото и TXT исходного val. Возвращает наблюдения для рабочего порога и для расчёта AP.
- `best_overlap(box, truth, available)` ищет наибольшее IoU среди доступных рамок. `classify_boxes(frame)` сначала учитывает верные совпадения, затем распределяет оставшиеся рамки по ошибочным классам и фону.
- `confusion_and_examples(files, frames)` возвращает счётчики матрицы и по одному примеру TP, FP и FN каждого класса. `metric_lines` и `matrix_lines` превращают результаты в таблицы Markdown.
- `main()` сверяет `model.names` с YAML, считает SHA-256 весов и сохраняет `docs/finetune/baseline.md`.

Запуск `python -m ml.audit_baseline --data-dir "путь к data" --weights weights/stage1.pt --conf-work 0.30 --imgsz 416`. Если расходятся ID, укажите YAML от выбранных весов через `--dataset-yaml`.

### `ml/audit_leaks.py`

- `signature(data, row)` возвращает разрешённый путь, ID оригинала и pHash с поворотами и отражениями. `reason_for(train, val)` возвращает причину совпадения и расстояние.
- `find_leaks(data, train, val)` собирает пары кадров. `main()` записывает CSV и при `--filtered-manifest` создаёт копию списка, в которой совпадения исключены из train.

Запуск `python -m ml.audit_leaks --data-dir "путь к data" --report docs/finetune/leak_check.csv`. При отсутствующих файлах восстановите пары по манифесту.

## Данные

### `ml/finetune_open_images.py`

- `annotations(labels, classes, selected)` читает CSV боксов и справочник классов. Возвращает рамки целевых классов и фоновых категорий по ID снимка, после исключения групповых рамок и изображений целей.
- `tagged(values)` переводит исходные координаты в YOLO и возвращает боксы четырёх классов и теги фона. `metadata(path, ids)` возвращает строки об авторах и лицензиях выбранных ID.
- `choose_images(candidates, mode, limit, seed)` отбирает стабильные кандидаты по классу и типу сцены. `images(root, split, ids, download)` читает или скачивает только нужные JPEG. `frames_from_images(...)` упаковывает кадры, рамки и происхождение в `Frame`.
- Модуль запускается через `ml.prepare_finetune`. При несовпадении CSV вернитесь к ссылкам `URLS` в `ml/open_images.py`.

### `ml/restore_baseline.py`

- `store_pair(data, row, image, boxes)` сверяет классы и количество с исходным манифестом и сохраняет пару фото/TXT.
- `restore_kaggle(...)` читает ZIP mbkinaci и lakshay, переводит XML или чужие YOLO ID. `restore_open_images(...)` берёт оригиналы и рамки только для перечисленных ID. `main()` проверяет, что восстановлены все пары.

Запуск `python -m ml.restore_baseline --data-dir "путь к data" --download`. При недоступном архиве Kaggle укажите `--archives` с `kaggle-fruit.zip` и `kaggle-lakshay.zip`.

### `ml/prepare_finetune.py`

- `row_kind(row)`, `citrus_negative(row)` и `conflicting_labels(frame)` определяют тип кадра, лимит фоновых цитрусов и конфликтующую разметку соответственно.
- `write_labels(label, boxes)` записывает YOLO TXT, в том числе пустой файл для фона. `restore_train_labels(data, base, candidates)` восстанавливает недостающие TXT базового Open Images train и сверяет число рамок с манифестом.
- `collect_open_images(...)` выбирает и получает кадры источника. `choose_hard(candidates, selection)` применяет просмотренный список и правки фоновых объектов.
- `assemble(data, base, extra, hard)` защищает старый val и `val_hard` при дедупликации, добавляет допустимые кадры и возвращает итоговые манифест и список исключений. `manifest_stats(data, rows)` считает фото и рамки. `main()` записывает `data_manifest.csv`, `finetune_dedup.csv` и `finetune_stats.json`.

Запуск `python -m ml.prepare_finetune --data-dir "путь к data" --base-manifest data/manifests/baseline_manifest.csv --download --hard-selection data/manifests/val_hard_review.json`. При 403 или 404 проверьте доступность указанного источника. Путь `--preview-hard` записывает кандидатов для ручного просмотра и завершает запуск.

### `ml/check_data.py`

- `inspect(data, rows)` сверяет минимумы, пары фото/TXT, сцены, пересечения и соотношение фоновых цитрусов к кадрам с `orange`. `neighbor_notes(data, own)` отмечает почти одинаковые соседние собственные кадры.
- `report(data, output)` пишет Markdown и возвращает `True`, если все проверяемые условия выполнены.

Запуск `python -m ml.check_data --data-dir "путь к data" --report docs/finetune/data_checks.md`. При коде 1 прочитайте строки `FAIL`, чтобы увидеть недостающие фото и рамки.

### `ml/expand_finetune.py`, `ml/extra_sources.py` и `ml/dfv_source.py`

- `store_member(archive, member, output)` сохраняет выбранный файл из архива. `pear640(raw, seed, download)` переводит COCO-рамки груш, ограничивая выбор одним фрагментом на сцену.
- `coco_reference(raw, names, download)` возвращает лицензии, исходные ссылки и контрольные рамки COCO. `corroborated(boxes, official)` сопоставляет рамки общих классов при IoU ≥ 0,50. `lvis_coco(...)` добавляет проверенные лицензированные кадры, ограничивает плотность и убирает смешанные цитрусовые случаи.
- `hf_fruits(raw, revision)` загружает размеченные яблоки и апельсины из фиксированной ревизии. `orchard_apples(raw, limit, seed, download)` читает метаданные AppleGrowthVision и добавляет по одному размеченному снимку на группу камер.
- `polygon_boxes(lines, class_id)` получает крайние координаты маски. `packeat_reviewed(raw, review)` берёт из ZIP только просмотренные фото, применяет класс из списка и возвращает боксы или фон. `load_dfv16(...)` импортирует размеченные рыночные сцены, а `cached_only` ограничивает импорт полными локальными парами.
- `candidates(raw, args, old)` объединяет кандидатов. `main()` применяет дедупликацию и сохраняет манифест, журнал и статистику с префиксом `supplemental` или `retail`.

Запуск `python -m ml.expand_finetune --data-dir "путь к data" --download`. Для конкретных внешних источников добавьте флаги из [отчёта данных](finetune/data.md). При ответе сервера `429` повторите позже или используйте `--dfv-cache-only` с уже доступными кадрами.

### `ml/curate_finetune.py`

- `curated_rows(rows, excluded, control)` удаляет из списка train указанные кадры, проверяет сохранность контрольных фото и считает соотношение фоновых цитрусов к кадрам с `orange`. Возвращает новый список и два счётчика.
- `main()` читает `retail_manifest.csv`, список `citrus_excluded.csv` и пути внутреннего контроля. Записывает новый манифест по пути `--output`.

Запуск `python -m ml.curate_finetune --data-dir "путь к data" --output "путь к data/manifests/curated_manifest.csv"`. При ошибке о проверочной части возьмите манифест B и список контроля из той же версии репозитория.

### `ml/fresno_orange.py`

- `digest(path, algorithm)` считает контрольную сумму файла. `members_by_name(archive, suffix)` индексирует записи ZIP по именам и проверяет их уникальность.
- `fruit_boxes(text)` превращает контуры Fresno и готовые прямоугольники в строки YOLO класса `3 orange`. `sample_id(name)` находит номер образца в имени смартфонного снимка.
- `source_frames(raw, download)` читает фото, разметку и контрольные суммы Zenodo. Для каждого смартфонного снимка возвращает `Frame` с рамками и ссылкой на источник.
- `filter_repeats(data, frames, comparison_rows)` сверяет новые кадры с прежними по pHash и с новыми ракурсами того же образца. Возвращает оставшиеся кадры и причины исключений. `publish(data, base, unique, excluded, rejected)` применяет результаты ручной проверки, пишет пары фото/TXT и дополняет `curated_manifest.csv`. `main()` сохраняет результаты под именем `fresno_phone_*`.

Запуск `python -m ml.fresno_orange --data-dir "путь к data" --download`. При несовпадении суммы скачайте нужный файл версии `23199294` заново. Для повтора с готовыми архивами флаг `--download` можно опустить.

### `ml/dfv_extend.py` и `ml/prepare_dense.py`

- `select(docs, previous, count, holdout, seed)` читает распределение DFV16, исключает ранее взятые имена и выбирает кадры по комбинациям классов. `download_frames(root, selected, workers, cached_only)` получает пары JPEG/TXT, сверяет классы с манифестом и отдаёт `Frame`. `main()` пишет `candidates.json`.
- `input_frames(data, pear_review)` читает кандидатов DFV16 и вручную проверенные рамки груш. `signature(frame)` считает визуальный хэш и ключ исходного кадра. `select(data, base, compare, candidates, excluded)` проверяет пересечения, применяет ручные исключения и пишет пары. `main()` создаёт `dense_manifest.csv` и `dense_excluded.csv`.

Запуск `python -m ml.dfv_extend --data-dir "путь к data" --count 300 --holdout 60`, затем `python -m ml.prepare_dense --data-dir "путь к data" --reject data/manifests/dense_manual_excluded.json`. При ответе Zenodo `429` повторите первую команду с `--cached-only`, чтобы взять доступные пары. Для груш скачайте фото по карточкам из `commons_pears.json` в `public/raw/commons_pear` под именами из этого файла.

## Обучение и оценка

### `ml/finetune.py`

- `training_lists(data, folder, split_file, seed, manifest)` составляет train и внутренний контроль из указанного тренировочного манифеста, проверяет TXT и пишет списки и `data.yaml`. Возвращает путь к YAML и размеры частей.
- `limit_callback(start, minutes)` проверяет время и инициирует штатную остановку с сохранением весов. `run(args)` загружает исходный четырёхклассовый чекпойнт и записывает параметры и время в `run.json`. Ultralytics пишет `args.yaml`, `results.csv` и `weights/best.pt` в подпапке `yolo`. `main()` проверяет аргументы и запускает эксперимент.

Запуск `python -m ml.finetune --data-dir "путь к data" --output "путь к runs" --name A --minutes 95 --hypothesis "Проверяем влияние цитрусовых негативов"`. Если нет CUDA, проверьте версию PyTorch и драйвер. При нехватке видеопамяти используйте `--imgsz 512` и учитывайте испытанное время в общем бюджете.

### `ml/evaluate.py` и `ml/eval_summary.py`

- `evaluate(data, weights, device)` выполняет прежнюю проверку основного val. `markdown(result)` строит её отчёт. `hardware(device)` возвращает характеристики устройства.
- `read_observations(data, rows, model, size, device, confidence)` читает TXT и собирает предсказания. `compare(data, models, device, destination, baseline_threshold, image_size)` сверяет несколько чекпойнтов на тех же val и `val_hard`. Для P/R/F1, MAE и перебора порогов использует входной предел приложения. Для mAP делает отдельный прогон с порогом 0,001. `comparison_markdown(report)` формирует отчёт. Подбор порога идёт на `val_own`, если он есть, или на публичном val для эксперимента.
- `scores_at(matches_by_class, confidence)` считает поклассовые TP, FP, FN и P/R/F1. `best_threshold(frames)` перебирает 0,1–0,9 по Macro F1. `summarize(frames, confidence)` считает mAP, рабочие метрики, MAE и долю ложных orange на кадрах с фоновыми цитрусами.

Запуск `python -m ml.evaluate --data-dir "путь к data" --report docs/finetune/results.md --compare baseline weights/stage1.pt --compare A "путь к A/yolo/weights/best.pt"`. При отсутствии `val_hard` сначала соберите контрольную выборку. Режим `--compare` создаёт отчёт без автоматического изменения конфига.

## Фиксация и применение

### `ml/freeze.py`

- `freeze(weights, output, purpose)` сверяет классы, читает настройки приложения и записывает SHA-256, версии, дату и коммит, на котором зафиксированы измерения. `main()` проверяет параметры командной строки.

Запуск `python -m ml.freeze --purpose public_demo`. Для этого режима нужны выбранные локальные `weights/best.pt`. После замены веса или порога создайте новую запись и повторите проверку качества.

### `ml/predict_folder.py`

- `file_sha256(path)` возвращает хэш весов. `check_freeze(freeze, weights, cfg)` сверяет его и настройки приложения с сохранённой записью.
- `run(folder, output, weights, device, freeze)` обрабатывает JPEG и PNG, включая вложенные папки. Пишет TXT с координатами и уверенностью, `predictions.csv` и `run.json` со скоростью и параметрами.

Запуск `python -m ml.predict_folder "входная папка" --output runs/predictions`. При несовпадении хэша восстановите правильный весовой файл. Папка результатов должна лежать отдельно от исходников.

### `backend/tests/test_finetune.py`

- `test_class_order_matches_training_yaml()` сравнивает ID исходных и выбранных весов с YAML. `test_lemon_background_has_empty_yolo_file(tmp_path)` проверяет пустой TXT. `test_training_drops_mirror_of_hard_val(tmp_path)` создаёт зеркальную копию и проверяет, что она исключена из train.

Запуск `python -m pytest -q`. Если тест API завис в начале на Windows, проверьте, что процессу разрешено локальное соединение. FastAPI TestClient использует его для запуска цикла событий.

## Интерфейс сверки

- `frontend/src/Comparison.jsx` показывает таблицу по четырём классам. `reviewText(row)` выдаёт подсказку на основе разницы между накладной, рабочим счётом и числом спорных рамок. Нажатие на кнопку передаёт класс через `onFocus`.
- `frontend/src/Workspace.jsx` хранит `focusedClass` и сбрасывает фокус при загрузке новой сцены. `focusReview(className)` переключает выбранный класс и прокручивает к текущей фотографии.
- `frontend/src/Photo.jsx` накладывает координаты рамок на фото. При переданном `focusedClass` выделяет спорные рамки этого класса. `frontend/src/layout.css` задаёт контраст подсветки.

Запуск `npm run dev` и сценарий из `docs/DEMO.md`. Кнопка показывается после распознавания, если у модели есть спорные рамки. Для показа используйте `docs/assets/review-demo.jpg` и накладную на 4 апельсина.
