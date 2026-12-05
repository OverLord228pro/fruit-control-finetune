# Обучающая выборка на 6 484 фото

В расширенный пул входят 6 643 фото. Для обучения F взяты 6 484 из них, а прежние 159 оставлены для контроля по эпохам. В фактическом train 14 650 рамок яблок, 2 343 бананов, 2 224 груш и 5 223 апельсинов. Есть 1 313 фоновых кадров и 1 399 фото с пятью или более рамками. Основной val из 202 фото, сложный val из 59 и диагностический DFV16 test из 43 фото сохранили прежний состав.

| Добавленный источник | Фото | Яблоко | Банан | Груша | Апельсин | Фоновые фото |
|---|---:|---:|---:|---:|---:|---:|
| DFV16 | 643 | 364 | 56 | 99 | 52 | 296 |
| PackEat | 501 | 1 870 | 296 | 44 | 0 | 0 |
| AppleGrowthVision | 477 | 6 876 | 0 | 0 | 0 | 0 |
| Annotated Banana Ripeness Stage | 342 | 0 | 342 | 0 | 0 | 0 |
| Open Images V7 | 294 | 0 | 0 | 0 | 0 | 294 |
| COCO 2017 | 42 | 17 | 17 | 0 | 12 | 24 |
| **Всего** | **2 299** | **9 127** | **711** | **143** | **64** | **614** |

- DFV16. Дополнительные исходные тренировочные кадры, в том числе светлые груши рядом с яблоками и похожие фоновые фрукты. [Запись авторов, CC BY 4.0](https://zenodo.org/records/22783222)
- PackEat. Взяты классы, для которых совпадение ID и названия подтверждали не менее трёх уже проверенных примеров. Рамки посчитаны по границам масок отдельных плодов. [Набор PackEat, CC BY 4.0](https://zenodo.org/records/16901178)
- AppleGrowthVision. От одной сцены брали один снимок с 1–25 рамками, кадры с недопустимыми координатами целиком пропускали. Большинство новых рамок яблок на деревьях, поэтому итог проверяется также на фото вне сада. [AppleGrowthVision, CC BY 4.0](https://huggingface.co/datasets/Voxel51/AppleGrowthVision)
- Annotated Banana Ripeness Stage. Взяли только тренировочные фото. Все стадии спелости сведены к классу banana. Из 538 кадров 162 исключены проверкой геометрии, десять рамок развёрнуты по EXIF. После pHash сохранили 342 одиночных банана. Разметка групп отдельных плодов пришла из других источников. [Исходный набор, CC BY 4.0](https://data.mendeley.com/datasets/56c75hvm7r/1)
- Open Images V7. Фоновые кадры с виноградом, томатами, огурцами и цитрусами. При выборочном просмотре пяти кадрам с возможными целевыми фруктами отказано. [Open Images V7](https://storage.googleapis.com/openimages/web/index.html)
- COCO. Просмотрено 297 выбранных кадров. Общие рамки, половинки, неверные классы и неполная разметка исключались. Фото только с нарезанными плодами взяты как фон после просмотра. В манифесте указаны ссылки и лицензии конкретных фото. [Условия COCO 2017](https://cocodataset.org/dataset/termsofuse.htm)

При подготовке 135 снимков исключено по pHash и ещё 15 по ручным отметкам. Новые фото сравнивались с прежними тренировочными и всеми проверочными кадрами, включая два кадра ручной проверки. В пуле 773 фоновых кадра с цитрусами против 1 187 кадров с размеченным апельсином.

Повторная проверка всех 6 643 кадров пула относительно 304 снимков из `val`, `val_hard` и `val_dense` нашла ноль пересечений по путям, ID и pHash с расстоянием до 6. [Отчёт повторной проверки](leak_release.csv)

[Манифест](../../data/manifests/release_manifest.csv) · [Журнал исключений](../../data/manifests/release_dedup.csv) · [Отбор COCO](../../data/manifests/release_coco_selection.json) · [Ручные исключения из новых источников](../../data/manifests/release_reviewed_exclusions.json)

## Повторение

Исходный кэш дообучения содержит метаданные Open Images, архив PackEat и архив COCO с официальной разметкой. Расширенный локальный набор содержит прежнее `dense_clean_manifest.csv` и упомянутые в нём фото. Подготовка новых источников строит промежуточный JSON на источник.

```powershell
python -m ml.expand_release --data-dir $data --cache $cache --source packeat
python -m ml.expand_release --data-dir $data --cache $cache --source orchard --download
python -m ml.expand_release --data-dir $data --cache $cache --source oi --download
python -m ml.expand_release --data-dir $data --cache $cache --source oi_background --download
python -m ml.expand_release --data-dir $data --cache $cache --source coco_checked --download
python -m ml.expand_release --data-dir $data --source dfv --zip $dfvArchive
python -m ml.expand_release --data-dir $data --source banana_checked --zip $bananaArchive
$raw = Join-Path $data 'public/raw'
python -m ml.expand_release --data-dir $data --staged "$raw/release_dfv.json" "$raw/release_packeat.json" "$raw/release_banana_checked.json" "$raw/release_orchard.json" "$raw/release_coco_checked.json" "$raw/release_oi.json" "$raw/release_oi_background.json" --reject data/manifests/release_reviewed_exclusions.json
```

Для повторной сверки с вручную предоставленными фото передайте их локальные пути в `--smoke`. Данные организаторов в эти команды не входят.
