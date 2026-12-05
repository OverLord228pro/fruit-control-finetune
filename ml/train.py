"""Дообучает YOLO26n сначала на публичных, затем на собственных кадрах.
Сохраняет лучшие веса, параметры и вывод каждого запуска.
"""

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from ml.train_data import training_yaml


def run(args: argparse.Namespace) -> Path:
    import torch

    device = args.device or ("mps" if torch.backends.mps.is_available()
                             else "0" if torch.cuda.is_available() else "cpu")
    name = args.name or f"stage{args.stage}"
    project = Path("runs/fruit_control").resolve()
    log_dir = Path("docs/training_log") / name
    dataset = training_yaml(args.data_dir, log_dir, args.stage, args.limit, args.replay,
                            args.seed, args.control_data_dir)
    model = args.initial_weights or Path("weights") / ("yolo26n.pt" if args.stage == 1 else "stage1.pt")
    if (args.stage == 2 or args.initial_weights) and not model.is_file():
        raise FileNotFoundError(model)
    yolo = Path(sys.executable).parent / ("yolo.exe" if sys.platform == "win32" else "yolo")
    command = [str(yolo), "detect", "train", f"model={model}", f"data={dataset.resolve()}",
               f"epochs={args.epochs or (24 if args.stage == 1 else 12)}", f"imgsz={args.imgsz}",
               f"batch={args.batch}", f"device={device}", f"seed={args.seed}", "workers=0",
               "patience=6", "amp=False", "plots=False", "cache=False", "mosaic=0.25",
               f"project={project}", f"name={name}", "exist_ok=True"]
    (log_dir / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    log = log_dir / "console.log"
    with log.open("w", encoding="utf-8") as file, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        for line in proc.stdout:
            file.write(line)
            print(line, end="", flush=True)
        if proc.wait():
            raise RuntimeError(f"Обучение прервалось, журнал: {log}")
    output = project / name
    for name in ("results.csv", "args.yaml"):
        shutil.copyfile(output / name, log_dir / name)
    dest = args.output or Path("weights") / ("stage1.pt" if args.stage == 1 else "best.pt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(output / "weights" / "best.pt", dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--control-data-dir", type=Path, help="использовать контрольную часть базового train")
    parser.add_argument("--device")
    parser.add_argument("--name")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--replay", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--initial-weights", type=Path, help="стартовые веса публичного эксперимента")
    args = parser.parse_args()
    if args.limit < 0 or args.batch < 1 or args.imgsz < 32 or not 0 <= args.replay <= 1:
        parser.error("Проверьте размер изображения, batch, limit и replay")
    if args.name and (Path(args.name).name != args.name or args.name in {".", ".."}):
        parser.error("Имя запуска должно быть простым именем папки")
    if args.initial_weights and args.stage != 1:
        parser.error("Этап 2 использует weights/stage1.pt")
    print(f"Веса: {run(args)}")


if __name__ == "__main__":
    main()
