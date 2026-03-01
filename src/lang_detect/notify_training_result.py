import argparse
import csv
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HISTORY_PATH = PROJECT_ROOT / "data" / "processed" / "training_history.csv"


def _latest_deltas(history_path: Path) -> tuple[float, float]:
    if not history_path.exists():
        raise FileNotFoundError(f"History not found: {history_path}")

    with history_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return 0.0, 0.0

    latest = rows[-1]
    delta_acc = float(latest.get("delta_accuracy", "0") or 0.0)
    delta_f1 = float(latest.get("delta_macro_f1", "0") or 0.0)
    return delta_acc, delta_f1


def send_notification(title: str, history_path: Path = HISTORY_PATH) -> None:
    delta_acc, delta_f1 = _latest_deltas(history_path)
    message = f"delta_acc={delta_acc:+.4f}  delta_f1={delta_f1:+.4f}"

    subprocess.run(
        [
            "osascript",
            "-e",
            f'display notification "{message}" with title "{title}"',
        ],
        check=False,
    )
    print(f"Notification sent: {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Send macOS notification with latest training deltas")
    parser.add_argument("--title", default="rmod-auto training")
    parser.add_argument("--history", type=Path, default=HISTORY_PATH)
    args = parser.parse_args()

    send_notification(title=args.title, history_path=args.history)


if __name__ == "__main__":
    main()
