from pathlib import Path

from src.lang_detect.export_fasttext_data import export_fasttext_data


def test_export_fasttext_data_smoke(tmp_path: Path) -> None:
    dataset = tmp_path / "words.csv"
    train_out = tmp_path / "fasttext_train.txt"
    valid_out = tmp_path / "fasttext_valid.txt"

    dataset.write_text(
        "word,label\nhello,1\nbook,1\nbonjour,0\nhola,0\n",
        encoding="utf-8",
    )

    counts = export_fasttext_data(
        dataset_path=dataset,
        train_path=train_out,
        valid_path=valid_out,
        test_size=0.5,
        random_state=0,
    )

    assert counts["train_rows"] == 2
    assert counts["valid_rows"] == 2
    assert train_out.exists()
    assert valid_out.exists()

    train_lines = train_out.read_text(encoding="utf-8").splitlines()
    valid_lines = valid_out.read_text(encoding="utf-8").splitlines()
    assert all(line.startswith("__label__") for line in train_lines + valid_lines)
