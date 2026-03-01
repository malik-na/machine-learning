from pathlib import Path


def test_install_scheduler_supports_interval_override() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "install_scheduler.sh"
    content = script_path.read_text(encoding="utf-8")
    assert 'START_INTERVAL_SECONDS="${START_INTERVAL_SECONDS:-300}"' in content
    assert "<integer>$START_INTERVAL_SECONDS</integer>" in content


def test_install_hourly_scheduler_sets_hourly_interval() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "install_hourly_scheduler.sh"
    content = script_path.read_text(encoding="utf-8")
    assert "START_INTERVAL_SECONDS=3600" in content
