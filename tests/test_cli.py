from swingcoach.cli import main


def test_demo_writes_a_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    code = main(["demo", "--pattern", "lunging", "--output", str(tmp_path)])
    assert code == 0
    assert (tmp_path / "metrics.json").is_file()
    assert (tmp_path / "report.json").is_file()
    assert (tmp_path / "overlay.mp4").is_file()
    assert (tmp_path / "frames" / "contact.jpg").is_file()
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Local notes" in report
    assert "Drill." in report
