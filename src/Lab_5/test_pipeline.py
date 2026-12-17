from pathlib import Path


def test_project_files_exist():
    assert Path("nieistniejacy_plik.py").exists()
    assert Path("evaluate.py").exists()
