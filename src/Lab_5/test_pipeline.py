from pathlib import Path

def test_project_files_exist():
    assert Path(  'train.py'  ).exists()
    assert Path("evaluate.py").exists()