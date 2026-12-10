import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_scripts_compile():
    pkg_dir = ROOT / "src" / "stac_rs_pipeline"
    py_files = list(pkg_dir.glob("*.py"))
    assert len(py_files) >= 3
    for script in py_files:
        py_compile.compile(str(script), doraise=True)


def test_notebook_and_previews_exist():
    assert (ROOT / "notebooks" / "Science_Remote_Sensing_Colab.ipynb").is_file()
    assert (ROOT / "figures" / "preview_theme_a_layout.png").is_file()
    assert (ROOT / "figures" / "preview_theme_c_layout.png").is_file()
