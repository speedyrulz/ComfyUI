import pytest

import folder_paths
from utils.extra_config import load_extra_path_config


@pytest.mark.parametrize("content", ["", "# all entries commented out\n# comfyui:\n#   checkpoints: models/checkpoints\n"])
def test_e7_empty_extra_model_paths_yaml(content, tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})
    path = tmp_path / "extra_model_paths.yaml"
    path.write_text(content, encoding="utf-8")
    load_extra_path_config(str(path))
    assert folder_paths.folder_names_and_paths == {}
