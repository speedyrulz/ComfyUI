import os

import folder_paths
from app.model_manager import ModelFileManager


def make_manager(tmp_path, monkeypatch):
    root = tmp_path / "models"
    (root / "sub").mkdir(parents=True)
    (root / "a.safetensors").touch()
    (root / "sub" / "b.safetensors").touch()
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "zz_cache_test", ([str(root)], {".safetensors"}))
    manager = ModelFileManager()
    walks = []
    original = manager.recursive_search_models_

    def counting(*args, **kwargs):
        walks.append(1)
        return original(*args, **kwargs)

    manager.recursive_search_models_ = counting
    return manager, root, walks


def bump_mtime(path):
    stat = os.stat(path)
    os.utime(path, (stat.st_atime, stat.st_mtime + 10))


def test_h7_unchanged_folder_hits_cache(tmp_path, monkeypatch):
    manager, root, walks = make_manager(tmp_path, monkeypatch)

    for _ in range(3):
        manager.get_model_file_list("zz_cache_test")

    assert len(walks) == 1


def test_h7_file_added_to_root_misses_cache(tmp_path, monkeypatch):
    manager, root, walks = make_manager(tmp_path, monkeypatch)
    manager.get_model_file_list("zz_cache_test")

    (root / "c.safetensors").touch()
    bump_mtime(root)
    names = [f["name"] for f in manager.get_model_file_list("zz_cache_test")]

    assert len(walks) == 2
    assert "c.safetensors" in names


def test_h7_file_added_to_subfolder_misses_cache(tmp_path, monkeypatch):
    manager, root, walks = make_manager(tmp_path, monkeypatch)
    manager.get_model_file_list("zz_cache_test")

    (root / "sub" / "c.safetensors").touch()
    bump_mtime(root / "sub")
    names = [f["name"] for f in manager.get_model_file_list("zz_cache_test")]

    assert len(walks) == 2
    assert os.path.join("sub", "c.safetensors") in names
