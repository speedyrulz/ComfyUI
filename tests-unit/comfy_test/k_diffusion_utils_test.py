"""Custom node packs import these helpers from comfy.k_diffusion.utils, though nothing in the core does."""
import pytest

from comfy.k_diffusion import utils


@pytest.mark.parametrize("name", [
    "append_dims", "n_params", "download_file", "train_mode", "eval_mode", "ema_update", "EMAWarmup", "InverseLR",
    "ExponentialLR", "rand_log_normal", "rand_log_logistic", "rand_log_uniform", "rand_v_diffusion",
    "rand_split_log_normal", "FolderOfImages", "CSVLogger", "tf32_mode", "hf_datasets_augs_helper",
])
def test_helpers_stay_importable(name):
    assert callable(getattr(utils, name))


def test_folder_of_images_extensions():
    # ComfyUI-VideoHelperSuite reads this set
    assert {".png", ".jpg", ".jpeg", ".webp"} <= utils.FolderOfImages.IMG_EXTENSIONS
