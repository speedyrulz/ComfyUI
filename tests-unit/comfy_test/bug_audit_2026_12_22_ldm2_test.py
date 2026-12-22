import math
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ops  # noqa: E402
import comfy_extras.nodes_depth_anything_3 as nodes_da3  # noqa: E402
from comfy.ldm.ace.ace_step15 import AceStepConditionGenerationModel  # noqa: E402
from comfy.ldm.cogvideo.vae import CausalConv3d  # noqa: E402
from comfy.ldm.depth_anything_3.camera import CameraDec  # noqa: E402
from comfy.ldm.depth_anything_3.transform import pose_encoding_to_extri_intri  # noqa: E402

ops = comfy.ops.disable_weight_init


@pytest.fixture(autouse=True)
def seeded_inference():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(0)
        yield


def init_weights(model):
    for p in model.parameters():
        p.normal_(0, 0.05)
        if p.ndim == 1:
            p.add_(0.3)
    return model.eval()


def test_ace_step15_batch_rows_match_single_run():
    model = init_weights(AceStepConditionGenerationModel(
        hidden_size=32, encoder_hidden_size=32, text_hidden_dim=16, num_dit_layers=1, num_lyric_layers=1, num_timbre_layers=1,
        num_heads=4, num_kv_heads=2, encoder_num_heads=4, head_dim=8, intermediate_size=32, encoder_intermediate_size=32,
        fsq_dim=32, num_tokenizer_layers=0, device="cpu", dtype=torch.float32, operations=ops))
    x, context, lyrics, refer = torch.randn(2, 64, 20), torch.randn(2, 5, 16), torch.randn(2, 6, 16), torch.randn(2, 64, 20)
    timestep = torch.tensor([0.5, 0.5])

    def run(rows):
        return model(x[rows], timestep[rows], context[rows], lyric_embed=lyrics[rows], refer_audio=refer[rows], is_covers=False)

    single = torch.cat([run(slice(0, 1)), run(slice(1, 2))])
    torch.testing.assert_close(run(slice(0, 2)), single, rtol=0, atol=2e-6 * single.abs().max().item())


def test_da3_multiview_intrinsics_match_returned_depth(monkeypatch):
    # The fake model sees a flat wall at depth 2 with a 60 degree horizontal field of view.
    def diffusion(x, **kwargs):
        views, height, width = x.shape[1], x.shape[-2], x.shape[-1]
        assert (height, width) != (96, 128)
        pose = torch.zeros(1, views, 9)
        pose[..., 6] = 1.0
        pose[..., 7] = 2 * math.atan(math.tan(math.radians(30)) * height / width)
        pose[..., 8] = math.radians(60)
        extrinsics, intrinsics = pose_encoding_to_extri_intri(pose, (height, width))
        return {"depth": torch.full((views, height, width), 2.0), "extrinsics": extrinsics, "intrinsics": intrinsics}

    diffusion.dtype = torch.float32
    monkeypatch.setattr(nodes_da3.mm, "load_model_gpu", lambda model: None)
    monkeypatch.setattr(nodes_da3.mm, "get_torch_device", lambda: torch.device("cpu"))
    model = SimpleNamespace(model=SimpleNamespace(diffusion_model=diffusion))
    geometry = nodes_da3.DA3Inference._execute_multiview(model, torch.rand(2, 96, 128, 3), 56, "upper_bound_resize", "first", "cam_dec").args[0]

    assert geometry["depth"].shape == (2, 96, 128)
    focal = 64 / math.tan(math.radians(30))
    expected = torch.tensor([[focal, 0.0, 64.0], [0.0, focal, 48.0], [0.0, 0.0, 1.0]])
    torch.testing.assert_close(geometry["intrinsics"], expected.expand(1, 2, 3, 3), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_da3_camera_decoder_native_half_precision(dtype):
    decoder = init_weights(CameraDec(16, device="cpu", dtype=dtype, operations=ops))
    reference = CameraDec(16, device="cpu", dtype=dtype, operations=comfy.ops.manual_cast)
    reference.load_state_dict(decoder.state_dict())
    feat = torch.randn(1, 2, 16, dtype=dtype)
    out = decoder(feat)
    assert out.shape == (1, 2, 9)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, reference(feat))


@pytest.mark.parametrize("first_chunk", [1, 2])
def test_cogvideo_causal_conv_chunks_match_whole(first_chunk):
    conv = init_weights(CausalConv3d(4, 4, 3, pad_mode="first"))
    x = torch.randn(1, 4, 9, 4, 4)
    whole, _ = conv(x)
    first, cache = conv(x[:, :, :first_chunk])
    rest, _ = conv(x[:, :, first_chunk:], cache)
    torch.testing.assert_close(torch.cat([first, rest], dim=2), whole, rtol=0, atol=1e-5)
