import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.conds  # noqa: E402
import comfy.ldm.sam3.tracker as sam3_tracker  # noqa: E402
import comfy.model_base  # noqa: E402
import comfy.ops  # noqa: E402
import comfy_extras.nodes_depth_anything_3 as nodes_da3  # noqa: E402
from comfy.ldm.ace.ace_step15 import AceStepConditionGenerationModel  # noqa: E402
from comfy.ldm.cogvideo.vae import CausalConv3d  # noqa: E402
from comfy.ldm.depth_anything_3.camera import CameraDec  # noqa: E402
from comfy.ldm.depth_anything_3.transform import pose_encoding_to_extri_intri  # noqa: E402
from comfy.ldm.hidream_o1.conditioning import build_extra_conds  # noqa: E402
from comfy.ldm.hidream_o1.model import HiDreamO1Transformer, TMS_TOKEN_ID  # noqa: E402
from comfy.ldm.pixart.pixartms import PixArtMS  # noqa: E402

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


O1_IDS = torch.tensor([[151644, 872, 198, 100, 200, 300, 400, 151645, TMS_TOKEN_ID]])


@pytest.fixture
def o1():
    return init_weights(HiDreamO1Transformer(
        device="cpu", dtype=torch.float32, operations=ops,
        text_config_overrides=dict(vocab_size=151680, hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=1,
                                   num_key_value_heads=1, head_dim=16, rope_dims=[4, 2, 2]),
        vision_config_overrides=dict(hidden_size=16, num_heads=1, intermediate_size=16, depth=1, deepstack_visual_indexes=())))


def run_o1(model, x, ref_images=None):
    return model(x, torch.tensor([900.0]), **build_extra_conds(O1_IDS, x, ref_images=ref_images))


def test_hidream_o1_weight_change_is_not_hidden_by_prefix_cache(o1):
    base = comfy.model_base.HiDreamO1.__new__(comfy.model_base.HiDreamO1)
    torch.nn.Module.__init__(base)
    base.diffusion_model = o1
    base.concat_keys = ()
    base.adm_channels = 0
    x = torch.randn(1, 3, 64, 64)

    def sample():
        conds = base.extra_conds(text_input_ids=O1_IDS, noise=x, device=x.device)
        return o1(x, torch.tensor([900.0]), **{k: v.cond for k, v in conds.items()})

    before = sample()
    for layer in o1.language_model.layers:
        layer.self_attn.v_proj.weight.data.mul_(-1.0)
    after = sample()
    o1.clear_kv_cache()
    torch.testing.assert_close(after, run_o1(o1, x), rtol=0, atol=0)
    assert not torch.equal(after, before)


def track_masks(monkeypatch, frames):
    """Run the real SAM3.1 tracking loop on given low-res masks, one (objects, 1, 16, 16) tensor per frame."""
    tracker = sam3_tracker.SAM31Tracker.__new__(sam3_tracker.SAM31Tracker)
    torch.nn.Module.__init__(tracker)
    tracker.image_size = 64
    tracker.num_maskmem = 0
    tracker.max_obj_ptrs_in_encoder = 4
    tracker.num_multiplex = 16

    def output(frame_idx):
        masks = frames[frame_idx].clone()
        return {"pred_masks": masks, "pred_masks_high_res": F.interpolate(masks, size=(64, 64), mode="bilinear", align_corners=False)}

    monkeypatch.setattr(tracker, "_compute_backbone_frame", lambda *args, **kwargs: ([], [], [(1, 1)], [], None))
    monkeypatch.setattr(tracker, "_condition_with_masks", lambda *args, **kwargs: output(0))
    monkeypatch.setattr(tracker, "track_step", lambda frame_idx, **kwargs: output(frame_idx))
    result = tracker.track_video_with_detection(None, torch.zeros(len(frames), 3, 64, 64), torch.ones(frames[0].shape[0], 1, 64, 64))
    return sam3_tracker.unpack_masks(result["packed_masks"])


def low_res_masks(*rows):
    masks = torch.full((len(rows), 1, 16, 16), -10.0)
    for i, (start, end) in enumerate(rows):
        masks[i, 0, start:end, 2:12] = 10.0
    return masks


def test_sam31_recently_occluded_object_is_suppressed_in_output(monkeypatch):
    # Object 0 is hidden in frame 1, object 1 in frame 2, and both land on the same spot in frame 3.
    frames = [low_res_masks((0, 6), (8, 14)), low_res_masks((0, 0), (8, 14)), low_res_masks((0, 6), (0, 0)), low_res_masks((2, 10), (2, 10))]
    masks = track_masks(monkeypatch, frames)
    assert masks[3, 0].any()
    assert not masks[3, 1].any()


def test_sam31_holes_are_filled_in_output(monkeypatch):
    frames = [low_res_masks((2, 12)), low_res_masks((2, 12))]
    frames[1][0, 0, 6:8, 6:8] = -5.0
    masks = track_masks(monkeypatch, frames)
    assert masks[1, 0, 12:44, 12:44].all()


@pytest.mark.parametrize("height,width", [(63, 63), (63, 64), (64, 63)])
def test_pixart_odd_latent_size(height, width):
    model = init_weights(PixArtMS(
        input_size=64, patch_size=2, in_channels=4, hidden_size=48, depth=1, num_heads=4, caption_channels=16, model_max_length=8,
        pe_interpolation=1, micro_condition=False, device="cpu", dtype=torch.float32, operations=ops))
    x, timestep, context = torch.randn(1, 4, height, width), torch.tensor([500.0]), torch.randn(1, 8, 16)
    padded = F.pad(x, (0, width % 2, 0, height % 2), mode="circular")
    expected = model(padded, timestep, context)[:, :, :height, :width]
    torch.testing.assert_close(model(x, timestep, context), expected, rtol=0, atol=0)


@pytest.mark.parametrize("height,width", [(72, 64), (64, 40)])
def test_hidream_o1_size_not_multiple_of_32(o1, height, width):
    x = torch.randn(1, 3, height, width)
    padded = F.pad(x, (0, -width % 32, 0, -height % 32), mode="circular")
    out = run_o1(o1, x)
    o1.clear_kv_cache()
    torch.testing.assert_close(out, run_o1(o1, padded)[:, :, :height, :width], rtol=0, atol=0)


def test_hidream_o1_reference_image_with_alpha(o1):
    x = torch.randn(1, 3, 64, 64)
    ref = torch.rand(1, 64, 64, 4)
    out = run_o1(o1, x, [ref])
    o1.clear_kv_cache()
    torch.testing.assert_close(out, run_o1(o1, x, [ref[..., :3]]), rtol=0, atol=0)
