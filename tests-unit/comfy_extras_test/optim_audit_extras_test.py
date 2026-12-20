import json
import types
import uuid

import pytest
import torch
import torch.fft as fft
from pydantic import BaseModel

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_api_nodes.util import client, request_logger  # noqa: E402
from comfy_extras import nodes_easycache as ne  # noqa: E402
from comfy_extras import nodes_freelunch, nodes_fresca, nodes_mask, nodes_mesh_postprocess  # noqa: E402


class StatusModel(BaseModel):
    status: str


def test_model_extractor_does_not_return_stale_model_for_reused_dict_id():
    extract = client._wrap_model_extractor(StatusModel, lambda m: m.status)
    seen = []
    for status in ["queued", "processing", "processing", "processing", "completed"]:
        response = json.loads(json.dumps({"status": status}))
        seen.append(extract(response))
        del response
    assert seen == ["queued", "processing", "processing", "processing", "completed"]


def test_log_truncates_long_strings_and_keeps_short_fields():
    long_value = "A" * 100_000
    payload = {"prompt": "hello", "images": [{"data": long_value}, "short"], "n": 3}
    logged = request_logger._format_data_for_logging(payload)
    assert len(logged) < 5_000
    assert "100000 chars" in logged
    parsed = json.loads(logged.replace(logged[logged.index("A"):logged.index("...[truncated")], ""))
    assert parsed["prompt"] == "hello"
    assert parsed["images"][1] == "short"
    assert parsed["n"] == 3
    assert payload["images"][0]["data"] == long_value


def test_log_short_payload_unchanged():
    payload = {"a": "x" * 1024, "b": [1, 2, {"c": None}]}
    assert json.loads(request_logger._format_data_for_logging(payload)) == payload


def run_cache(holder, steps=8):
    holder.start_t = 1e9
    holder.end_t = 0.0
    u = uuid.uuid4()
    gen = torch.Generator().manual_seed(0)
    base = torch.randn(1, 4, 16, 16, generator=gen)
    for step in range(steps):
        x = base * (1.0 - step / 20.0)
        sigma = torch.tensor([1.0 - step / steps])
        holder.skip_current_step = False
        ne.easycache_forward_wrapper(lambda *a, **k: a[0] * 0.5, x, sigma, None, None, {"easycache": holder, "sigmas": sigma, "uuids": [u]})


@pytest.mark.parametrize("verbose", [False, True])
def test_easycache_records_rates_only_when_verbose(verbose):
    holder = ne.EasyCacheHolder(0.0001, 0.0, 1.0, 8, False, verbose=verbose, output_channels=4)
    run_cache(holder)
    assert bool(holder.approx_output_change_rates) == verbose
    assert bool(holder.output_change_rates) == verbose


def old_freelunch_filter(x, threshold, scale):
    x_freq = torch.fft.fftn(x.float(), dim=(-2, -1))
    x_freq = torch.fft.fftshift(x_freq, dim=(-2, -1))
    B, C, H, W = x_freq.shape
    mask = torch.ones((B, C, H, W), device=x.device)
    crow, ccol = H // 2, W // 2
    mask[..., crow - threshold:crow + threshold, ccol - threshold:ccol + threshold] = scale
    x_freq = x_freq * mask
    x_freq = torch.fft.ifftshift(x_freq, dim=(-2, -1))
    return torch.fft.ifftn(x_freq, dim=(-2, -1)).real.to(x.dtype)


def old_fresca_filter(x, scale_low=1.0, scale_high=1.5, freq_cutoff=20):
    dtype, device = x.dtype, x.device
    x = x.to(torch.float32)
    x_freq = fft.fftshift(fft.fftn(x, dim=(-2, -1)), dim=(-2, -1))
    mask = torch.ones(x_freq.shape, device=device) * scale_high
    m = mask
    for d in range(2):
        dim = len(x_freq.shape) - 2 + d
        cc = x_freq.shape[dim] // 2
        f_c = min(freq_cutoff, cc)
        m = m.narrow(dim, cc - f_c, f_c * 2)
    m[:] = scale_low
    x_freq = x_freq * mask
    return fft.ifftn(fft.ifftshift(x_freq, dim=(-2, -1)), dim=(-2, -1)).real.to(dtype)


@pytest.mark.parametrize("shape", [(2, 4, 16, 16), (1, 3, 9, 12), (4, 8, 8)])
@pytest.mark.parametrize("threshold", [1, 3, 20])
def test_fourier_filters_match_old(shape, threshold):
    x = torch.randn(*shape)
    if len(shape) == 4:
        assert torch.equal(nodes_freelunch.Fourier_filter(x, threshold, 0.7), old_freelunch_filter(x, threshold, 0.7))
    assert torch.equal(nodes_fresca.Fourier_filter(x, 0.5, 1.4, threshold), old_fresca_filter(x, 0.5, 1.4, threshold))


def old_feather(mask, left, top, right, bottom):
    output = mask.reshape((-1, mask.shape[-2], mask.shape[-1])).clone()
    left = min(left, output.shape[-1])
    right = min(right, output.shape[-1])
    top = min(top, output.shape[-2])
    bottom = min(bottom, output.shape[-2])
    for x in range(left):
        output[:, :, x] *= (x + 1.0) / left
    for x in range(right):
        output[:, :, -(x + 1)] *= (x + 1) / right
    for y in range(top):
        output[:, y, :] *= (y + 1) / top
    for y in range(bottom):
        output[:, -(y + 1), :] *= (y + 1) / bottom
    return output


@pytest.mark.parametrize("shape", [(2, 20, 30), (1, 7, 5), (16, 16)])
@pytest.mark.parametrize("edges", [(0, 0, 0, 0), (5, 3, 4, 6), (100, 100, 100, 100), (3, 0, 0, 9), (13, 13, 13, 13)])
def test_feather_mask_matches_old_loop(shape, edges):
    mask = torch.rand(*shape)
    left, top, right, bottom = edges
    new = nodes_mask.FeatherMask.execute(mask, left, top, right, bottom).args[0]
    assert torch.equal(new, old_feather(mask, left, top, right, bottom))


def test_paint_mesh_shares_geometry_and_does_not_touch_input():
    mesh = types.SimpleNamespace(vertices=torch.rand(1, 6, 3) - 0.5, faces=torch.zeros(1, 2, 3, dtype=torch.long), vertex_colors=None)
    coords = torch.tensor([[0, 0, 0], [3, 3, 3]])
    colors = torch.rand(2, 3)
    out = nodes_mesh_postprocess.paint_mesh_with_voxels(mesh, coords, colors, 4)
    assert mesh.vertex_colors is None
    assert out.vertex_colors.shape == (1, 6, 3)
    assert out.vertices is mesh.vertices
