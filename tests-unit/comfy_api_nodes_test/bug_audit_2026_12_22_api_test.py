import asyncio
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_api_nodes import nodes_bytedance  # noqa: E402
from comfy_api_nodes import nodes_gemini  # noqa: E402
from comfy_api_nodes import nodes_kling  # noqa: E402
from comfy_api_nodes import nodes_recraft  # noqa: E402
from comfy_api_nodes.apis.bytedance import ImageTaskCreationResponse  # noqa: E402
from comfy_api_nodes.apis.kling import TaskStatusResponse  # noqa: E402
from comfy_api_nodes.util import upload_helpers  # noqa: E402
from comfy_api_nodes.util.conversions import image_tensor_pair_to_batch  # noqa: E402
from comfy_api_nodes.util.conversions import tensor_to_bytesio  # noqa: E402
from comfy_api_nodes.util.conversions import tensor_to_pil  # noqa: E402


def png_array(data):
    return np.array(Image.open(io.BytesIO(data)))


def returns(value):
    async def stub(*args, **kwargs):
        return value
    return stub


@pytest.fixture
def uploads(monkeypatch):
    """Capture the bytes that would be sent to the Comfy API storage."""
    sent = []

    async def fake_upload_file(cls, upload_url, file, **kwargs):
        file.seek(0)
        sent.append(file.read())

    async def fake_create(cls, **kwargs):
        return SimpleNamespace(upload_url="put", download_url=f"https://upload/{len(sent)}")

    monkeypatch.setattr(upload_helpers, "sync_op", fake_create)
    monkeypatch.setattr(upload_helpers, "upload_file", fake_upload_file)
    return sent


@pytest.mark.parametrize("shape", [(1, 4, 6, 1), (4, 6, 1), (1, 4, 1, 1)])
def test_tensor_to_pil_encodes_one_channel_masks(shape):
    mask = torch.zeros(shape)
    mask[..., 0, :, 0] = 1.0
    image = tensor_to_pil(mask)
    assert image.mode == "L"
    assert np.array_equal(np.array(image), mask.reshape(4, -1).numpy() * 255)


def test_recraft_inpainting_repeats_a_single_mask_over_the_image_batch(monkeypatch):
    sent = []

    async def fake_request(cls, image, mask, **kwargs):
        sent.append(mask)
        return [tensor_to_bytesio(image)]

    monkeypatch.setattr(nodes_recraft, "handle_recraft_file_request", fake_request)
    mask = torch.zeros(1, 8, 8)
    mask[:, :4] = 1.0
    out = asyncio.run(
        nodes_recraft.RecraftImageInpaintingNode.execute(
            image=torch.stack([torch.zeros(8, 8, 3), torch.ones(8, 8, 3)]), mask=mask, prompt="p", n=1, seed=0
        )
    )
    assert len(sent) == 2
    assert all(torch.equal(m, mask.unsqueeze(-1)) for m in sent)
    assert out.args[0].mean(dim=(1, 2, 3)).tolist() == [0.0, 1.0]


def run_first_last_frame(monkeypatch, first_frame, last_frame):
    monkeypatch.setattr(nodes_bytedance, "process_video_task", returns(None))
    asyncio.run(
        nodes_bytedance.ByteDanceFirstLastFrameNode.execute(
            model="seedance-1-0-pro-250528",
            prompt="p",
            first_frame=first_frame,
            last_frame=last_frame,
            resolution="480p",
            aspect_ratio="16:9",
            duration=5,
            seed=1,
            camera_fixed=False,
            watermark=False,
        )
    )


def test_bytedance_first_last_frame_sends_the_last_frame_of_a_batched_first_frame(monkeypatch, uploads):
    first = torch.cat([torch.full((1, 300, 300, 3), 0.2), torch.full((1, 300, 300, 3), 0.4)])
    run_first_last_frame(monkeypatch, first, torch.ones(1, 300, 300, 3))
    assert [png_array(data)[0, 0].tolist() for data in uploads] == [[51] * 3, [255] * 3]


@pytest.mark.parametrize("channels", [(3, 4), (4, 3)])
def test_image_tensor_pair_to_batch_mixes_rgb_and_rgba(channels):
    images = [torch.rand(1, 6, 4, c) for c in channels]
    out = image_tensor_pair_to_batch(*images)
    assert out.shape == (2, 6, 4, 4)
    for result, image, c in zip(out, images, channels):
        assert torch.allclose(result[..., :c], image[0], atol=1e-6)
        assert c == 4 or (result[..., 3] == 1.0).all()


@pytest.mark.parametrize(
    "node, kwargs",
    [
        (nodes_bytedance.ByteDanceSeedreamNode, {"model": "seedream-4-0-250828", "prompt": "p"}),
        (nodes_bytedance.ByteDanceSeedreamNodeV2, {"model": {"model": "seedream-4-0-250828"}, "prompt": "p"}),
    ],
)
def test_seedream_reports_the_provider_error_when_no_image_comes_back(monkeypatch, node, kwargs):
    response = ImageTaskCreationResponse(
        model="seedream", created=1, data=[], error={"code": "Sensitive", "message": "blocked by policy"}
    )
    monkeypatch.setattr(nodes_bytedance, "sync_op", returns(response))
    with pytest.raises(RuntimeError, match="Code: Sensitive, message: blocked by policy"):
        asyncio.run(node.execute(**kwargs))


def test_kling_omni_image_sends_all_ten_references(monkeypatch, uploads):
    requests = []

    async def fake_sync_op(cls, endpoint, response_model, data):
        requests.append(data)
        return response_model(code=1200, message="stop here")

    monkeypatch.setattr(nodes_kling, "sync_op", fake_sync_op)
    with pytest.raises(RuntimeError, match="stop here"):
        asyncio.run(
            nodes_kling.OmniProImageNode.execute(
                "kling-v3-omni", "mix @image1 with @image10", "1K", "1:1", reference_images=torch.zeros(10, 300, 300, 3)
            )
        )
    assert len(requests[0].image_list) == len(uploads) == 10


KLING_REJECTION = TaskStatusResponse(code=1301, message="prompt violates content policy")


def run_kling_video(start_frame):
    return asyncio.run(
        nodes_kling.KlingVideoNode.execute(
            multi_shot={"multi_shot": "disabled", "duration": 5, "prompt": "p", "negative_prompt": ""},
            generate_audio=False,
            model={"model": "kling-v3", "resolution": "720p", "aspect_ratio": "16:9"},
            seed=0,
            start_frame=start_frame,
        )
    )


@pytest.mark.parametrize("start_frame", [None, torch.zeros(1, 300, 300, 3)])
def test_kling_video_reports_a_rejected_request(monkeypatch, uploads, start_frame):
    monkeypatch.setattr(nodes_kling, "sync_op", returns(KLING_REJECTION))
    with pytest.raises(RuntimeError, match="Code: 1301, Message: prompt violates content policy"):
        run_kling_video(start_frame)


@pytest.mark.parametrize(
    "start_frame, path", [(None, "text2video"), (torch.zeros(1, 300, 300, 3), "image2video")]
)
def test_kling_video_polls_the_created_task(monkeypatch, uploads, start_frame, path):
    polled = []

    async def fake_poll_op(cls, endpoint, **kwargs):
        polled.append(endpoint.path)
        return SimpleNamespace(data=SimpleNamespace(task_result=SimpleNamespace(videos=[SimpleNamespace(url="u")])))

    created = SimpleNamespace(code=0, data=SimpleNamespace(task_id="42"))
    monkeypatch.setattr(nodes_kling, "sync_op", returns(created))
    monkeypatch.setattr(nodes_kling, "poll_op", fake_poll_op)
    monkeypatch.setattr(nodes_kling, "download_url_to_video_output", returns("video"))
    assert run_kling_video(start_frame).args == ("video",)
    assert polled == [f"/proxy/kling/v1/videos/{path}/42"]


def test_kling_task_creation_check_reports_a_rejected_request():
    with pytest.raises(Exception, match="Kling initial request failed. Code: 1301, Message: prompt violates"):
        nodes_kling.validate_task_creation_response(KLING_REJECTION)


def test_gemini_images_of_different_sizes_are_resized_to_the_first(monkeypatch):
    images = [torch.rand(1, 4, 8, 3), torch.full((1, 8, 4, 3), 0.25), torch.full((1, 4, 8, 4), 0.5)]
    monkeypatch.setattr(nodes_gemini, "get_images_from_response", returns(images))
    out = asyncio.run(nodes_gemini.get_image_from_response(None))
    assert out.shape == (3, 4, 8, 4)
    assert torch.equal(out[0, ..., :3], images[0][0])
    assert torch.allclose(out[1, ..., :3], torch.tensor(0.25))
    assert torch.equal(out[2], images[2][0])
