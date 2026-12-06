from unittest.mock import MagicMock

import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras import nodes_minimax_h3  # noqa: E402


class StubVAE:
    def __init__(self):
        self.encoded = []

    def encode(self, px):
        self.encoded.append(px)
        return torch.zeros(1, 4, (px.shape[0] - 1) // 4 + 1, px.shape[1] // 16, px.shape[2] // 16)


def _encode_reference(video, length, monkeypatch):
    sizes = []
    real_resize = nodes_minimax_h3._resize

    def spy(image, width, height, crop):
        sizes.append(image.shape[0])
        return real_resize(image, width, height, crop)

    monkeypatch.setattr(nodes_minimax_h3, "_resize", spy)
    clip = MagicMock()
    vae = StubVAE()
    nodes_minimax_h3.MiniMaxH3ReferenceToVideo.execute(clip, "a prompt", 64, 64, length, vae=vae, ref_videos={"ref_video_1": video})
    return sizes, vae.encoded[0], clip.tokenize.call_args.kwargs["minimax_ref_items"][0]["data"]


def test_p3_h3_reference_video_is_cut_before_resize(monkeypatch):
    length = 24
    frame_count = nodes_minimax_h3.temporal_shape(length)[0]
    video = torch.rand(frame_count + 30, 64, 96, 3)
    sizes, encoded, qwen_frames = _encode_reference(video, length, monkeypatch)
    assert max(sizes) <= frame_count

    cw, ch = nodes_minimax_h3.adapt_canvas(96, 64)
    if 96 * 64 < cw * ch:
        cw, ch = max(32, round(96 / 32) * 32), max(32, round(64 / 32) * 32)
    n = frame_count
    while n % 17 != 5:
        n -= 1
    expected = nodes_minimax_h3._resize(video, cw, ch, "disabled")[:n]
    assert torch.equal(encoded, expected)
    assert torch.equal(qwen_frames, expected[::nodes_minimax_h3.FPS // 2])


def test_p3_h3_reference_video_shorter_than_frame_count_unchanged(monkeypatch):
    length = 24
    video = torch.rand(22, 64, 96, 3)
    sizes, encoded, _ = _encode_reference(video, length, monkeypatch)
    assert sizes == [22]
    assert encoded.shape[0] == 22
