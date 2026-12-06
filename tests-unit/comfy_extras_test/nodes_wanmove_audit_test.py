import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_wanmove import GenerateTracks, WanMoveTrackToVideo, WanMoveTracksFromCoords, create_pos_embeddings, replace_feature  # noqa: E402

WIDTH, HEIGHT, LENGTH = 96, 64, 9


class StubVAE:
    def encode(self, px):
        f, h, w, c = px.shape
        return torch.randn(1, 16, (f - 1) // 4 + 1, h // 8, w // 8)


def _tracks(num_tracks, track_mask=None):
    return GenerateTracks.execute(WIDTH, HEIGHT, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, LENGTH, num_tracks, 0.05, track_mask=track_mask)[0]


def _track_to_video(tracks, batch_size, img=None):
    pos = [[torch.zeros(1, 4), {}]]
    neg = [[torch.zeros(1, 4), {}]]
    if img is None:
        img = torch.rand(1, HEIGHT, WIDTH, 3)
    torch.manual_seed(0)
    with torch.inference_mode():
        return WanMoveTrackToVideo.execute(pos, neg, StubVAE(), WIDTH, HEIGHT, LENGTH, batch_size, 1.0, tracks=tracks, start_image=img)


def test_n2_track_to_video_batch_size_matches_batch_one():
    tracks = _tracks(3)
    img = torch.rand(1, HEIGHT, WIDTH, 3)
    single = _track_to_video(tracks, 1, img)
    batched = _track_to_video(tracks, 2, img)
    assert batched[2]["samples"].shape[0] == 2
    assert torch.equal(batched[0][0][1]["concat_latent_image"], single[0][0][1]["concat_latent_image"])
    assert torch.equal(batched[0][0][1]["concat_mask"], single[0][0][1]["concat_mask"])


def test_n2_track_to_video_batch_one_unchanged():
    tracks = _tracks(3)
    img = torch.rand(1, HEIGHT, WIDTH, 3)
    out = _track_to_video(tracks, 1, img)
    torch.manual_seed(0)
    with torch.inference_mode():
        concat_latent_image = StubVAE().encode(torch.cat([img, torch.ones(LENGTH - 1, HEIGHT, WIDTH, 3) * 0.5]))
        track_pos = create_pos_embeddings(tracks["track_path"][:LENGTH], tracks["track_visibility"], [4, 8, 8], HEIGHT, WIDTH, track_num=3)
        expected = replace_feature(concat_latent_image, track_pos.unsqueeze(0), 1.0)
    assert torch.equal(out[0][0][1]["concat_latent_image"], expected)


def test_n5_generate_tracks_mask_visibility_one_column_per_track():
    mask = torch.ones(LENGTH, 8, 8)
    mask[3:5] = 0
    tracks = _tracks(3, track_mask=mask)
    assert tracks["track_visibility"].shape == (LENGTH, 3)
    expected = (mask > 0).any(dim=(1, 2))
    assert torch.equal(tracks["track_visibility"], expected.unsqueeze(-1).expand(-1, 3))
    _track_to_video(tracks, 1)


def test_n5_generate_tracks_single_track_and_no_mask_unchanged():
    assert _tracks(1, track_mask=torch.ones(LENGTH, 8, 8))["track_visibility"].shape == (LENGTH, 1)
    visibility = _tracks(3)["track_visibility"]
    assert visibility.shape == (LENGTH, 3) and visibility.all()


def test_n5_tracks_from_coords_mask_visibility_one_column_per_track():
    coords = '[' + ','.join('[' + ','.join('{"x": %d, "y": %d}' % (f * 4 + n * 8, f * 2 + n) for f in range(LENGTH)) + ']' for n in range(3)) + ']'
    mask = torch.ones(LENGTH, 8, 8)
    tracks = WanMoveTracksFromCoords.execute(coords, track_mask=mask)[0]
    assert tracks["track_visibility"].shape == (LENGTH, 3)
    _track_to_video(tracks, 1)
