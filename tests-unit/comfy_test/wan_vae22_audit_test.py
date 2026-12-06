import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.ldm.wan.vae2_2 import WanVAE, count_conv3d, patchify, unpatchify


def make_vae():
    torch.manual_seed(0)
    vae = WanVAE(dim=4, dec_dim=4, z_dim=8, dim_mult=[1, 1, 1, 1], num_res_blocks=1).eval()
    with torch.no_grad():
        for p in vae.parameters():
            p.normal_(0.0, 0.3)
    return vae


def old_encode(self, x):
    conv_idx = [0]
    feat_map = [None] * count_conv3d(self.encoder)
    x = patchify(x, patch_size=self.patch_size)
    t = x.shape[2]
    iter_ = 1 + (t - 1) // 4
    for i in range(iter_):
        conv_idx = [0]
        if i == 0:
            out = self.encoder(x[:, :, :1, :, :], feat_cache=feat_map, feat_idx=conv_idx)
        else:
            out_ = self.encoder(x[:, :, 1 + 4 * (i - 1):1 + 4 * i, :, :], feat_cache=feat_map, feat_idx=conv_idx)
            out = torch.cat([out, out_], 2)
    mu, log_var = self.conv1(out).chunk(2, dim=1)
    return mu


def old_decode(self, z):
    conv_idx = [0]
    feat_map = [None] * count_conv3d(self.decoder)
    iter_ = z.shape[2]
    x = self.conv2(z)
    for i in range(iter_):
        conv_idx = [0]
        if i == 0:
            out = self.decoder(x[:, :, i:i + 1, :, :], feat_cache=feat_map, feat_idx=conv_idx, first_chunk=True)
        else:
            out_ = self.decoder(x[:, :, i:i + 1, :, :], feat_cache=feat_map, feat_idx=conv_idx)
            out = torch.cat([out, out_], 2)
    return unpatchify(out, patch_size=self.patch_size)


def count_frame_assembly_cats(monkeypatch, frames):
    calls = []
    original = torch.cat

    def spy(tensors, *args, **kwargs):
        calls.append(len(tensors))
        return original(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "cat", spy)
    return calls


def test_p2_decode_equals_old_loop_and_concatenates_once(monkeypatch):
    vae = make_vae()
    z = torch.randn(1, 8, 5, 4, 4, generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        expected = old_decode(vae, z)
        calls = count_frame_assembly_cats(monkeypatch, 5)
        out = vae.decode(z)
    assert torch.equal(out, expected)
    assert 5 in calls


def test_p2_encode_equals_old_loop_and_concatenates_once(monkeypatch):
    vae = make_vae()
    x = torch.randn(1, 3, 17, 32, 32, generator=torch.Generator().manual_seed(2))
    with torch.inference_mode():
        expected = old_encode(vae, x)
        calls = count_frame_assembly_cats(monkeypatch, 5)
        out = vae.encode(x)
    assert torch.equal(out, expected)
    assert 5 in calls


def test_p2_single_frame_and_short_clips_equal_old_loop():
    vae = make_vae()
    with torch.inference_mode():
        z = torch.randn(1, 8, 1, 4, 4, generator=torch.Generator().manual_seed(1))
        assert torch.equal(vae.decode(z), old_decode(vae, z))
        x = torch.randn(1, 3, 5, 32, 32, generator=torch.Generator().manual_seed(2))
        assert torch.equal(vae.encode(x), old_encode(vae, x))
