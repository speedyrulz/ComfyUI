import uuid

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras import nodes_easycache as ne  # noqa: E402


def make_inputs(reset_at):
    # slowly changing inputs so that some steps are skipped
    gen = torch.Generator().manual_seed(0)
    base = torch.randn(1, 4, 16, 16, generator=gen)
    xs = []
    for step in range(14):
        x = base * (1.0 - step / 28.0) + 0.02 * torch.randn(1, 4, 16, 16, generator=gen)
        xs.append(x[..., :12] if step >= reset_at else x)
    return xs


def model(x):
    return x * 0.5 + 0.3 * torch.sin(3 * x)


def run_easycache(xs, first_step):
    holder = ne.EasyCacheHolder(0.2, 0.0, 1.0, 8, False, output_channels=4)
    holder.start_t = 1e9
    holder.end_t = 0.0
    u = uuid.uuid4()
    executed = []
    for step in range(first_step, len(xs)):
        def executor(*args, **kwargs):
            executed.append(step)
            return model(args[0])
        sigma = torch.tensor([1.0 - step / 14.0])
        holder.skip_current_step = False
        ne.easycache_forward_wrapper(executor, xs[step], sigma, None, None, {"easycache": holder, "sigmas": sigma, "uuids": [u]})
    return executed


def run_lazycache(xs, first_step):
    holder = ne.LazyCacheHolder(0.2, 0.0, 1.0, 8, False, output_channels=4)
    holder.start_t = 1e9
    holder.end_t = 0.0
    executed = []
    for step in range(first_step, len(xs)):
        def executor(*args, **kwargs):
            executed.append(step)
            return model(args[0])
        sigma = torch.tensor([1.0 - step / 14.0])
        ne.lazycache_predict_noise_wrapper(executor, xs[step], sigma, {"transformer_options": {"easycache": holder}})
    return executed


@pytest.mark.parametrize("run", [run_easycache, run_lazycache])
def test_t2_reset_mid_run_behaves_like_fresh_start(run):
    # the latent size changes at step 5, which resets the state
    xs = make_inputs(reset_at=5)
    executed = run(xs, 0)
    fresh = run(xs, 5)
    assert [s for s in executed if s >= 5] == fresh
    assert 2 < len(fresh) < 9


def test_t2_reset_clears_rate_to_unknown():
    assert ne.EasyCacheHolder(0.2, 0.0, 1.0, 8, False).reset().relative_transformation_rate is None
    assert ne.LazyCacheHolder(0.2, 0.0, 1.0, 8, False).reset().relative_transformation_rate is None


def make_holder(uuids, diffs, audio_diffs=None):
    holder = ne.EasyCacheHolder(0.2, 0.0, 1.0, 8, False, output_channels=4)
    holder.first_cond_uuid = uuids[0]
    holder.uuid_cache_diffs = dict(zip(uuids, diffs))
    holder.uuid_cache_diffs_audio = dict(zip(uuids, audio_diffs or []))
    return holder


def test_t3_apply_cache_diff_plain_does_not_edit_input():
    uuids = [uuid.uuid4(), uuid.uuid4()]
    diffs = [torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)]
    x = torch.randn(2, 4, 8, 8)
    before = x.clone()
    expected = x.clone()
    expected[0:1] += diffs[0]
    expected[1:2] += diffs[1]

    out = make_holder(uuids, diffs).apply_cache_diff(x, uuids)

    assert torch.equal(x, before)
    assert torch.equal(out, expected)


def test_t3_apply_cache_diff_mismatched_dims_does_not_edit_input():
    uuids = [uuid.uuid4(), uuid.uuid4()]
    diffs = [torch.randn(1, 4, 6, 8), torch.randn(1, 4, 6, 8)]
    x = torch.randn(2, 4, 8, 8)
    before = x.clone()
    expected = x.clone()
    expected[0:1, :, 2:, :] += diffs[0]
    expected[1:2, :, 2:, :] += diffs[1]

    out = make_holder(uuids, diffs).apply_cache_diff(x, uuids)

    assert torch.equal(x, before)
    assert torch.equal(out, expected)


def test_t3_apply_cache_diff_audio_does_not_edit_input():
    uuids = [uuid.uuid4()]
    audio_diffs = [torch.randn(1, 8, 20)]
    ax = torch.randn(1, 8, 20)
    before = ax.clone()

    out = make_holder(uuids, [torch.randn(1, 4, 8, 8)], audio_diffs).apply_cache_diff(ax, uuids, is_audio=True)

    assert torch.equal(ax, before)
    assert torch.equal(out, before + audio_diffs[0])


def test_t3_skipped_step_leaves_model_input_untouched():
    u = uuid.uuid4()
    diff = torch.full((1, 4, 8, 8), 0.25)
    holder = make_holder([u], [diff])
    holder.start_t = 1e9
    holder.end_t = 0.0
    holder.skip_current_step = True
    holder.state_metadata = (torch.device("cpu"), torch.float32, (4, 8, 8))
    x = torch.randn(1, 4, 8, 8)
    before = x.clone()
    sigma = torch.tensor([0.6])

    out = ne.easycache_forward_wrapper(lambda *args, **kwargs: pytest.fail("model should be skipped"), x, sigma, None, None, {"easycache": holder, "sigmas": sigma, "uuids": [u]})

    assert torch.equal(x, before)
    assert torch.equal(out, before + diff)
