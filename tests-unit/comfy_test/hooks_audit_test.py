import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.hooks  # noqa: E402


def make_group():
    group = comfy.hooks.HookKeyframeGroup()
    for strength, start_t in ((1.0, 14.6), (0.5, 1.0)):
        kf = comfy.hooks.HookKeyframe(strength=strength)
        kf.start_t = start_t
        group.add(kf)
    return group


def test_s11_reset_clears_curr_t():
    group = make_group()
    transformer_options = {"sample_sigmas": torch.tensor([14.6, 0.5, 0.0])}
    group.prepare_current_keyframe(0.5, transformer_options)

    group.reset()

    assert group._curr_t == -1.


def test_s11_keyframe_prepared_again_for_same_t_after_reset():
    group = make_group()
    transformer_options = {"sample_sigmas": torch.tensor([14.6, 0.5, 0.0])}
    group.prepare_current_keyframe(14.6, transformer_options)
    assert group._current_used_steps == 1

    group.reset()
    group.prepare_current_keyframe(14.6, transformer_options)

    assert group._current_used_steps == 1
    assert group._curr_t == 14.6
