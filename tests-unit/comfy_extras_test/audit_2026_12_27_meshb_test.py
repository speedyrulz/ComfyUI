import numpy as np
import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management  # noqa: E402
from comfy.ldm.depth_anything_3 import ray_pose  # noqa: E402
from comfy.ldm.moge import geometry, panorama  # noqa: E402
from comfy_api.latest import Types  # noqa: E402
from comfy_extras import nodes_mesh_postprocess, nodes_moge, nodes_sam3d_body  # noqa: E402
from comfy_extras.mesh3d.uv_unwrap import mesh as uv_mesh, segment  # noqa: E402
from comfy_extras.sam3d_body import utils as sam3d_utils  # noqa: E402
from comfy_extras.sam3d_body.export import capsules  # noqa: E402


def sphere(n=24, m=12):
    """Closed welded sphere of radius 1."""
    theta = np.linspace(0, np.pi, m + 1)[1:-1, None]
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)[None]
    rings = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.broadcast_to(np.cos(theta), (m - 1, n))], -1)
    vertices = np.concatenate([[[0, 0, 1]], rings.reshape(-1, 3), [[0, 0, -1]]]).astype(np.float32)
    i, j = np.arange(n), (np.arange(n) + 1) % n
    faces = [np.stack([0 * i, 1 + i, 1 + j], 1)]
    for r in range(m - 2):
        a, b = 1 + r * n + i, 1 + r * n + j
        faces += [np.stack([a, a + n, b + n], 1), np.stack([a, b + n, b], 1)]
    last = 1 + (m - 2) * n
    faces.append(np.stack([last + j, last + i, 0 * i + len(vertices) - 1], 1))
    return vertices, np.concatenate(faces).astype(np.int64)


def make_mesh(vertices, faces):
    return Types.MESH(torch.as_tensor(vertices)[None], torch.as_tensor(faces)[None])


def test_openpose_3d_hand_bones_use_the_colour_of_their_end_keypoint(monkeypatch):
    monkeypatch.setattr(capsules, "openpose_render_keypoints",
                        lambda person, pose_data, part, dim: np.ones(({"body": 18}.get(part, 21), 3), np.float32) if part != "hand_l" else None)
    _, _, colors, is_hand = capsules._build_specs_from_pose(
        [{"pred_cam_t": (0, 0, 5)}], {}, include_hands=True, palette="openpose")
    expected = capsules.OPENPOSE_HAND_COLORS_21[[b for _, b in capsules.OPENPOSE_HAND_PAIRS]]
    np.testing.assert_allclose(colors[is_hand][:, :3], expected)


def test_sam3d_body_smooth_covers_face_keypoints():
    noise = np.random.default_rng(0).normal(size=(12, 70, 3)).astype(np.float32)
    frames = [[{"pred_keypoints_2d": n[:, :2], "pred_face_keypoints_2d": n[:, :2],
                "pred_keypoints_3d": n, "pred_face_keypoints_3d": n}] for n in noise]
    out = nodes_sam3d_body.SAM3DBody_Smooth.execute({"frames": frames}, 1.0, "gaussian", 7, 30.0).args[0]["frames"]
    for (person,), raw in zip(out, noise):
        assert not np.allclose(person["pred_face_keypoints_3d"], raw)
        for dim in ("2d", "3d"):
            np.testing.assert_array_equal(person[f"pred_face_keypoints_{dim}"], person[f"pred_keypoints_{dim}"])
