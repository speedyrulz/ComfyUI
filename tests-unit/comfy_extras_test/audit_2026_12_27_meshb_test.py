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


def test_sam3_track_masks_are_resized_one_frame_at_a_time(monkeypatch):
    packed = torch.randint(0, 256, (5, 2, 8, 2), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    packed[3, 1] = 0
    resized = torch.nn.functional.interpolate(sam3d_utils.unpack_masks(packed).float(), size=(30, 50), mode="bilinear", align_corners=False)
    expected = (resized > 0.5).to(torch.uint8)
    sizes = []
    interpolate = torch.nn.functional.interpolate
    monkeypatch.setattr(sam3d_utils.F, "interpolate", lambda x, *args, **kwargs: sizes.append(x.shape[0]) or interpolate(x, *args, **kwargs))
    boxes, masks = sam3d_utils.inputs_from_sam3_track({"packed_masks": packed}, 5, 30, 50)
    assert sizes == [2] * 5
    assert torch.equal(torch.stack(masks), expected[..., None])
    assert torch.equal(torch.stack(boxes), torch.stack([torch.stack([sam3d_utils._bbox_from_mask(m) for m in f]) for f in expected]))


@pytest.mark.parametrize("decimation", (1, 2, 3, 4, 8))
def test_grid_mesh_cuts_depth_jumps_at_every_decimation(decimation):
    ys, xs = torch.meshgrid(torch.arange(64.0), torch.arange(80.0), indexing="ij")
    depth = torch.where((xs - 37) ** 2 + (ys - 30) ** 2 < 19 ** 2, 1.0, 3.0)
    vertices, faces, _ = geometry.triangulate_grid_mesh(torch.stack([xs, ys, depth], -1), decimation=decimation)
    z = vertices[faces][..., 2]
    assert set(z.unique().tolist()) == {1.0, 3.0}
    assert (z.amax(1) == z.amin(1)).all()


@pytest.mark.parametrize("decimation", (1, 3, 8))
def test_grid_mesh_uvs_point_at_pixel_centres(decimation):
    ys, xs = torch.meshgrid(torch.arange(30.0), torch.arange(50.0), indexing="ij")
    vertices, _, uvs = geometry.triangulate_grid_mesh(torch.stack([xs, ys, torch.ones_like(xs)], -1), decimation=decimation)
    torch.testing.assert_close(uvs * torch.tensor([50.0, 30.0]) - 0.5, vertices[:, :2])


def test_moge_inference_moves_results_to_the_intermediate_device(monkeypatch):
    class Model:
        def infer(self, image, **kwargs):
            b, _, h, w = image.shape
            return {"points": torch.zeros(b, h, w, 3), "depth": torch.zeros(b, h, w), "intrinsics": torch.zeros(b, 3, 3),
                    "mask": torch.ones(b, h, w, dtype=torch.bool), "normal": torch.zeros(b, h, w, 3)}

    monkeypatch.setattr(comfy.model_management, "intermediate_device", lambda: torch.device("meta"))
    out = nodes_moge.MoGeInference.execute(Model(), torch.zeros(3, 4, 6, 3), 9, 0.0, 2, True, True, 3).args[0]
    assert out["image"].device.type == "cpu"
    for key in ("points", "depth", "intrinsics", "mask", "normal"):
        assert out[key].device.type == "meta" and out[key].shape[0] == 3


def test_panorama_views_are_sampled_without_copying_the_panorama(monkeypatch):
    image = torch.rand(3, 32, 64, generator=torch.Generator().manual_seed(0))
    extrinsics, intrinsics = panorama.get_panorama_cameras()
    calls = []
    sample = panorama._grid_sample_uv
    monkeypatch.setattr(panorama, "_grid_sample_uv", lambda img, uv, mode: calls.append((img, uv)) or sample(img, uv, mode))
    views = panorama.split_panorama_image(image, extrinsics, intrinsics, 16)
    assert views.shape == (len(extrinsics), 3, 16, 16)
    assert all(img.shape[0] == 1 and img.data_ptr() == image.data_ptr() for img, _ in calls)
    uvs = torch.cat([uv for _, uv in calls])
    assert torch.equal(views, sample(image.expand(len(uvs), -1, -1, -1).contiguous(), uvs))


@pytest.mark.parametrize("points", (4, 5, 3000))
def test_ray_pose_homography_does_not_build_a_full_u(monkeypatch, points):
    src = torch.rand(points, 2, generator=torch.Generator().manual_seed(0))
    H = torch.tensor([[1.1, 0.1, 0.2], [-0.1, 0.9, 0.3], [0.1, -0.2, 1.0]])
    dst = torch.cat([src, torch.ones(points, 1)], 1) @ H.T
    dst = dst[:, :2] / dst[:, 2:]
    shapes = []
    svd = torch.linalg.svd

    def spy(*args, **kwargs):
        out = svd(*args, **kwargs)
        shapes.append(out[0].shape[-1])
        return out

    monkeypatch.setattr(torch.linalg, "svd", spy)
    single = ray_pose._find_homography_weighted_lsq(src, dst, torch.ones(points))
    batched = ray_pose._find_homography_weighted_lsq_batched(src[None], dst[None], torch.ones(1, points))
    assert max(shapes) <= 9
    torch.testing.assert_close(single, H, atol=2e-3, rtol=0)
    torch.testing.assert_close(batched[0], H, atol=2e-3, rtol=0)


def reference_crease_split(vertices, faces, crease_angle):
    """The plain per-face union-find that the array version replaced."""
    tris = vertices[faces]
    face_n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    unit = face_n / np.linalg.norm(face_n, axis=1, keepdims=True)
    group = list(range(len(faces)))
    edges = {}
    for i, face in enumerate(faces.tolist()):
        for k in range(3):
            edges.setdefault(tuple(sorted((face[k], face[(k + 1) % 3]))), []).append(i)
    for pair in edges.values():
        if len(pair) == 2 and unit[pair[0]] @ unit[pair[1]] >= np.cos(np.radians(crease_angle)):
            old, new = group[pair[0]], group[pair[1]]
            group = [new if g == old else g for g in group]
    index = {}
    out_faces = [[index.setdefault((v, g), len(index)) for v in face] for face, g in zip(faces.tolist(), group)]
    remap = np.array([v for v, _ in index])
    normals = np.zeros((len(remap), 3))
    for k in range(3):
        np.add.at(normals, np.array(out_faces)[:, k], face_n)
    return vertices[remap], np.array(out_faces), (normals / np.linalg.norm(normals, axis=1, keepdims=True)).astype(np.float32), remap


@pytest.mark.parametrize("crease_angle", (0.0, 20.0, 45.0))
def test_crease_split_matches_the_union_find(monkeypatch, crease_angle):
    vertices, faces = sphere()
    vertices += np.random.default_rng(0).normal(size=vertices.shape).astype(np.float32) * 0.04
    faces = np.concatenate([faces[:-9], faces[:3]])  # open edges and edges with more than two faces
    calls = []
    components = nodes_mesh_postprocess.connected_components
    monkeypatch.setattr(nodes_mesh_postprocess, "connected_components", lambda *args, **kwargs: calls.append(1) or components(*args, **kwargs))
    out = nodes_mesh_postprocess._compute_vertex_face_normals(vertices, faces, crease_angle)
    assert calls == [1]
    for got, expected in zip(out, reference_crease_split(vertices, faces, crease_angle), strict=True):
        np.testing.assert_array_equal(got, expected)


def test_crease_angle_smooths_across_coincident_vertices():
    vertices, faces = sphere()
    normals = nodes_mesh_postprocess.MeshSmoothNormals.execute(make_mesh(vertices, faces), 60.0).args[0].normals[0]
    soup = make_mesh(vertices[faces].reshape(-1, 3), np.arange(faces.size).reshape(-1, 3))
    out = nodes_mesh_postprocess.MeshSmoothNormals.execute(soup, 60.0).args[0]
    assert out.vertices.shape == soup.vertices.shape
    welded = nodes_mesh_postprocess.MeshSmoothNormals.execute(make_mesh(vertices, faces), 60.0).args[0]
    assert torch.equal(out.normals[0][out.faces[0]], normals[welded.faces[0]])


def test_crease_angle_keeps_both_sides_of_a_double_sided_mesh_smooth():
    vertices, faces = sphere()
    both = make_mesh(np.concatenate([vertices, vertices]), np.concatenate([faces, faces[:, ::-1] + len(vertices)]))
    out = nodes_mesh_postprocess.MeshSmoothNormals.execute(both, 60.0).args[0]
    assert out.vertices.shape == both.vertices.shape
    outward = (out.normals[0] * out.vertices[0]).sum(-1)[out.faces[0]]
    assert (outward[:len(faces)] > 0.99).all() and (outward[len(faces):] < -0.99).all()


def test_crease_angle_keeps_an_unwelded_box_sharp():
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.float32)
    quads = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    soup = corners[quads[:, [0, 1, 2, 0, 2, 3]]].reshape(-1, 3)
    out = nodes_mesh_postprocess.MeshSmoothNormals.execute(make_mesh(soup, np.arange(36).reshape(-1, 3)), 60.0).args[0]
    assert torch.equal(out.normals[0].abs().max(-1).values, torch.ones(36))


@pytest.mark.parametrize("crease_angle", (60.0, 180.0))
@pytest.mark.parametrize("bad", (np.nan, np.inf))
def test_smooth_normals_ignore_a_vertex_that_is_not_finite(crease_angle, bad):
    vertices, faces = sphere()
    expected = nodes_mesh_postprocess.MeshSmoothNormals.execute(make_mesh(vertices, faces), crease_angle).args[0].normals[0]
    broken = np.concatenate([vertices, np.full((1, 3), bad, np.float32)])
    out = nodes_mesh_postprocess.MeshSmoothNormals.execute(make_mesh(broken, faces), crease_angle).args[0].normals[0]
    assert torch.equal(out[:len(expected)], expected)


def strips(widths, n=8):
    """Separate open strips, like hair cards."""
    z = np.linspace(0, 1, n + 1)
    vertices = [[[i * 0.1 + s * w, 0, h] for h in z for s in (0, 1)] for i, w in enumerate(widths)]
    k = 2 * np.arange(n)[:, None]
    faces = np.concatenate([k + [0, 1, 2], k + [1, 3, 2]])
    return np.array(vertices, np.float32).reshape(-1, 3), np.concatenate([faces + i * 2 * (n + 1) for i in range(len(widths))])


def test_fill_holes_keeps_open_strips():
    vertices, faces = strips([0.002, 0.004, 0.008, 0.03])
    out = nodes_mesh_postprocess.FillHoles.execute(make_mesh(vertices, faces), 1e-4, 1e-5, 16, False).args[0]
    assert torch.equal(out.vertices[0], torch.from_numpy(vertices))
    assert torch.equal(out.faces[0], torch.from_numpy(faces))


def test_fill_holes_still_welds_an_unwelded_mesh_with_slivers():
    vertices, faces = sphere()
    a, b, c = faces[100]
    sliver = vertices[a] + (vertices[b] - vertices[a]) * 1e-4  # splits one face into a normal and a very thin one
    vertices, faces = np.concatenate([vertices, sliver[None]]), np.concatenate([faces, [[a, len(vertices), c]]])
    faces[100] = [len(vertices) - 1, b, c]
    soup = vertices[faces].reshape(-1, 3) + np.random.default_rng(0).normal(size=(faces.size, 3)).astype(np.float32) * 2e-4
    out = nodes_mesh_postprocess.FillHoles.execute(make_mesh(soup, np.arange(faces.size).reshape(-1, 3)), 1e-4, 1e-5, 16, False).args[0]
    assert out.vertices.shape[1] < len(faces) < len(soup)


@pytest.mark.parametrize("max_iters", (1, 3, 1024))
def test_pec_clustering_updates_the_chart_graph_without_a_rebuild(monkeypatch, max_iters):
    vertices, faces = sphere(40, 24)
    vertices *= 1 + 0.15 * np.sin(9 * vertices[:, :1]) * np.cos(7 * vertices[:, 1:2])
    mesh = uv_mesh.build_mesh(torch.from_numpy(vertices), torch.from_numpy(faces[:-7]))
    full_builds, graphs = [], []
    build, contract = segment._build_chart_edges, segment._unique_chart_pairs
    monkeypatch.setattr(segment, "_build_chart_edges", lambda *args: full_builds.append(1) or build(*args))
    monkeypatch.setattr(segment, "_unique_chart_pairs", lambda *args: graphs.append(contract(*args)) or graphs[-1])
    charts = segment.cluster_charts_pec(mesh, max_cost=1.0, max_iters=max_iters, min_faces=1)
    assert full_builds == []
    assert 1 < charts.max() < len(mesh.faces) - 1
    # The last graph must equal one built from every face; chart ids are compacted in ascending order at the end.
    _, pairs = torch.unique(torch.stack(graphs[-1], dim=1), return_inverse=True)
    lengths = segment.face_edge_lengths(mesh.vertices.float(), mesh.faces.long())
    assert torch.equal(pairs, build(mesh.face_face.long(), charts, lengths)[0])
