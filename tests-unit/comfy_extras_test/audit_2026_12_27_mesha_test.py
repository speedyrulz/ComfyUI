import json
import struct
from pathlib import Path
from types import SimpleNamespace


import numpy as np
import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy_extras.nodes_gaussian_splat as splat  # noqa: E402
import comfy_extras.nodes_mesh_postprocess as pp  # noqa: E402
from comfy_api.latest import Types  # noqa: E402
from comfy_extras import nodes_sam3d_body  # noqa: E402
from comfy_extras.compositor_blend import linear_to_srgb  # noqa: E402
from comfy_extras.mesh3d.fileio import gltf_read  # noqa: E402
from comfy_extras.nodes_hunyuan3d import voxel_to_mesh_surfnet  # noqa: E402
from comfy_extras.nodes_save_3d import mesh_item_to_glb_bytes  # noqa: E402
from comfy_extras.sam3d_body.export.glb_openpose import build_glb_openpose  # noqa: E402
from comfy_extras.sam3d_body.export.glb_shared import bake_vertex_colors  # noqa: E402
from comfy_extras.sam3d_body.export.glb_skeletal import build_glb_skeletal  # noqa: E402
from comfy_extras.sam3d_body.utils import jet_colormap  # noqa: E402


@pytest.fixture(autouse=True)
def on_cpu(monkeypatch):
    cpu = torch.device("cpu")
    monkeypatch.setattr("comfy.model_management.get_torch_device", lambda: cpu)
    monkeypatch.setattr("comfy.model_management.intermediate_device", lambda: cpu)


def quad_grid(n, height=lambda x, y: 0 * x):
    """n x n quads over [-0.5, 0.5]^2 facing +Z, with glTF UVs: the image's top row is at +Y."""
    y, x = torch.meshgrid(torch.linspace(0, 1, n + 1), torch.linspace(0, 1, n + 1), indexing="ij")
    x, y = x.reshape(-1), y.reshape(-1)
    i = (torch.arange(n)[:, None] * (n + 1) + torch.arange(n)).reshape(-1)
    faces = torch.cat([torch.stack([i, i + 1, i + n + 2], 1), torch.stack([i, i + n + 2, i + n + 1], 1)])
    return torch.stack([x - 0.5, y - 0.5, height(x, y)], 1), faces, torch.stack([x, 1 - y], 1)


def textured_grid(batch=1):
    v, f, uv = quad_grid(2)
    return Types.MESH(v.repeat(batch, 1, 1), f.repeat(batch, 1, 1), uvs=uv.repeat(batch, 1, 1), texture=torch.rand(batch, 8, 8, 3))


@pytest.mark.parametrize("mode", ["solid", "normal"])
def test_render_mesh_does_not_depend_on_triangle_size(mode):
    v, f, _ = quad_grid(4, height=lambda x, y: 0.3 * x)
    colors = [pp.RenderMesh.execute(Types.MESH((v * s)[None], f[None]), mode, 64, 64, "#000000").result[0][:, 20:44, 20:44].reshape(-1, 3).median(0).values
              for s in (1.0, 1e-3)]
    torch.testing.assert_close(colors[1], colors[0], atol=1e-3, rtol=0)


def test_vertex_normals_of_tiny_triangles_have_unit_length():
    v, f, _ = quad_grid(4)
    torch.testing.assert_close(pp._compute_vertex_normals(v * 1e-3, f), torch.tensor([0.0, 0.0, 1.0]).expand_as(v))


@pytest.mark.parametrize("execute", [
    lambda m: pp.DecimateMesh.execute(m, 0, {"placement_mode": "midpoint"}),
    lambda m: pp.DecimateMesh.execute(m, 1000, {"placement_mode": "midpoint"}),
    lambda m: pp.FillHoles.execute(m, 0.0, 1e-5, 16, False),
    lambda m: pp.FillHoles.execute(m, 0.03, 1e-5, 16, False),
    lambda m: pp.WeldVertices.execute(m, 1e-5, 0.0),
])
def test_mesh_edit_that_changes_nothing_keeps_the_uvs(execute, monkeypatch):
    for node in (pp.DecimateMesh, pp.FillHoles, pp.WeldVertices):
        monkeypatch.setattr(node, "hidden", SimpleNamespace(unique_id=None), raising=False)
    mesh = textured_grid(batch=2)
    out = execute(mesh).result[0]
    assert torch.equal(out.vertices, mesh.vertices) and torch.equal(out.faces, mesh.faces)
    assert out.uvs is not None and torch.equal(out.uvs, mesh.uvs)


def test_mesh_edit_that_changes_one_item_drops_the_uvs():
    mesh = textured_grid(batch=2)
    mesh.vertices[1, 1] = mesh.vertices[1, 0]
    assert pp.WeldVertices.execute(mesh, 1e-5, 0.0).result[0].uvs is None


def test_unwrap_drops_the_texture_of_the_old_uvs(monkeypatch):
    monkeypatch.setattr(pp.UnwrapMesh, "hidden", SimpleNamespace(unique_id=None), raising=False)
    out = pp.UnwrapMesh.execute(textured_grid(), "adaptive", 64, 1, 0.0).result[0]
    assert out.uvs is not None and out.texture is None


def glb_json(glb):
    return json.loads(glb[20:20 + struct.unpack_from("<I", glb, 12)[0]])


@pytest.mark.parametrize("pbr", [{}, {"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}, {"baseColorFactor": [1.0, 0.0, 0.0, 1.0]}])
def test_base_color_of_a_loaded_material_survives_saving(pbr):
    v, f, _ = quad_grid(1)
    material = gltf_read.extract_material({"materials": [{"pbrMetallicRoughness": pbr}]}, [], None, 0, None)["material"]
    saved = glb_json(mesh_item_to_glb_bytes(Types.MESH(v[None], f[None], material=material), 0))
    assert saved["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] == pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])


def test_tangent_frame_follows_the_gltf_convention():
    # u to the right, v down, normal towards the viewer: the bitangent w * cross(N, T) has to point up the image
    v, f, uv = quad_grid(1)
    normals = torch.tensor([0.0, 0.0, 1.0]).expand_as(v)
    torch.testing.assert_close(pp._compute_vertex_tangents(v, f, uv, normals), torch.tensor([1.0, 0.0, 0.0, 1.0]).expand(4, 4))
    mirrored = pp._compute_vertex_tangents(v, f, uv * torch.tensor([-1.0, 1.0]) + torch.tensor([1.0, 0.0]), normals)
    torch.testing.assert_close(mirrored, torch.tensor([-1.0, 0.0, 0.0, -1.0]).expand(4, 4))


@pytest.mark.parametrize("axis, channel", [(0, 0), (1, 1)])
def test_baked_normal_map_points_right_and_up(axis, channel):
    v, f, uv = quad_grid(1)
    hv, hf, _ = quad_grid(8, height=lambda *xy: -0.3 * (xy[axis] - 0.5))  # leans towards +X or +Y
    image = pp.BakeNormalMapFromMesh.execute(Types.MESH(v[None], f[None], uvs=uv[None]), Types.MESH(hv[None], hf[None]), 32, 0.3, True).result[0]
    expected = [0.5, 0.5, 0.979]
    expected[channel] = 0.644
    torch.testing.assert_close(image[0, 16, 16], torch.tensor(expected), atol=2e-3, rtol=0)


def test_mesh_without_a_roughness_map_gives_a_rough_image():
    _, metallic, roughness, occlusion, _ = pp.MeshTextureToImage.execute(textured_grid()).result
    assert (metallic == 0).all() and (roughness == 1).all() and (occlusion == 1).all()


def signed_ball(n):
    """Positive inside; no value is exactly zero, so every surface edge has one well-defined crossing."""
    x = torch.linspace(-1, 1, n)
    return 0.71 - (x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2).sqrt()


def test_surface_net_does_not_loop_over_cells(monkeypatch):
    calls = []
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *a, **k: calls.append(1) or tensor(*a, **k))
    v, f = voxel_to_mesh_surfnet(signed_ball(12), threshold=0.0)
    assert len(f) > 500 and len(calls) < 50
    radius = (v - v.mean(0)).norm(dim=1)
    torch.testing.assert_close(radius, torch.full((len(v),), 0.71 * 11 / 12), atol=0.03, rtol=0)


def gyroid(n):
    z, y, x = torch.meshgrid(*[torch.linspace(-9, 9, n)] * 3, indexing="ij")
    return torch.sin(x) * torch.cos(y) + torch.sin(y) * torch.cos(z) + torch.sin(z) * torch.cos(x)


@pytest.mark.parametrize("voxels", [signed_ball(12), gyroid(24)], ids=["ball", "gyroid"])
def test_surface_net_is_closed_and_consistently_wound(voxels):
    v, f = voxel_to_mesh_surfnet(voxels, threshold=0.0)
    edges = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    directed = edges[:, 0] * len(v) + edges[:, 1]
    assert len(directed.unique()) == len(directed)  # no edge is walked twice in one direction
    assert torch.equal(directed.unique(), (edges[:, 1] * len(v) + edges[:, 0]).unique())  # and each has its opposite
    tri = v[f]
    assert (tri[:, 0] * torch.linalg.cross(tri[:, 1], tri[:, 2])).sum() > 0  # faces point outwards


def test_splat_ply_is_written_without_a_tuple_per_splat(monkeypatch):
    monkeypatch.setattr(splat, "tuple", None, raising=False)  # fails when called
    gen = torch.Generator().manual_seed(0)
    n, k = 5, 4
    xyz, scales, rot, op, sh = (torch.rand(*s, generator=gen) for s in ((n, 3), (n, 3), (n, 4), (n, 1), (n, k, 3)))
    header, body = splat._gaussian_ply_bytes(xyz, scales, rot, op, sh).split(b"end_header\n", 1)
    names = [line.split()[-1].decode() for line in header.splitlines() if line.startswith(b"property")]
    ply = np.frombuffer(body, dtype=[(name, "<f4") for name in names])
    assert len(ply) == n and len(names) == 17 + 3 * (k - 1)
    for name, want in {"y": xyz[:, 1], "nz": 0 * xyz[:, 0], "f_dc_2": sh[:, 0, 2], "f_rest_4": sh[:, 2, 1],
                       "opacity": torch.logit(op[:, 0]), "scale_0": scales[:, 0].log(), "rot_3": rot[:, 3]}.items():
        np.testing.assert_allclose(ply[name], want.numpy(), rtol=1e-4, atol=1e-5)


def pose_data(xs):
    keypoints = np.random.default_rng(0).normal(size=(70, 3)).astype(np.float32) * 0.3
    frames = []
    for x in xs:
        cam_t = np.array([x, 0.0, 4.0], np.float32)
        points = keypoints + cam_t
        frames.append([{"pred_keypoints_3d": keypoints, "pred_keypoints_2d": points[:, :2] * 100 / points[:, 2:] + 32,
                        "pred_cam_t": cam_t, "focal_length": np.float32(100)}])
    return {"frames": frames, "image_size": (64, 64), "faces": np.zeros((1, 3), int)}


def camera(x):
    return {"position": {"x": x, "y": 0.0, "z": 4.0}, "target": {"x": 0.0, "y": 0.0, "z": 0.0}, "fov": 35, "zoom": 1.0}


@pytest.mark.parametrize("xs, cameras, picks", [
    ([0.0], [0.0, 2.0, 4.0], [(0, 0), (0, 1), (0, 2)]),
    ([0.0, 0.5, 1.0], [0.0, 2.0], [(0, 0), (1, 1), (2, 1)]),
])
def test_body_render_takes_a_camera_list(xs, cameras, picks):
    def render(camera_info):
        return nodes_sam3d_body.SAM3DBody_Render.execute(pose_data(xs), camera_info=camera_info,
                                                         render_style={"render_style": "openpose_2d"}).result[0]
    single = [render(camera(x)) for x in cameras]
    images = render([camera(x) for x in cameras])
    assert not torch.equal(single[0], single[1])
    assert torch.equal(images, torch.stack([single[cam][frame] for frame, cam in picks]))


def displayed_colors(glb):
    """COLOR_0 of every primitive as a viewer shows it: glTF stores it linear, the screen is sRGB."""
    gltf, bin_chunk = gltf_read.parse_container(glb)
    buffers = gltf_read.load_buffers(gltf, bin_chunk, None)
    return [linear_to_srgb(gltf_read.read_accessor(gltf, buffers, p["attributes"]["COLOR_0"])[0])
            for mesh in gltf["meshes"] for p in mesh["primitives"]]


def test_openpose_glb_shows_the_palette_colors():
    shown = np.concatenate(displayed_colors(build_glb_openpose(pose_data([0.0]), shape="ellipsoid"))) * 255
    assert np.abs(shown - [0, 85, 255]).max(1).min() < 0.5


def test_skeletal_glb_shows_the_render_colors():
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)
    joints = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0]], np.float32)
    bind = np.concatenate([joints, np.tile(np.float32([0, 0, 0, 1, 1]), (3, 1))], 1)
    weights = np.zeros((4, 8), np.float32)
    weights[:, 0] = 1
    data = {"frames": [[{"pred_global_rots": np.stack([np.eye(3)] * 3), "pred_joint_coords": joints, "pred_cam_t": np.zeros(3)}]],
            "faces": faces, "image_size": (64, 64), "canonical_colors": {"positions": v},
            "_skeleton_override": {"parents": [-1, 0, 1], "bind_global_m": bind, "rest_verts_m": v, "faces": faces,
                                   "lbs_compact_joints": np.zeros((4, 8), np.uint16), "lbs_compact_weights": weights, "lbs_compact_max_inf": 1}}
    body, bones = displayed_colors(build_glb_skeletal(data, shader="rainbow", bone_vis="octahedrons", bone_vis_color="rainbow_y"))
    np.testing.assert_allclose(body, bake_vertex_colors(data["canonical_colors"], "rainbow", 0.0, 0.0, 0.0), atol=1e-4)
    np.testing.assert_allclose(bones, np.broadcast_to(jet_colormap(np.float32([1.0])), bones.shape), atol=1e-4)


def test_saved_gltf_does_not_need_the_files_beside_it(tmp_path):
    source, secret = tmp_path / "in" / "scene.gltf", tmp_path / "secret.bin"
    source.parent.mkdir()
    (source.parent / "my mesh.bin").write_bytes(b"geometry")
    (source.parent / "color.png").write_bytes(b"pixels")
    secret.write_bytes(b"secret")
    gltf = {"asset": {"version": "2.0"}, "buffers": [{"uri": "my%20mesh.bin", "byteLength": 8}, {"uri": "data:;base64,AAAA"}],
            "images": [{"uri": "color.png"}, {"uri": "../secret.bin"}, {"uri": str(secret)}, {"bufferView": 0}]}
    source.write_text(json.dumps(gltf))
    saved = json.loads(Path(Types.File3D(str(source)).save_to(str(tmp_path / "out" / "saved.gltf"))).read_bytes())
    assert [gltf_read._resolve_uri(b["uri"], None) for b in saved["buffers"]] == [b"geometry", b"\0\0\0"]
    assert saved["images"][0]["uri"] == "data:image/png;base64,cGl4ZWxz"
    assert saved["images"][1:] == gltf["images"][1:]


def test_saving_a_self_contained_gltf_copies_the_file(tmp_path):
    source = tmp_path / "scene.gltf"
    source.write_text('{ "asset": {"version": "2.0"} }')
    assert Path(Types.File3D(str(source)).save_to(str(tmp_path / "saved.gltf"))).read_bytes() == source.read_bytes()
