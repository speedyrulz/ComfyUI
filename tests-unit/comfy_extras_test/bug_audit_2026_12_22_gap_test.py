import asyncio
import importlib.util
import io
import json
import math
import zipfile
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import numpy as np
import pytest
import torch
from PIL import Image
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management
import comfy.ops
import comfy.utils
import comfy_api.latest
import folder_paths
import nodes
from app import chat, frontend_management
from app.frontend_management import FrontendManager
from app.model_state import state_path
from comfy.ldm.modules.diffusionmodules.mmdit import ContextProcessor
from comfy_api.latest import ComfyAPI, Types
from comfy_api_nodes import nodes_pixverse
from comfy_api_nodes.util import svg_layering
from comfy_extras import nodes_audio, nodes_mesh_postprocess, nodes_sam3d_body
from comfy_extras.frame_interpolation_models.film_net import FILMNet
from comfy_extras.mesh3d.fileio.mesh_file_read import load_obj, load_stl
from comfy_extras.mesh3d.postprocess import remesh
from comfy_extras.nodes_frame_interpolation import FrameInterpolate
from comfy_extras.nodes_math import MathExpressionNode
from comfy_extras.sam3d_body.export.bvh import build_bvh
from comfy_extras.sam3d_body.face_expression import fill_detection_gaps
from comfy_extras.sam3d_body.utils import apply_camera_override


BLUEPRINTS = Path(__file__).parents[2] / "blueprints"


def _subgraph(blueprint, name):
    definitions = json.loads((BLUEPRINTS / blueprint).read_text(encoding="utf-8"))["definitions"]["subgraphs"]
    graph = next(s for s in definitions if s["name"] == name)
    return graph, {n["id"]: n for n in graph["nodes"]}, {link["id"]: link for link in graph["links"]}


def _node_input(node, name):
    return next(i for i in node["inputs"] if i["name"] == name)


def _mislinked_inputs(graph, links):
    """Links from the subgraph's inputs that the input they start at does not list."""
    return [i for i, link in links.items() if link["origin_id"] == -10 and i not in graph["inputs"][link["origin_slot"]]["linkIds"]]


def test_gapa1_depth_to_video_audio_vae_uses_the_checkpoint():
    graph, nodes_by_id, links = _subgraph("Depth to Video (ltx 2.0).json", "Depth to Video (LTX 2.0)")
    loader = next(n for n in nodes_by_id.values() if n["type"] == "LTXVAudioVAELoader")
    link = links[_node_input(loader, "ckpt_name")["link"]]
    assert graph["inputs"][link["origin_slot"]]["name"] == "ckpt_name"
    assert _mislinked_inputs(graph, links) == []


def test_gapa2_pose_to_video_conditions_the_first_frame_for_every_seed():
    graph, nodes_by_id, links = _subgraph("Pose to Video (LTX 2.0).json", "Pose to Video (LTX 2.0)")
    inplace = [n for n in nodes_by_id.values() if n["type"] == "LTXVImgToVideoInplace"]
    assert [(_node_input(n, "bypass")["link"], n["widgets_values"][1]) for n in inplace] == [(None, False)] * 2
    assert _mislinked_inputs(graph, links) == []


@pytest.mark.parametrize("start, duration, fps", [(0, 5, 24.0), (12, 2, 24.0), (1, 1, 8.0)])
def test_gapa3_void_inpaint_start_is_a_frame_index(start, duration, fps):
    graph, nodes_by_id, links = _subgraph("Video Inpaint (VOID).json", "Video Inpaint (VOID)")

    def value(link_id):
        link = links[link_id]
        if link["origin_id"] == -10:
            return {"start_frame_index": start, "duration_seconds": duration}[graph["inputs"][link["origin_slot"]]["name"]]
        node = nodes_by_id[link["origin_id"]]
        if node["type"] == "PrimitiveInt":
            return value(node["inputs"][0]["link"])
        if node["type"] == "GetVideoComponents":
            return [None, None, fps][link["origin_slot"]]
        assert node["type"] == "ComfyMathExpression"
        values = {i["label"]: value(i["link"]) for i in node["inputs"] if i["name"].startswith("values.") and i["link"] is not None}
        return MathExpressionNode.execute(node["widgets_values"][0], values).args[link["origin_slot"]]

    def inputs(node_type, *names):
        node = next(n for n in nodes_by_id.values() if n["type"] == node_type)
        return [value(_node_input(node, name)["link"]) for name in names]

    assert inputs("ImageFromBatch", "batch_index", "length") == [start, int(duration * fps)]
    assert inputs("TrimAudioDuration", "start_index", "duration") == [start / fps, duration]


def test_gapa4_merge_videos_plays_the_second_audio_after_the_first():
    graph, nodes_by_id, links = _subgraph("Merge Videos.json", "Merge Videos")
    labels = [i.get("label") for i in graph["inputs"]]
    clips = {"base_video": torch.full((1, 2, 2000), 0.1), "second_video": torch.full((1, 2, 1000), 0.4)}
    join = next(n for n in nodes_by_id.values() if n["type"].startswith("Audio"))

    def audio(name):
        components = nodes_by_id[links[_node_input(join, name)["link"]]["origin_id"]]
        clip = labels[links[_node_input(components, "video")["link"]]["origin_slot"]]
        return {"waveform": clips[clip], "sample_rate": 1000}

    out = getattr(nodes_audio, join["type"]).execute(audio("audio1"), audio("audio2"), *join["widgets_values"]).args[0]
    assert torch.equal(out["waveform"], torch.cat([clips["base_video"], clips["second_video"]], dim=2))


@pytest.mark.parametrize("negative_prompt, sent", [("blurry", "blurry"), ("", None)])
def test_gapa5_pixverse_transition_sends_the_negative_prompt(monkeypatch, negative_prompt, sent):
    requests = []

    async def upload(cls, image):
        return 7

    async def sync_op(cls, endpoint, response_model, data):
        requests.append(data)
        return nodes_pixverse.PixverseVideoResponse(ErrCode=1, ErrMsg="stop here", Resp=None)

    monkeypatch.setattr(nodes_pixverse, "upload_image_to_pixverse", upload)
    monkeypatch.setattr(nodes_pixverse, "sync_op", sync_op)
    frame = torch.zeros(1, 4, 4, 3)
    with pytest.raises(Exception, match="stop here"):
        asyncio.run(nodes_pixverse.PixverseTransitionVideoNode.execute(frame, frame, "a cat", "540p", 5, "normal", 1, negative_prompt))
    assert requests[0].model_dump()["negative_prompt"] == sent


def test_gapa6_multigpu_benchmark_stops_when_the_server_goes_away():
    path = Path(__file__).parents[2] / "script_examples" / "multigpu_benchmark.py"
    spec = importlib.util.spec_from_file_location("multigpu_benchmark", path)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)

    async def run():
        queued = asyncio.Event()

        async def ws(request):
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            await queued.wait()
            await socket.close()
            return socket

        async def prompt(request):
            queued.set()
            return web.json_response({"prompt_id": "p"})

        async def system_stats(request):
            return web.json_response({"devices": []})

        app = web.Application()
        app.add_routes([web.get("/ws", ws), web.post("/prompt", prompt), web.get("/system_stats", system_stats)])
        async with TestServer(app) as test_server, aiohttp.ClientSession() as session:
            server = benchmark.Server(session, f"{test_server.host}:{test_server.port}")
            await server.connect()

            # caught inside the task: a SystemExit that leaves one stops the event loop
            async def lost():
                with pytest.raises(SystemExit, match="server connection lost"):
                    await server.run({"1": {"class_type": "X", "inputs": {}}})

            await asyncio.wait_for(lost(), 10)

    asyncio.run(run())


@pytest.mark.parametrize("preview, expected", [
    (torch.tensor([1.0, 0.0, 0.0, 0.5]).expand(1, 8, 8, 4), ("JPEG", "RGB")),
    (Image.new("RGBA", (8, 8), (255, 0, 0, 128)), ("JPEG", "RGB")),
    (torch.tensor([1.0, 0.0, 0.0]).expand(1, 8, 8, 3), ("JPEG", "RGB")),
], ids=["rgba tensor", "rgba pil", "rgb tensor"])
def test_gapa7_progress_preview_with_alpha_can_be_sent(monkeypatch, preview, expected):
    sent = []
    state = SimpleNamespace(update_progress=lambda node_id, value, max_value, image: sent.append(image))
    monkeypatch.setattr(comfy_api.latest, "get_progress_state", lambda: state)
    asyncio.run(ComfyAPI().execution.set_progress(1, 2, node_id="1", preview_image=preview))
    image_format, image, _ = sent[0]
    assert (image_format, image.mode) == expected
    assert image.getpixel((0, 0)) == (255, 0, 0)
    image.save(io.BytesIO(), format=image_format)


def test_gapa7_progress_preview_keeps_alpha_in_a_png(monkeypatch):
    sent = []
    state = SimpleNamespace(update_progress=lambda node_id, value, max_value, image: sent.append(image))
    monkeypatch.setattr(comfy_api.latest, "get_progress_state", lambda: state)
    buffer = io.BytesIO()
    Image.new("RGBA", (8, 8), (255, 0, 0, 128)).save(buffer, format="PNG")
    asyncio.run(ComfyAPI().execution.set_progress(1, 2, node_id="1", preview_image=Image.open(buffer)))
    assert (sent[0][0], sent[0][1].mode) == ("PNG", "RGBA")


@pytest.mark.parametrize("color, expected", [
    ("rgb(10 20 30)", (10, 20, 30)),
    ("rgb(10 20 30 / 50%)", (10, 20, 30)),
    ("rgba(10, 20, 30, 0.5)", (10, 20, 30)),
    ("rgb(0%, 20%, 40%)", (0, 51, 102)),
])
def test_gapa8_svg_color_channels(color, expected):
    assert svg_layering.parse_color(color) == expected


def test_gapa11_text_to_video_needs_no_input_file():
    definitions = json.loads((BLUEPRINTS / "Text to Video (LTX-2.3).json").read_text(encoding="utf-8"))["definitions"]["subgraphs"]
    all_nodes = [n for graph in definitions for n in graph["nodes"]]
    assert "LoadImage" not in [n["type"] for n in all_nodes]
    placeholder = next(n for n in all_nodes if n["id"] == 322)
    image = nodes.NODE_CLASS_MAPPINGS[placeholder["type"]]().generate(*placeholder["widgets_values"])[0]
    assert image.shape == (1, 512, 512, 3)


def _open_edges(faces):
    edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).sort(dim=1).values
    return int((edges.unique(dim=0, return_counts=True)[1] == 1).sum())


@pytest.mark.parametrize("band", [0.5, 1.0])
@pytest.mark.parametrize("sign_mode", [{"sign_mode": "udf"}, {"sign_mode": "sdf"}, {"sign_mode": "sdf", "manifold": True}])
def test_gapb1_remesh_keeps_a_face_on_the_centre_plane(monkeypatch, sign_mode, band):
    monkeypatch.setattr(nodes_mesh_postprocess.RemeshMesh, "hidden", SimpleNamespace(unique_id=None))
    lo, hi = torch.tensor([-0.5, -0.4, -0.4]), torch.tensor([0.5, 0.4, 0.0])
    corners = torch.tensor([[(i >> k) & 1 for k in range(3)] for i in range(8)])
    faces = torch.tensor([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                          [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    box = Types.MESH(torch.where(corners == 1, hi, lo)[None], faces[None])
    out = nodes_mesh_postprocess.RemeshMesh.execute(box, 32, sign_mode, band, 0.0, False, 0, 0.01, 20_000_000).args[0]
    assert out.faces.shape[1] > 0
    assert _open_edges(out.faces[0].long()) == 0
    # udf offsets the surface by one cell
    assert abs(float(out.vertices[0, :, 2].max())) < 1.2 * 35 / 32 / 32


@pytest.mark.parametrize("ooms", [1, 2])
def test_gapb2_film_recovers_from_out_of_memory(monkeypatch, ooms):
    generator = torch.Generator().manual_seed(0)
    net = FILMNet(filters=4, flow_filters=(8, 8, 8, 8)).eval()
    for p in net.parameters():
        p.data.normal_(std=0.02, generator=generator)
    model = SimpleNamespace(load_device=torch.device("cpu"), model=net, model_dtype=lambda: torch.float32)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    images = torch.rand(2, 64, 64, 3, generator=generator)
    with torch.no_grad():
        expected = FrameInterpolate.execute(model, images, 4).args[0]
        real, batches = net.forward_multi_timestep, []

        def forward(img0, img1, timesteps, cache=None):
            batches.append(len(timesteps))
            if len(batches) <= ooms:
                raise comfy.model_management.OOM_EXCEPTION("simulated")
            return real(img0, img1, timesteps, cache=cache)

        monkeypatch.setattr(net, "forward_multi_timestep", forward)
        out = FrameInterpolate.execute(model, images, 4).args[0]
    assert batches == {1: [3, 3], 2: [3, 3, 1, 1, 1]}[ooms]
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("resolution", [33, 75, 64])
def test_gapb3_remesh_band_starts_from_a_small_grid(monkeypatch, resolution):
    triangle = torch.tensor([[[-0.4, -0.3, -0.35], [0.45, -0.2, 0.1], [0.05, 0.42, 0.44]]])
    eps, sizes = 1.0 / resolution, []
    query = remesh._DistanceTree.__call__

    def counted(self, points, k=8):
        sizes.append(points.shape[0])
        return query(self, points, k)

    monkeypatch.setattr(remesh._DistanceTree, "__call__", counted)
    coords, tree = remesh._build_narrow_band_voxels(triangle, torch.zeros(3), 1.0, resolution, eps)
    assert max(sizes[0], 32 ** 3) == 32 ** 3
    assert len(sizes) == remesh._coarse_levels(resolution) + 1

    # the voxels the distance bound selects on the full grid
    axis = torch.arange(resolution)
    grid = torch.cartesian_prod(axis, axis, axis)
    grid = torch.cat([part[query(tree, (part + 0.5) / resolution - 0.5)[0] < 0.87 / resolution + eps] for part in grid.split(1 << 16)])
    assert sorted(coords.tolist()) == sorted(grid.tolist())


@pytest.mark.parametrize("resolution", [32, 33, 512, 513, 1001, 2046, 2048])
def test_gapb3_remesh_coarsest_level_has_at_most_32_cells(resolution):
    level = remesh._coarse_levels(resolution)
    assert 16 <= math.ceil(resolution / 2 ** level) <= 32


def test_gapb4_bvh_holds_the_pose_while_the_person_is_gone():
    joints = 3
    bind = np.zeros((joints, 8), np.float32)
    bind[:, 1], bind[:, 6:] = np.arange(joints), 1.0
    rig = {
        "parents": np.array([-1, 0, 1], np.int32), "bind_global_m": bind, "rest_verts_m": bind[:, :3], "faces": np.array([[0, 1, 2]]),
        "lbs_compact_joints": np.zeros((joints, 8), np.uint16), "lbs_compact_weights": np.eye(8, dtype=np.float32)[np.zeros(joints, int)],
        "lbs_compact_max_inf": 1,
    }

    def person(t):
        return {"pred_global_rots": np.tile(np.eye(3, dtype=np.float32), (joints, 1, 1)), "pred_joint_coords": bind[:, :3],
                "pred_cam_t": np.array([t, 0, 5], np.float32)}

    frames = [[person(t)] if t in (1, 2, 5) else [] for t in range(7)]
    pose_data = {"frames": frames, "faces": rig["faces"], "_skeleton_override": rig, "image_size": (64, 64)}
    lines = build_bvh(pose_data, fps=10.0, units="m", camera_translation="absolute").decode().splitlines()
    motion = lines.index("MOTION")
    assert lines[motion + 1:motion + 3] == ["Frames: 7", "Frame Time: 0.100000"]
    assert [float(line.split()[0]) for line in lines[motion + 3:]] == [1, 1, 2, 2, 2, 5, 5]


def test_gapb5_camera_applies_when_the_first_frame_is_empty():
    person = {"pred_cam_t": np.array([0, 1, 5], np.float32), "pred_vertices": np.eye(3, dtype=np.float32),
              "pred_keypoints_3d": np.zeros((70, 3), np.float32), "pred_keypoints_2d": np.zeros((70, 2), np.float32),
              "focal_length": np.float32(500), "bbox": np.array([0, 0, 9, 9])}
    camera = {"position": {"x": 3, "y": 1, "z": 3}, "target": {"x": 0, "y": 0, "z": 0}, "zoom": 1, "fov": 50}

    def apply(frames):
        return apply_camera_override({"frames": frames, "faces": np.zeros((1, 3), int)}, camera, 64, 64)["frames"]

    late = apply([[], [dict(person)]])
    expected = apply([[dict(person)]])[0][0]
    assert late[0] == []
    assert not np.allclose(expected["pred_cam_t"], person["pred_cam_t"])
    np.testing.assert_allclose(late[1][0]["pred_cam_t"], expected["pred_cam_t"])


def test_gapb6_sam3d_body_drops_the_alpha_channel(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "load_model_gpu", lambda model: None)
    image = torch.tensor([1.0, 0.0, 1.0, 0.0]).expand(1, 64, 48, 4)
    seen = []

    def detect_batch(images, num_faces=1):
        seen.extend(images)
        return [[] for _ in images]

    model = SimpleNamespace(model=SimpleNamespace(face_landmarker=SimpleNamespace(detect_batch=detect_batch)))
    pose = {"frames": [[{"bbox": np.array([0, 0, 48, 64.0]), "pred_keypoints_2d": np.zeros((70, 2), np.float32)}]], "faces": None, "image_size": (64, 48)}
    nodes_sam3d_body.SAM3DBody_FaceExpression.execute(model, pose, image)
    assert seen and all(crop.shape[-1] == 3 and (crop == [255, 0, 255]).all() for crop in seen)


def test_gapb6_sam3d_body_predict_drops_the_alpha_channel(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(nodes_sam3d_body, "compute_canonical_colors", lambda model: None)
    monkeypatch.setattr(nodes_sam3d_body, "compute_hand_vert_mask", lambda model: None)

    seen = []

    def run_batched_frames(model, frames, *args, **kwargs):
        seen.extend(frames)
        return [[] for _ in frames]

    monkeypatch.setattr(nodes_sam3d_body, "run_batched_frames", run_batched_frames)
    inner = SimpleNamespace(image_size=(512, 512), memory_used_forward=lambda *args: 0, head_pose=SimpleNamespace(faces_np=lambda: None))
    image = torch.tensor([1.0, 0.0, 1.0, 0.0]).expand(2, 64, 48, 4)
    nodes_sam3d_body.SAM3DBody_Predict.execute(SimpleNamespace(model=inner), image)
    assert [tuple(frame.shape) for frame in seen] == [(64, 48, 3)] * 2
    assert all((frame == torch.tensor([255, 0, 255])).all() for frame in seen)


@pytest.mark.parametrize("method", ["interpolate", "hold"])
def test_gapb7_face_gaps_at_the_clip_ends_are_filled(method):
    a, b = {"jawOpen": 0.8}, {"jawOpen": 0.2}
    assert fill_detection_gaps([None, None, a, b, None], method, 2) == [a, a, a, b, b]
    assert fill_detection_gaps([None, None, None, a, b, None, None, None], method, 2) == [None, a, a, a, b, b, b, None]


def test_gapb9_obj_comments_after_the_data():
    plain = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nf 1/1/1 2/1/1 3/1/1\n"
    commented = b"v 0 0 0 # the first of all vertices\nv 1 0 0#b\nv 0 1 0\nvt 0 0 # uv\nvn 0 0 1 # up\nf 1/1/1 2/1/1 3/1/1 # note\n"
    expected, mesh = load_obj(plain), load_obj(commented)
    assert mesh["colors"] is None
    for key in ("positions", "faces", "uvs", "normals"):
        np.testing.assert_array_equal(mesh[key], expected[key])


def test_gapb10_ascii_stl_with_uppercase_keywords():
    stl = b"solid part\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1e0 0\nendloop\nendfacet\nendsolid part\n"
    mesh = load_stl(stl.upper())
    np.testing.assert_array_equal(mesh["positions"], [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(mesh["normals"], [[0, 0, 1]] * 3)


def test_gapb10_binary_stl_with_a_solid_header_and_trailing_bytes():
    facet = np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0], "<f4").tobytes() + bytes(2)
    mesh = load_stl(b"SolidWorks part".ljust(80) + (1).to_bytes(4, "little") + facet + b"\r\n")
    np.testing.assert_array_equal(mesh["positions"], [[0, 0, 0], [1, 0, 0], [0, 1, 0]])


def test_gapc3_noise_mask_on_a_1d_latent():
    latent = {"samples": torch.zeros(2, 4, 8)}
    ramp = torch.arange(8.0)
    mask = nodes.SetLatentNoiseMask().set_mask(latent, ramp.reshape(1, 1, 8))[0]["noise_mask"]
    assert torch.equal(comfy.utils.reshape_mask(mask, (2, 4, 8)), ramp.expand(2, 4, 8))
    half = torch.zeros(1, 64, 64)
    half[:, :, 32:] = 1
    mask = nodes.SetLatentNoiseMask().set_mask(latent, half)[0]["noise_mask"]
    assert torch.equal(comfy.utils.reshape_mask(mask, (2, 4, 8)), torch.tensor([0.0] * 4 + [1.0] * 4).expand(2, 4, 8))


def test_gapc4_interrupted_frontend_extraction_is_retried(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("assets/a.js", "code")
        z.writestr("index.html", "<html>")
    release = {"tag_name": "v1.2.3", "assets": [{"name": "dist.zip", "url": "http://localhost/dist.zip"}]}
    response = SimpleNamespace(status_code=200, json=lambda: release, raise_for_status=lambda: None, content=archive.getvalue())
    monkeypatch.setattr(frontend_management.requests, "get", lambda url, **kwargs: response)
    monkeypatch.setattr(FrontendManager, "CUSTOM_FRONTENDS_ROOT", str(tmp_path))
    version = "Comfy-Org/ComfyUI_frontend@v1.2.3"

    extract = zipfile.ZipFile._extract_member

    def full_disk(self, member, *args, **kwargs):
        if "index.html" in str(member):
            raise OSError(28, "No space left on device")
        return extract(self, member, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(zipfile.ZipFile, "_extract_member", full_disk)
        with pytest.raises(OSError, match="No space left"):
            FrontendManager.init_frontend_unsafe(version)

    root = Path(FrontendManager.init_frontend_unsafe(version))
    assert root == tmp_path / "Comfy-Org_ComfyUI_frontend" / "1.2.3"
    assert (root / "index.html").read_text() == "<html>"
    assert (root / "assets" / "a.js").read_text() == "code"
    assert [p.name for p in root.parent.iterdir()] == ["1.2.3"]


def test_gapc5_sd3_context_processor_leaves_the_conditioning_alone():
    generator = torch.Generator().manual_seed(0)
    processor = ContextProcessor(64, 2, dtype=torch.float32, operations=comfy.ops.disable_weight_init)
    for p in processor.parameters():
        p.data.normal_(std=0.05, generator=generator)
    context = torch.randn(1, 7, 64, generator=generator)
    before = context.clone()
    with torch.no_grad():
        first = processor(context)
        assert torch.equal(context, before)
        assert torch.equal(processor(context), first)


@pytest.mark.parametrize("content", [b"", b"not a safetensors file at all"], ids=["empty", "garbage"])
def test_gapc6_chat_history_of_a_corrupt_state_file_is_a_json_400(tmp_path, monkeypatch, content):
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    path = Path(state_path("broken"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)

    async def get_history():
        routes = web.RouteTableDef()
        chat.add_routes(routes)
        app = web.Application()
        app.add_routes(routes)
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/chat/history", params={"filename": "broken"})
            return response.status, await response.json()

    status, body = asyncio.run(get_history())
    assert status == 400
    assert "Not a model state file: broken" in str(body)
