import os
import asyncio
import base64
import json
import time
import logging
import folder_paths
import glob
import comfy.utils
from aiohttp import web
from PIL import Image
from io import BytesIO
from folder_paths import map_legacy, filter_files_extensions, filter_files_content_types


def encode_webp(image) -> bytes:
    with Image.open(image) as img:
        img_bytes = BytesIO()
        img.save(img_bytes, format="WEBP")
        return img_bytes.getvalue()


class ModelFileManager:
    def __init__(self) -> None:
        self.cache: dict[tuple[str, frozenset[str]], tuple[list[dict], dict[str, float], float]] = {}

    def get_cache(self, key: tuple[str, frozenset[str]], default=None) -> tuple[list[dict], dict[str, float], float] | None:
        return self.cache.get(key, default)

    def set_cache(self, key: tuple[str, frozenset[str]], value: tuple[list[dict], dict[str, float], float]):
        self.cache[key] = value

    def clear_cache(self):
        self.cache.clear()

    def add_routes(self, routes):
        # NOTE: This is an experiment to replace `/models`
        @routes.get("/experiment/models")
        async def get_model_folders(request):
            model_types = list(folder_paths.folder_names_and_paths.keys())
            folder_black_list = ["configs", "custom_nodes"]
            output_folders: list[dict] = []
            for folder in model_types:
                if folder in folder_black_list:
                    continue
                output_folders.append({
                    "name": folder,
                    "folders": folder_paths.get_folder_paths(folder),
                    "extensions": sorted(folder_paths.folder_names_and_paths[folder][1]),
                })
            return web.json_response(output_folders)

        # NOTE: This is an experiment to replace `/models/{folder}`
        @routes.get("/experiment/models/{folder}")
        async def get_all_models(request):
            folder = request.match_info.get("folder", None)
            if folder not in folder_paths.folder_names_and_paths:
                return web.Response(status=404)
            files = self.get_model_file_list(folder)
            return web.json_response(files)

        @routes.get("/experiment/models/preview/{folder}/{path_index}/{filename:.*}")
        async def get_model_preview(request):
            folder_name = request.match_info.get("folder", None)
            filename = request.match_info.get("filename", None)

            if folder_name not in folder_paths.folder_names_and_paths:
                return web.Response(status=404)

            # The "{filename:.*}" capture also matches the empty string, which
            # would resolve to the folder itself; reject it explicitly.
            if not filename:
                return web.Response(status=400)

            try:
                path_index = int(request.match_info.get("path_index", None))
            except (TypeError, ValueError):
                return web.Response(status=400)

            folders = folder_paths.folder_names_and_paths[folder_name]
            if path_index < 0 or path_index >= len(folders[0]):
                return web.Response(status=404)
            folder = folders[0][path_index]
            full_filename = os.path.normpath(os.path.join(folder, filename))

            # Prevent path traversal: the requested file must stay within the
            # configured model folder. `filename` is an unrestricted ".*" capture,
            # so values like "../../../../etc/passwd" would otherwise escape it.
            if not folder_paths.is_within_directory(folder, full_filename):
                return web.Response(status=403)

            previews = self.get_model_previews(full_filename)
            default_preview = previews[0] if len(previews) > 0 else None
            if default_preview is None or (isinstance(default_preview, str) and not os.path.isfile(default_preview)):
                return web.Response(status=404)

            # The preview is selected by a glob inside get_model_previews, so a
            # companion file (e.g. "model.preview.png") could itself be a symlink
            # resolving outside the model folder. Re-validate the file actually
            # opened: is_within_directory realpaths it, catching symlink escape.
            if isinstance(default_preview, str) and not folder_paths.is_within_directory(folder, default_preview):
                return web.Response(status=403)

            try:
                # WEBP encoding takes 0.1-1 s for a typical preview: keep it off the event loop.
                webp = await asyncio.to_thread(encode_webp, default_preview)
            except Exception:
                return web.Response(status=404)
            return web.Response(body=webp, content_type="image/webp")

    def get_model_file_list(self, folder_name: str):
        folder_name = map_legacy(folder_name)
        folders = folder_paths.folder_names_and_paths[folder_name]
        # A type can register extensions of its own, like .gguf.
        extensions = frozenset(folder_paths.supported_pt_extensions | set(folders[1]))
        output_list: list[dict] = []

        for index, folder in enumerate(folders[0]):
            if not os.path.isdir(folder):
                continue
            out = self.cache_model_file_list_(folder, extensions)
            if out is None:
                out = self.recursive_search_models_(folder, index, extensions)
                self.set_cache((folder, extensions), out)
            output_list.extend({**f, "pathIndex": index} for f in out[0])

        return output_list

    def cache_model_file_list_(self, folder: str, extensions=frozenset(folder_paths.supported_pt_extensions)):
        model_file_list_cache = self.get_cache((folder, extensions))

        if model_file_list_cache is None:
            return None
        if not os.path.isdir(folder):
            return None
        for x in model_file_list_cache[1]:
            time_modified = model_file_list_cache[1][x]
            if not os.path.isdir(x) or os.path.getmtime(x) != time_modified:
                return None

        return model_file_list_cache

    def recursive_search_models_(self, directory: str, pathIndex: int, extensions=folder_paths.supported_pt_extensions) -> tuple[list[str], dict[str, float], float]:
        if not os.path.isdir(directory):
            return [], {}, time.perf_counter()

        excluded_dir_names = [".git"]
        # TODO use settings
        include_hidden_files = False

        result: list[str] = []
        dirs: dict[str, float] = {directory: os.path.getmtime(directory)}

        for dirpath, subdirs, filenames in os.walk(directory, followlinks=True, topdown=True):
            subdirs[:] = [d for d in subdirs if d not in excluded_dir_names]
            if not include_hidden_files:
                subdirs[:] = [d for d in subdirs if not d.startswith(".")]
                filenames = [f for f in filenames if not f.startswith(".")]

            filenames = filter_files_extensions(filenames, extensions)

            for file_name in filenames:
                try:
                    full_path = os.path.join(dirpath, file_name)
                    relative_path = os.path.relpath(full_path, directory)

                    # Get file metadata
                    file_info = {
                        "name": relative_path,
                        "pathIndex": pathIndex,
                        "modified": os.path.getmtime(full_path),  # Add modification time
                        "created": os.path.getctime(full_path),   # Add creation time
                        "size": os.path.getsize(full_path)        # Add file size
                    }
                    result.append(file_info)

                except Exception as e:
                    logging.warning(f"Warning: Unable to access {file_name}. Error: {e}. Skipping this file.")
                    continue

            for d in subdirs:
                path: str = os.path.join(dirpath, d)
                try:
                    dirs[path] = os.path.getmtime(path)
                except FileNotFoundError:
                    logging.warning(f"Warning: Unable to access {path}. Skipping this path.")
                    continue

        return result, dirs, time.perf_counter()

    def get_model_previews(self, filepath: str) -> list[str | BytesIO]:
        dirname = os.path.dirname(filepath)

        if not os.path.exists(dirname):
            return []

        basename = os.path.splitext(filepath)[0]
        match_files = glob.glob(f"{glob.escape(basename)}.*", recursive=False)
        image_files = filter_files_content_types(match_files, "image")
        safetensors_file = next(filter(lambda x: x == f"{basename}.safetensors", match_files), None)
        safetensors_metadata = {}

        result: list[str | BytesIO] = []

        for filename in image_files:
            _basename = os.path.splitext(filename)[0]
            if _basename == basename:
                result.append(filename)
            if _basename == f"{basename}.preview":
                result.append(filename)

        if safetensors_file:
            safetensors_filepath = os.path.join(dirname, safetensors_file)
            try:
                header = comfy.utils.safetensors_header(safetensors_filepath, max_size=8*1024*1024)
                if header:
                    safetensors_metadata = json.loads(header)
                safetensors_images = safetensors_metadata.get("__metadata__", {}).get("ssmd_cover_images", None)
                if safetensors_images:
                    safetensors_images = json.loads(safetensors_images)
                    for image in safetensors_images:
                        result.append(BytesIO(base64.b64decode(image)))
            except Exception as e:  # an incomplete download, or a malformed list of covers
                logging.warning(f"Could not read the cover images of {safetensors_filepath}: {e}")

        return result

    def __exit__(self, exc_type, exc_value, traceback):
        self.clear_cache()
