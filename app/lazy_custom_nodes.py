"""Import slow custom node packs when they are first used instead of at startup (--lazy-custom-nodes).

A record of what each pack registered at its last import lets its nodes show in the UI before it is imported.
Packs that patch ComfyUI or otherwise have to run at startup are detected and always loaded.
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import hashlib
import inspect
import json
import logging
import operator
import os
import sys
import threading
import time
from types import ModuleType

import safetensors.torch
import torch
from aiohttp import web

import comfy.model_management
import comfyui_version
import folder_paths
import hook_breaker_ac10a0
import nodes
from app import governance
from comfy.cli_args import args

SLOW_SECONDS = 0.5
CACHE_FORMAT = 2
IMPORT_FAILED = "failed to import"
FINGERPRINT_EXTENSIONS = (".py", ".pyd", ".so", ".toml", ".json", ".yaml", ".yml", ".ini", ".cfg")
FINGERPRINT_SKIPPED_DIRS = {".git", "__pycache__", "node_modules"}

COMFYUI_ROOT = os.path.normcase(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))) + os.sep
PATCHABLE_DIRS = {"comfy", "comfy_extras", "comfy_api", "comfy_api_nodes", "comfy_execution", "app", "api_server", "utils", "middleware"}
PATCHABLE_LIBRARIES = {
    "torch": torch,
    "torch.nn.functional": torch.nn.functional,
    **{f"torch.nn.{name}": value for name, value in vars(torch.nn).items() if isinstance(value, type)},
    "torch.Tensor": torch.Tensor,
    "safetensors.torch": safetensors.torch,
}
# State that changes during normal use, so a change to it does not mean a pack patched ComfyUI
NORMAL_CHANGES = {
    "nodes": {"NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "EXTENSION_WEB_DIRS", "LOADED_MODULE_DIRS"},
    "folder_paths": {"folder_names_and_paths", "filename_list_cache", "extension_mimetypes_cache"},
    "comfy.model_management": {
        "current_loaded_models", "interrupt_processing", "EPHEMERAL_MODELS", "DIRTY_MMAPS", "PINNED_MEMORY", "TOTAL_PINNED_MEMORY",
        "STREAMS", "DATA_STREAMS", "stream_counters", "STREAM_CAST_BUFFERS", "LARGEST_CASTED_WEIGHT", "STREAM_AIMDO_CAST_BUFFERS",
        "LARGEST_AIMDO_CASTED_WEIGHT", "PENDING_VBAR_CASTS", "LORA_COMPUTE_DTYPES",
    },
    "comfy_api.internal.singleton.SingletonMetaclass": {"_instances"},
}
UNSCANNED_MODULES = {__name__, "app.governance"}


@functools.cache
def is_patchable_file(file):
    file = os.path.normcase(os.path.realpath(file))
    if not file.startswith(COMFYUI_ROOT):
        return False
    parts = file[len(COMFYUI_ROOT):].split(os.sep)
    return len(parts) == 1 or parts[0] in PATCHABLE_DIRS


def snapshot_attributes():
    """Attributes of ComfyUI's modules and classes and of the libraries packs like to patch."""
    targets = dict(PATCHABLE_LIBRARIES)
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if name in UNSCANNED_MODULES or not isinstance(file, str) or not os.path.isabs(file) or not is_patchable_file(file):
            continue
        targets[name] = module
        classes = [value for value in vars(module).values() if isinstance(value, type) and value.__module__ == name]
        while classes:
            cls = classes.pop()
            label = f"{name}.{cls.__qualname__}"
            if label not in targets:
                targets[label] = cls
                classes += [value for value in vars(cls).values() if isinstance(value, type) and value.__module__ == name]

    # other modules hold the same registries and caches under their own names
    normal_ids = {id(getattr(targets[label], key, None)) for label, keys in NORMAL_CHANGES.items() if label in targets for key in keys}

    saved = []
    for label, target in targets.items():
        attributes = dict(vars(target))
        # SCHEMA is rebuilt by every GET_SCHEMA call on a V3 node
        for key in (*NORMAL_CHANGES.get(label, ()), "SCHEMA"):
            attributes.pop(key, None)
        # a plain comprehension first: there are over 100,000 attributes and few of them are containers
        for key, value in [item for item in attributes.items() if isinstance(item[1], (dict, list, set))]:
            if id(value) in normal_ids:
                del attributes[key]
            elif isinstance(value, dict):
                attributes[key] = dict.copy(value)
            elif isinstance(value, list):
                attributes[key] = list.copy(value)
            elif isinstance(value, set):
                attributes[key] = set.copy(value)
        saved.append((label, target, attributes))
    return saved


def is_changed(old, new):
    if old is new or isinstance(old, ModuleType):
        return False
    if isinstance(old, dict):
        return not (isinstance(new, dict) and old.keys() == new.keys() and all(dict.get(new, k) is v for k, v in old.items()))
    if isinstance(old, (list, tuple)):
        return not (isinstance(new, (list, tuple)) and len(old) == len(new) and all(map(operator.is_, old, new)))
    if isinstance(old, set):
        return old != new
    return True


def find_patch(saved):
    for label, target, before in saved:
        after = vars(target)
        for key, value in before.items():
            if key not in after or is_changed(value, after[key]):
                return f"patches {label}.{key}"
        if isinstance(target, type) and label not in PATCHABLE_LIBRARIES:
            for key, value in after.items():
                if key not in before and (callable(value) or isinstance(value, (property, classmethod, staticmethod))):
                    return f"patches {label}.{key}"
    return None


def fingerprint(module_path):
    if os.path.isfile(module_path):
        files = [module_path]
    else:
        files = []
        for root, dirs, names in os.walk(module_path):
            if root != module_path and "pyvenv.cfg" in names:
                dirs.clear()
                continue
            dirs[:] = [d for d in dirs if d not in FINGERPRINT_SKIPPED_DIRS]
            files += [os.path.join(root, name) for name in names if name.endswith(FINGERPRINT_EXTENSIONS)]
        files.append(os.path.join(module_path, ".git", "logs", "HEAD"))
    hasher = hashlib.sha256()
    for file in sorted(filter(os.path.isfile, files)):
        stat = os.stat(file)
        hasher.update(os.fsencode(file[len(module_path):]) + f"\0{stat.st_size}\0{stat.st_mtime_ns}\0".encode())
    return hasher.hexdigest()


def installed_packages():
    """Name and version of every installed Python package: installing one can change which nodes a pack registers."""
    return sorted({entry for path in sys.path if os.path.isdir(path) for entry in os.listdir(path) if entry.endswith((".dist-info", ".egg-info"))})


def pack_module(module_path):
    return "custom_nodes." + nodes.get_module_name(module_path)


def is_own_module(python_module, module_path):
    # nodes that a pack writes into NODE_CLASS_MAPPINGS itself have no custom_nodes module
    return python_module == pack_module(module_path) or not python_module.startswith("custom_nodes.")


def registered_names(module_path):
    python_module = pack_module(module_path)
    return {name for name, node_cls in nodes.NODE_CLASS_MAPPINGS.items() if getattr(node_cls, "RELATIVE_PYTHON_MODULE", None) == python_module}


def hook_counts(prompt_server):
    app = prompt_server.app
    return {
        "adds prompt handlers": len(prompt_server.on_prompt_handlers),
        "registers node replacements": sum(map(len, prompt_server.node_replace_manager.as_dict().values())),
        "adds app middlewares or signals": sum(map(len, (app.middlewares, app.on_startup, app.on_shutdown, app.on_cleanup,
                                                         app.on_response_prepare, app.cleanup_ctx))),
        "adds routes to app.router": len(app.router.routes()),
        "starts background work": len(asyncio.all_tasks()),
    }


@contextlib.contextmanager
def record_threads(started):
    """Notes the threads that the main thread starts and those that these start: threads of other packs come and go at any time."""
    original = threading.Thread.start

    def start(thread):
        if threading.current_thread() in (threading.main_thread(), *started):
            started.append(thread)
        original(thread)

    threading.Thread.start = start
    try:
        yield
    finally:
        if threading.Thread.start is start:  # some libraries wrap it for good
            threading.Thread.start = original


class StartupState:
    """What a pack can change at import, taken just before it."""
    def __init__(self, prompt_server):
        self.nodes = dict(nodes.NODE_CLASS_MAPPINGS)
        self.web_dirs = dict(nodes.EXTENSION_WEB_DIRS)
        self.module_dirs = dict(nodes.LOADED_MODULE_DIRS)
        self.folders = copy.deepcopy(dict(folder_paths.folder_names_and_paths))
        self.routes = len(prompt_server.routes)
        self.server_attributes = dict(vars(prompt_server))
        self.hooks = hook_counts(prompt_server)
        self.attributes = snapshot_attributes()


class LazyNodeMappings(dict):
    """NODE_CLASS_MAPPINGS that imports a deferred pack when one of its nodes is looked up, as packs do with each other's nodes."""
    def __init__(self, mappings, lazy):
        super().__init__(mappings)
        self.lazy = lazy

    def __contains__(self, node_type):
        return super().__contains__(node_type) or self.lazy.provider(node_type) is not None

    def __missing__(self, node_type):
        module_path = self.lazy.provider(node_type)
        if module_path is not None:
            self.lazy.load_now(module_path)
        if super().__contains__(node_type):
            return super().__getitem__(node_type)
        raise KeyError(node_type)

    def get(self, node_type, default=None):
        try:
            return self[node_type]
        except KeyError:
            return default


class LazyCustomNodes:
    def __init__(self, prompt_server):
        self.prompt_server = prompt_server
        self.path = os.path.join(folder_paths.get_system_user_directory("lazy_custom_nodes"), "cache.json")
        self.header = {"format": CACHE_FORMAT, "comfyui": comfyui_version.__version__, "python": sys.version,
                       "models_dir": folder_paths.models_dir, "packages": installed_packages()}
        self.disabled = governance.load_disabled_nodes(args.disabled_nodes_config) if args.disabled_nodes_config else set()
        self.records = {}  # module path -> what its last import registered
        self.saved = None
        self.nodes = {}  # node type -> module path of the deferred pack that provides it
        self.provided = {}  # the same for every pack deferred at startup, loaded since or not
        self.pending = {}  # module paths of deferred packs, in load order
        self.started_threads = []  # by the pack that is imported at startup
        self.loading = set()
        self.failed = set()
        self.infos = {}  # node type -> its recorded /object_info entry
        self.handlers = {}  # module path -> {(method, path): handler} of a pack loaded after startup
        self.lock = asyncio.Lock()

        try:
            with open(self.path, encoding="utf-8") as f:
                text = f.read()
            data = json.loads(text)
        except (OSError, ValueError):
            return
        if isinstance(data, dict) and all(data.get(key) == value for key, value in self.header.items()):
            self.records = data["packs"]
            self.saved = text

    def save(self):
        text = json.dumps({**self.header, "packs": self.records}, default=str)
        if text == self.saved:
            return
        temp_path = f"{self.path}.{os.getpid()}.tmp"
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(temp_path, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(temp_path, self.path)
        except OSError as e:
            logging.warning(f"Could not save the lazy custom nodes cache: {e}")
            return
        self.saved = text

    def defer(self, module_path):
        record = self.records.get(module_path)
        if record is None:
            return False
        if record["fingerprint"] != fingerprint(module_path):
            del self.records[module_path]
            return False

        name = os.path.basename(module_path)
        always_load = name in args.always_load_custom_nodes or (os.path.isfile(module_path) and os.path.splitext(name)[0] in args.always_load_custom_nodes)
        if (always_load or record["startup_reason"] is not None or record["seconds"] < SLOW_SECONDS or not record.get("infos")
                or not set(record["names"]) <= record["infos"].keys() | self.disabled
                or not all(map(os.path.isdir, [*record["web_dirs"].values(), *record["module_dirs"].values()]))
                # an earlier pack has one of these names and this pack has to replace it
                or any(node_type in nodes.NODE_CLASS_MAPPINGS for node_type in record["names"])):
            return False

        self.pending[module_path] = None
        self.nodes.update(dict.fromkeys(record["names"], module_path))
        self.provided.update(self.nodes)
        self.infos.update(record["infos"])
        nodes.EXTENSION_WEB_DIRS.update(record["web_dirs"])
        nodes.LOADED_MODULE_DIRS.update(record["module_dirs"])
        for folder_name, (paths, extensions) in record["model_folders"].items():
            folder_paths.folder_names_and_paths.setdefault(folder_name, (list(paths), set(extensions)))
        for method, path in record["routes"]:
            self.prompt_server.routes.route(method, path)(self.forwarder(module_path, method, path))
        return True

    def forwarder(self, module_path, method, path):
        async def forward(request):
            if self.is_deferred(module_path):
                await self.load_packs([module_path])
            handler = self.handlers.get(module_path, {}).get((method, path))
            if handler is None:
                return web.Response(status=404)
            response = handler(request)
            return await response if inspect.isawaitable(response) else response
        return forward

    async def load_at_startup(self, module_path, ignore):
        record = self.records.get(module_path)
        # a pack with a record that is still valid was examined already
        before = StartupState(self.prompt_server) if record is None else None
        routes, handlers, router = self.prompt_server.routes, self.prompt_server.on_prompt_handlers, self.prompt_server.app.router
        route_count, handler_count, router_count = len(routes), len(handlers), len(router.routes())
        time_before = time.perf_counter()
        success = await nodes.load_custom_node(module_path, ignore, module_parent="custom_nodes")
        seconds = time.perf_counter() - time_before

        known_to_fail = record is not None and record["startup_reason"] == IMPORT_FAILED
        if self.pending and not known_to_fail and len(router.routes()) == router_count and not (success and self.has_recorded_names(record)):
            # it may need a deferred pack: try again with all of them loaded, without what the first try registered
            del routes._items[route_count:]
            del handlers[handler_count:]
            # its submodules have to run again too, as they can hold its routes. Compiled ones can refuse a second import.
            prefix = module_path.replace(".", "_x_") + "."
            for name, module in list(sys.modules.items()):
                if name.startswith(prefix) and (getattr(module, "__file__", None) or "").endswith(".py"):
                    del sys.modules[name]
            deferred = list(self.pending)
            await self.load_packs(deferred)
            success = await nodes.load_custom_node(module_path, ignore, module_parent="custom_nodes")
            if success and self.has_recorded_names(record):
                for path in deferred:
                    if path in self.records:
                        self.records[path]["startup_reason"] = f"is needed by {os.path.basename(module_path)}"

        if not success:
            self.records[module_path] = {"fingerprint": fingerprint(module_path), "startup_reason": IMPORT_FAILED, "seconds": seconds, "names": []}
            return False
        # an installed dependency or a setting can change its nodes without a change to its files, so it has to be examined again
        if record is not None and not self.matches_record(module_path, record):
            del self.records[module_path]
            return True
        if record is None:
            record = self.records[module_path] = self.examine(module_path, before)
            if seconds >= SLOW_SECONDS and record["startup_reason"] is not None:
                logging.info("Custom node pack {} has to load at startup: it {}".format(os.path.basename(module_path), record["startup_reason"]))
        record["seconds"] = seconds
        record["fingerprint"] = fingerprint(module_path)
        return success

    def has_recorded_names(self, record):
        return record is None or all(dict.__contains__(nodes.NODE_CLASS_MAPPINGS, name) for name in record["names"] if name not in self.disabled)

    def matches_record(self, module_path, record):
        return self.has_recorded_names(record) and registered_names(module_path) <= set(record["names"])

    def is_deferred(self, module_path):
        return module_path in self.pending or module_path in self.loading

    def provider(self, node_type):
        """The deferred pack to load for a node type, if any."""
        module_path = self.nodes.get(node_type)
        # another thread can wait for an import that is under way; to the pack itself its nodes are not there yet
        if module_path is None and threading.current_thread() is not threading.main_thread() and self.provided.get(node_type) in self.loading:
            return self.provided[node_type]
        return module_path

    def examine(self, module_path, before):
        routes = list(self.prompt_server.routes)[before.routes:]
        return {
            "startup_reason": self.startup_reason(module_path, before, routes),
            # its import can have loaded a deferred pack, whose nodes are not its own
            "names": [name for name, node_cls in nodes.NODE_CLASS_MAPPINGS.items() if before.nodes.get(name) is not node_cls
                      and is_own_module(getattr(node_cls, "RELATIVE_PYTHON_MODULE", "nodes"), module_path)],
            "web_dirs": {name: path for name, path in nodes.EXTENSION_WEB_DIRS.items() if before.web_dirs.get(name) != path},
            "module_dirs": {name: path for name, path in nodes.LOADED_MODULE_DIRS.items() if before.module_dirs.get(name) != path},
            "routes": [[route.method, route.path] for route in routes if isinstance(route, web.RouteDef)],
            "model_folders": {name: [list(map(str, part or ())) for part in entry]
                              for name, entry in folder_paths.folder_names_and_paths.items() if name not in before.folders},
        }

    def startup_reason(self, module_path, before, routes):
        if os.path.isfile(os.path.join(module_path, "prestartup_script.py")):
            return "has prestartup_script.py"
        for name, node_cls in before.nodes.items():
            if nodes.NODE_CLASS_MAPPINGS.get(name) is not node_cls:
                return f"replaces the node {name}"
        for name, entry in before.folders.items():
            if folder_paths.folder_names_and_paths.get(name) != entry:
                return f"changes the model folder {name}"
        for name, entry in folder_paths.folder_names_and_paths.items():
            if name not in before.folders and (len(entry) != 2 or not all(isinstance(part, (list, tuple, set)) for part in entry)):
                return f"adds the model folder {name} in an unknown format"
        for reason, count in hook_counts(self.prompt_server).items():
            if count > before.hooks[reason]:
                return reason
        if any(thread.is_alive() for thread in self.started_threads):
            return "starts background work"
        if any(not isinstance(route, web.RouteDef) or route.kwargs for route in routes):
            return "adds static or custom routes"
        for key, value in vars(self.prompt_server).items():
            if key in before.server_attributes:
                rebound = before.server_attributes[key] is not value
            else:
                rebound = callable(value) or hasattr(type(self.prompt_server), key)
            if rebound:
                return f"rebinds PromptServer.{key}"
        return find_patch(before.attributes)

    def finish_startup(self):
        self.records = {path: record for path, record in self.records.items() if os.path.lexists(path)}
        if self.pending:
            logging.info("Custom node packs that load when first used: {}".format(", ".join(map(os.path.basename, self.pending))))
        self.save()

    async def ensure_loaded(self, node_types):
        node_types = [t for t in node_types if t in self.provided]
        if not node_types:
            return [], []
        return await self.load_packs(list(dict.fromkeys(self.provided[t] for t in node_types)))

    def load_now(self, module_path):
        """Import a deferred pack from code that is not async."""
        loop = self.prompt_server.loop
        if threading.current_thread() is not threading.main_thread():
            asyncio.run_coroutine_threadsafe(self.load_packs([module_path]), loop).result()
            return
        # already inside the event loop, which cannot run anything else until this returns
        load = self.load_pack(module_path)
        try:
            load.send(None)
        except StopIteration:
            return
        load.close()
        self.fail(module_path, "has to be awaited while it loads")

    async def load_packs(self, module_paths):
        """Returns the folder names of the packs that are now loaded and of those that failed."""
        loop = self.prompt_server.loop
        if asyncio.get_running_loop() is not loop:
            # Packs expect to be imported on the main thread's event loop, as at startup
            return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self.load_packs(module_paths), loop))
        loaded, failed = [], []
        async with self.lock:
            for module_path in module_paths:
                if module_path in self.pending:
                    await self.load_pack(module_path)
                (failed if module_path in self.failed else loaded).append(os.path.basename(module_path))
        return loaded, failed

    def fail(self, module_path, reason):
        logging.warning(f"{os.path.basename(module_path)} {reason}, so it will load at startup from the next start on")
        self.failed.add(module_path)
        self.records[module_path]["startup_reason"] = reason
        self.save()

    async def load_pack(self, module_path):
        self.loading.add(module_path)
        try:
            await self.import_pack(module_path)
        finally:
            self.loading.discard(module_path)

    async def import_pack(self, module_path):
        name = os.path.basename(module_path)
        routes = self.prompt_server.routes
        route_count = len(routes)
        # the pack must not find its own nodes registered while it is imported
        del self.pending[module_path]
        self.nodes = {t: path for t, path in self.nodes.items() if path != module_path}

        refusal = governance.pack_refusal(module_path)
        if refusal is not None:
            logging.warning(refusal)
            self.failed.add(module_path)
            return
        record = self.records[module_path]
        unchanged = record["fingerprint"] == fingerprint(module_path)
        folders = {folder: copy.deepcopy(folder_paths.folder_names_and_paths[folder]) for folder in record["model_folders"]}
        time_before = time.perf_counter()
        # names that another pack registered stay that pack's
        success = await nodes.load_custom_node(module_path, set(nodes.NODE_CLASS_MAPPINGS), module_parent="custom_nodes")
        if unchanged:
            record["fingerprint"] = fingerprint(module_path)  # packs can write files while they are imported
        for folder, (paths, extensions) in folders.items():
            # the pack may have created its model folder again, without what other packs added to it since startup
            entry = folder_paths.folder_names_and_paths[folder]
            if not (set(paths) <= set(entry[0]) and set(extensions) <= set(entry[1])):
                folder_paths.folder_names_and_paths[folder] = (list(dict.fromkeys([*paths, *entry[0]])), {*extensions, *entry[1]})
        comfy.model_management.set_cudnn_benchmark()
        hook_breaker_ac10a0.restore_functions()
        if not success:
            self.fail(module_path, "failed to load after startup")
            return
        logging.info("Loaded {} in {:.1f} seconds".format(name, time.perf_counter() - time_before))

        recorded = {tuple(route) for route in record["routes"]}
        handlers = self.handlers[module_path] = {}
        added = list(routes)[route_count:]
        for route in added:
            if isinstance(route, web.RouteDef):
                handlers.setdefault((route.method, route.path), route.handler)
        # the forwarders already serve these, and aiohttp refuses a second route for the same path
        routes._items[route_count:] = [route for route in added if not isinstance(route, web.RouteDef) or (route.method, route.path) not in recorded]
        if len(routes) > route_count or not recorded <= handlers.keys():
            logging.warning(f"Restart ComfyUI to use all the routes of the custom node pack {name}")
            record["startup_reason"] = "registers different routes after startup"
        elif not self.matches_record(module_path, record):
            del self.records[module_path]
        self.save()

    def update_object_info(self, out):
        for module_path, record in self.records.items():
            if module_path in self.pending or record["startup_reason"] is not None or record["seconds"] < SLOW_SECONDS:
                continue
            infos = {name: out[name] for name in record["names"] if name in out and is_own_module(out[name]["python_module"], module_path)}
            if infos:
                record["infos"] = {**record.get("infos", {}), **infos}
        self.save()
        for name, module_path in self.provided.items():
            if name in self.infos and (self.is_deferred(module_path) or dict.__contains__(nodes.NODE_CLASS_MAPPINGS, name)):
                out.setdefault(name, self.infos[name])

    def deferred_nodes(self):
        return {t: os.path.basename(path) for t, path in self.provided.items()
                if self.is_deferred(path) and not dict.__contains__(nodes.NODE_CLASS_MAPPINGS, t)}


_lazy: LazyCustomNodes | None = None


def enable(prompt_server):
    global _lazy
    _lazy = LazyCustomNodes(prompt_server)
    nodes.NODE_CLASS_MAPPINGS = LazyNodeMappings(nodes.NODE_CLASS_MAPPINGS, _lazy)
    nodes.EXTENSION_WEB_DIRS["lazy_custom_nodes"] = os.path.join(os.path.dirname(os.path.realpath(__file__)), "lazy_custom_nodes_web")

    @prompt_server.routes.get("/lazy_custom_nodes")
    async def get_lazy_custom_nodes(request):
        return web.json_response(_lazy.deferred_nodes())

    @prompt_server.routes.post("/lazy_custom_nodes/load")
    async def post_lazy_custom_nodes_load(request):
        json_data = await request.json()
        node_types = json_data.get("node_types") if isinstance(json_data, dict) else None
        if not isinstance(node_types, list) or not all(isinstance(t, str) for t in node_types):
            return web.json_response({"error": "node_types must be a list of strings"}, status=400)
        loaded, failed = await _lazy.ensure_loaded(node_types)
        return web.json_response({"loaded": loaded, "failed": failed})


def defer(module_path):
    return _lazy is not None and _lazy.defer(module_path)


async def load_at_startup(module_path, ignore):
    if _lazy is None:
        return await nodes.load_custom_node(module_path, ignore, module_parent="custom_nodes")
    _lazy.started_threads = []
    with record_threads(_lazy.started_threads):
        return await _lazy.load_at_startup(module_path, ignore)


def finish_startup():
    if _lazy is not None:
        _lazy.finish_startup()


async def ensure_loaded(node_types):
    if _lazy is not None:
        await _lazy.ensure_loaded(node_types)


async def ensure_prompt_loaded(prompt, node_replace_manager):
    if _lazy is None:
        return
    class_types = [node["class_type"] for node in prompt.values() if isinstance(node, dict) and isinstance(node.get("class_type"), str)]
    class_types += [replacement.new_node_id for t in class_types for replacement in node_replace_manager.get_replacement(t) or []]
    await _lazy.ensure_loaded(class_types)


def update_object_info(out):
    if _lazy is not None:
        _lazy.update_object_info(out)


def remove_nodes(node_types):
    """Drop disabled node types from the deferred packs and return those that were there."""
    if _lazy is None:
        return set()
    removed = node_types & _lazy.nodes.keys()
    _lazy.nodes = {t: path for t, path in _lazy.nodes.items() if t not in removed}
    _lazy.provided = {t: path for t, path in _lazy.provided.items() if t not in removed}
    return removed
