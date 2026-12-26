import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

let deferred = null; // node type -> pack folder name, null until the list arrives
const created = new Set();
const loading = new Set(); // packs with a load request in flight
let timer;

async function loadCreated() {
    if (!deferred) return;
    const types = [...created].filter((type) => deferred.has(type) && !loading.has(deferred.get(type)));
    created.clear();
    if (!types.length) return;

    const packs = new Set(types.map((type) => deferred.get(type)));
    packs.forEach((pack) => loading.add(pack));
    const toast = app.extensionManager.toast;
    const toastId = toast.loading("Loading custom nodes", { description: [...packs].join(", ") });
    try {
        const response = await api.fetchApi("/lazy_custom_nodes/load", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ node_types: types }),
        });
        if (!response.ok) throw new Error(`Loading custom nodes failed: ${response.status}`);
        const { failed } = await response.json();
        for (const [type, pack] of deferred) {
            if (packs.has(pack)) deferred.delete(type);
        }
        if (failed.length) {
            toast.add({ severity: "error", summary: "Custom nodes failed to load", detail: `${failed.join(", ")} (see the server log)` });
        }
        await app.refreshComboInNodes();
    } finally {
        packs.forEach((pack) => loading.delete(pack));
        toast.dismiss(toastId);
    }
}

app.registerExtension({
    name: "Comfy.LazyCustomNodes",
    async setup() {
        const response = await api.fetchApi("/lazy_custom_nodes");
        deferred = new Map(Object.entries(await response.json()));
        loadCreated();
    },
    nodeCreated(node) {
        created.add(node.constructor.comfyClass);
        clearTimeout(timer);
        timer = setTimeout(loadCreated, 50);
    },
});
