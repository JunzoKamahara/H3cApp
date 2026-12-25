import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// ComfyUI keeps a node's video player when a later run returns no video: after
// copy_video=yes, a run with auto or no (only the path on the Mac running H3cApp)
// still showed the previous video under the node. When a run's output has no
// video, the old player goes, so the node shows only what this run returned,
// and the node shrinks back to the height of what is left. A run of the node
// that fails or is stopped returns no output at all, so onExecuted never
// runs: the error and the stop take the old player away too.
const NODES = ["H3cAppVideoFromConditioning", "H3cAppDecodeLatent"];

export function forgetVideo(node) {
    const widgets = node.widgets ?? [];
    let removed = false;
    for (let i = widgets.length - 1; i >= 0; i--) {
        const widget = widgets[i];
        if (widget.name === "video-preview" || widget.type === "video") {
            widget.onRemove?.();
            widgets.splice(i, 1);
            removed = true;
        }
    }
    node.videoContainer = undefined;
    node.imgs = undefined;
    node.previewMediaType = undefined;
    // Only after a player went: a node the user made taller, with no player, stays as it is.
    if (removed && node.size && node.computeSize) {
        const height = node.computeSize()[1];
        if (height > 0 && node.size[1] > height) node.setSize([node.size[0], height]);
    }
    node.setDirtyCanvas?.(true, true);
}

// The node an execution_error or execution_interrupted message names, if it
// is one of these (ids inside a subgraph, "12:5", are not found and left).
export function nodeOfMessage(graph, detail) {
    const id = detail?.node_id;
    if (id === undefined || id === null || !graph?.getNodeById) return null;
    const node = graph.getNodeById(id) ?? graph.getNodeById(Number(id));
    return node && NODES.includes(node.comfyClass ?? node.type) ? node : null;
}

export const extension = {
    name: "H3cApp.Jobs.VideoPreview",
    setup() {
        for (const name of ["execution_error", "execution_interrupted"]) {
            api.addEventListener(name, (event) => {
                const node = nodeOfMessage(app.graph, event?.detail);
                if (node) forgetVideo(node);
            });
        }
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!NODES.includes(nodeData?.name)) return;
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output) {
            const result = onExecuted?.apply(this, arguments);
            if (!output?.images?.length) forgetVideo(this);
            return result;
        };
    },
};

app.registerExtension(extension);
