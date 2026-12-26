import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// ComfyUI keeps a node's video player when a later run returns no video: after
// copy_video=yes, a run with auto or no (only the path on the Mac running H3cApp)
// still showed the previous video under the node. When a run's output has no
// video, the old player goes, so the node shows only what this run returned,
// and the node shrinks back to the height of what is left. A run of the node
// that fails or is stopped returns no output at all, so onExecuted never
// runs: the error and the stop take the old player away too.
//
// ComfyUI also keeps each node id's last output (app.nodeOutputs) and draws a
// player from it again when a workflow tab is shown or a graph is loaded. So
// the player goes from there too, and H3cApp's nodes that never give a video
// drop a video they find under their id (another graph's node with that id).
// ComfyUI puts a tab's kept outputs back only after the nodes are loaded
// (loadedGraphNode finds none yet), so that check runs again once the graph
// is in: when loadGraphData has finished, and after the current task.
const NODES = ["H3cAppVideoFromConditioning", "H3cAppDecodeLatent"];
const NO_VIDEO_NODES = ["H3cAppTextEncode", "H3cAppLatentFromConditioning"];

// The video ComfyUI keeps for this node id: gone, the rest of the output kept.
// The whole entry is replaced: app.nodeOutputs is a view whose own sets and
// deletes reach ComfyUI's store, a change inside an entry may not.
export function forgetOutput(node) {
    const outputs = app.nodeOutputs;
    if (!outputs || node?.id === undefined || node.id === null) return false;
    const id = String(node.id);
    const output = outputs[id];
    if (!output || (!("images" in output) && !("animated" in output))) return false;
    const rest = { ...output };
    delete rest.images;
    delete rest.animated;
    delete outputs[id];
    if (Object.keys(rest).length) outputs[id] = rest;
    return true;
}

export function forgetVideo(node) {
    forgetOutput(node);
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

// One of H3cApp's nodes without video output must not show a video another
// node with its id left.
export function forgetVideoOfNoVideoNode(node) {
    if (!NO_VIDEO_NODES.includes(node?.comfyClass ?? node?.type)) return;
    if (forgetOutput(node) || (node.widgets ?? []).some((w) => w.name === "video-preview" || w.type === "video")) {
        forgetVideo(node);
    }
}

export function forgetVideosOfNoVideoNodes(graph) {
    for (const node of graph?._nodes ?? graph?.nodes ?? []) {
        try {
            forgetVideoOfNoVideoNode(node);
        } catch (error) {
            console.warn("H3cApp: could not drop a video left under a node id", error);
        }
    }
}

let checkPending = false;
function checkGraphSoon() {
    if (checkPending) return;
    checkPending = true;
    setTimeout(() => {
        checkPending = false;
        forgetVideosOfNoVideoNodes(app.graph);
    }, 0);
}

export const extension = {
    name: "H3cApp.Jobs.VideoPreview",
    // A graph loaded (or a tab shown).
    loadedGraphNode(node) {
        forgetVideoOfNoVideoNode(node);
        checkGraphSoon();
    },
    setup() {
        // The outputs a tab kept are back when loadGraphData has finished.
        const load = app.loadGraphData;
        if (typeof load === "function" && !load.h3cappChecksVideos) {
            const checked = async function (...args) {
                try {
                    return await load.apply(this, args);
                } finally {
                    forgetVideosOfNoVideoNodes(app.graph);
                    checkGraphSoon();
                }
            };
            checked.h3cappChecksVideos = true;
            app.loadGraphData = checked;
        }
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
