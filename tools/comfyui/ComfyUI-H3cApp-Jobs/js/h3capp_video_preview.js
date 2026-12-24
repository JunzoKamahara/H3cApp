import { app } from "../../scripts/app.js";

// ComfyUI keeps a node's video player when a later run returns no video: after
// copy_video=yes, a run with auto or no (only the path on the Mac running H3cApp)
// still showed the previous video under the node. When a run's output has no
// video, the old player goes, so the node shows only what this run returned.
const NODE = "H3cAppVideoFromConditioning";

export function forgetVideo(node) {
    const widgets = node.widgets ?? [];
    for (let i = widgets.length - 1; i >= 0; i--) {
        const widget = widgets[i];
        if (widget.name === "video-preview" || widget.type === "video") {
            widget.onRemove?.();
            widgets.splice(i, 1);
        }
    }
    node.videoContainer = undefined;
    node.imgs = undefined;
    node.previewMediaType = undefined;
    node.setDirtyCanvas?.(true, true);
}

export const extension = {
    name: "H3cApp.Jobs.VideoPreview",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE) return;
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output) {
            const result = onExecuted?.apply(this, arguments);
            if (!output?.images?.length) forgetVideo(this);
            return result;
        };
    },
};

app.registerExtension(extension);
