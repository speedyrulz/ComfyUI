import torch
import torch.nn.functional as F
import comfy.model_management
from typing_extensions import override
from comfy_api.latest import ComfyExtension, io
from comfy_extras.nodes_post_processing import is_image, init_image_mask_input, finalize_image_mask_input

import kornia.color


def dilate(image, size, flip=False):
    """Maximum over a size x size window, from maxima of shifted copies with doubling distance."""
    before, after = size - 1 - size // 2, size // 2
    if flip:
        before, after = after, before
    image = F.pad(image, (before, after, before, after), value=float("-inf"))
    for dim in (-1, -2):
        window = 1
        while window < size:
            step = min(window, size - window)
            length = image.shape[dim] - step
            image = torch.maximum(image.narrow(dim, 0, length), image.narrow(dim, step, length))
            window += step
    return image


def erode(image, size):
    return -dilate(-image, size, flip=True)


class Morphology(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        template = io.MatchType.Template("input_type", [io.Image, io.Mask])
        return io.Schema(
            node_id="Morphology",
            search_aliases=["erode", "dilate", "mask morphology"],
            display_name="Apply Morphology to Image/Mask",
            category="image/filters",
            inputs=[
                io.MatchType.Input("image", template=template, display_name="image or mask"),
                io.Combo.Input(
                    "operation",
                    options=["erode", "dilate", "open", "close", "gradient", "bottom_hat", "top_hat"],
                ),
                io.Int.Input("kernel_size", default=3, min=3, max=999, step=1),
            ],
            outputs=[
                io.MatchType.Output(template=template, display_name="filtered"),
            ],
        )

    @classmethod
    def execute(cls, image, operation, kernel_size) -> io.NodeOutput:
        device = comfy.model_management.get_torch_device()
        is_type_image = is_image(image)
        img_out = torch.empty(image.shape, device=comfy.model_management.intermediate_device())
        for i in range(image.shape[0]):
            frame = init_image_mask_input(image[i:i + 1], is_type_image).to(device=device, dtype=torch.float32)
            if operation == "erode":
                output = erode(frame, kernel_size)
            elif operation == "dilate":
                output = dilate(frame, kernel_size)
            elif operation == "open":
                output = dilate(erode(frame, kernel_size), kernel_size)
            elif operation == "close":
                output = erode(dilate(frame, kernel_size), kernel_size)
            elif operation == "gradient":
                output = dilate(frame, kernel_size) - erode(frame, kernel_size)
            elif operation == "top_hat":
                output = frame - dilate(erode(frame, kernel_size), kernel_size)
            elif operation == "bottom_hat":
                output = erode(dilate(frame, kernel_size), kernel_size) - frame
            else:
                raise ValueError(f"Invalid operation {operation} for morphology. Must be one of 'erode', 'dilate', 'open', 'close', 'gradient', 'tophat', 'bottomhat'")
            img_out[i:i + 1] = finalize_image_mask_input(output, is_type_image)
        return io.NodeOutput(img_out)


class ImageRGBToYUV(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImageRGBToYUV",
            search_aliases=["color space conversion"],
            display_name="Image RGB to YUV",
            category="image/color",
            inputs=[
                io.Image.Input("image"),
            ],
            outputs=[
                io.Image.Output(display_name="Y"),
                io.Image.Output(display_name="U"),
                io.Image.Output(display_name="V"),
            ],
        )

    @classmethod
    def execute(cls, image) -> io.NodeOutput:
        image = image[..., :3]
        out = kornia.color.rgb_to_ycbcr(image.movedim(-1, 1)).movedim(1, -1)
        return io.NodeOutput(out[..., 0:1].expand_as(image), out[..., 1:2].expand_as(image), out[..., 2:3].expand_as(image))

class ImageYUVToRGB(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImageYUVToRGB",
            search_aliases=["color space conversion"],
            display_name="Image YUV to RGB",
            category="image/color",
            inputs=[
                io.Image.Input("Y"),
                io.Image.Input("U"),
                io.Image.Input("V"),
            ],
            outputs=[
                io.Image.Output(),
            ],
        )

    @classmethod
    def execute(cls, Y, U, V) -> io.NodeOutput:
        image = torch.cat([torch.mean(Y[..., :3], dim=-1, keepdim=True), torch.mean(U[..., :3], dim=-1, keepdim=True), torch.mean(V[..., :3], dim=-1, keepdim=True)], dim=-1)
        out = kornia.color.ycbcr_to_rgb(image.movedim(-1, 1)).movedim(1, -1)
        return io.NodeOutput(out)


class MorphologyExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            Morphology,
            ImageRGBToYUV,
            ImageYUVToRGB,
        ]


async def comfy_entrypoint() -> MorphologyExtension:
    return MorphologyExtension()

