from typing_extensions import override

from comfy_api.latest import ComfyExtension, io


def multiply_weights(m, sd, suffix, strength, match=lambda key: True):
    # One call for all weights, as each one builds the state dict of the model
    patches = {key: (None,) for key in sd if key.endswith((suffix + ".weight", suffix + ".bias")) and match(key)}
    if len(patches) > 0:
        m.add_patches(patches, 0.0, strength)


def attention_multiply(attn, model, q, k, v, out):
    m = model.clone()
    sd = model.model_state_dict()

    multiply_weights(m, sd, "{}.to_q".format(attn), q)
    multiply_weights(m, sd, "{}.to_k".format(attn), k)
    multiply_weights(m, sd, "{}.to_v".format(attn), v)
    multiply_weights(m, sd, "{}.to_out.0".format(attn), out)

    return m


class UNetSelfAttentionMultiply(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UNetSelfAttentionMultiply",
            category="experimental/attention_experiments",
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("q", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("k", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("v", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("out", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
            ],
            outputs=[io.Model.Output()],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, q, k, v, out) -> io.NodeOutput:
        m = attention_multiply("attn1", model, q, k, v, out)
        return io.NodeOutput(m)


class UNetCrossAttentionMultiply(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UNetCrossAttentionMultiply",
            category="experimental/attention_experiments",
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("q", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("k", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("v", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("out", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
            ],
            outputs=[io.Model.Output()],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, q, k, v, out) -> io.NodeOutput:
        m = attention_multiply("attn2", model, q, k, v, out)
        return io.NodeOutput(m)


class CLIPAttentionMultiply(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CLIPAttentionMultiply",
            search_aliases=["clip attention scale", "text encoder attention"],
            category="experimental/attention_experiments",
            inputs=[
                io.Clip.Input("clip"),
                io.Float.Input("q", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("k", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("v", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("out", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
            ],
            outputs=[io.Clip.Output()],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, clip, q, k, v, out) -> io.NodeOutput:
        m = clip.clone()
        sd = m.patcher.model_state_dict()

        multiply_weights(m, sd, "self_attn.q_proj", q)
        multiply_weights(m, sd, "self_attn.k_proj", k)
        multiply_weights(m, sd, "self_attn.v_proj", v)
        multiply_weights(m, sd, "self_attn.out_proj", out)
        return io.NodeOutput(m)


class UNetTemporalAttentionMultiply(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UNetTemporalAttentionMultiply",
            category="experimental/attention_experiments",
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("self_structural", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("self_temporal", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("cross_structural", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
                io.Float.Input("cross_temporal", default=1.0, min=0.0, max=10.0, step=0.01, advanced=True),
            ],
            outputs=[io.Model.Output()],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, self_structural, self_temporal, cross_structural, cross_temporal) -> io.NodeOutput:
        m = model.clone()
        sd = model.model_state_dict()

        multiply_weights(m, sd, "attn1.to_out.0", self_structural, lambda key: ".time_stack." not in key)
        multiply_weights(m, sd, "attn1.to_out.0", self_temporal, lambda key: ".time_stack." in key)
        multiply_weights(m, sd, "attn2.to_out.0", cross_structural, lambda key: ".time_stack." not in key)
        multiply_weights(m, sd, "attn2.to_out.0", cross_temporal, lambda key: ".time_stack." in key)
        return io.NodeOutput(m)


class AttentionMultiplyExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            UNetSelfAttentionMultiply,
            UNetCrossAttentionMultiply,
            CLIPAttentionMultiply,
            UNetTemporalAttentionMultiply,
        ]

async def comfy_entrypoint() -> AttentionMultiplyExtension:
    return AttentionMultiplyExtension()
