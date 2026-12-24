"""Video FP8 linear and graph audit from both measured adapters.

The Diffusers import is deferred so the BF16 branch can be tested on CPU.
"""
import torch
from torch import nn
import torch.nn.functional as F


_VIDEO = ("self_attn.add_q_proj", "self_attn.add_k_proj", "self_attn.add_v_proj",
          "self_attn.to_add_out", "mlp_moe_gen.gate_proj", "mlp_moe_gen.up_proj", "mlp_moe_gen.down_proj")
_TEXT = ("self_attn.to_q", "self_attn.to_k", "self_attn.to_v", "self_attn.to_out",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
_F8 = torch.float8_e4m3fn


class _Linear(nn.Module):
    """BF16 output in both modes. All seven Nano matrices are 2D, bias-free."""
    def __init__(self, layer, video, counts):
        super().__init__()
        # Match mixed_precision._w8a16_linear including the scale rounding.
        w = layer.weight.data
        self.register_buffer("weight", w.bfloat16() * layer.weight_quantizer._scale.to(device=w.device, dtype=torch.bfloat16))
        self.video = video
        self.use_fp8 = False
        self.counts = counts
        if video:
            # Same formula as ModelOpt 0.44 fp8_per_tensor_gemm, not weight_scale
            # fields exported for other engines. Keep the original scalar ranks.
            self.register_buffer("packed", w)
            self.register_buffer("a", layer.input_quantizer.amax.to(device=w.device, dtype=torch.float32) / 448.)
            self.register_buffer("b", layer.weight_quantizer.amax.to(device=w.device, dtype=torch.float32) / 448.)

    def forward(self, x):
        if not torch.compiler.is_compiling() and self.video:
            self.counts[int(self.use_fp8)] += 1
        if not self.use_fp8:
            return F.linear(x, self.weight)
        x8 = (x / self.a).clamp(-448., 448.).to(_F8)
        return torch._scaled_mm(x8, self.packed.t(), scale_a=self.a, scale_b=self.b,
                                out_dtype=x.dtype, use_fast_accum=True)


class _Runtime:
    """Implements Diffusers' per-model mixed precision interface, never a global patch."""
    def __init__(self, model, config):
        from diffusers.pipelines.cosmos import mixed_precision as mp
        self.config = config
        self.active = False
        self.eager = [0, 0]       # audited video linear calls, W8A16 / W8A8
        self.compiled = [0, 0]    # audited graph calls, W8A16 / W8A8
        self.graphs = [0, 0]
        self.video = []
        self.trace = []
        self.index = None
        self.dense_bytes = 0
        scales = []
        replacements = []
        for i, layer in enumerate(model.layers):
            for path in _TEXT + _VIDEO:
                src = layer.get_submodule(path)
                name = f"layers.{i}.{path}"
                if not mp._is_modelopt_fp8_linear(src) or not src._should_run_real_quant_gemm:
                    raise ValueError(f"Expected a restored ModelOpt real FP8 linear at {name}")
                mp._validate_modelopt_fp8_linear(name, src)
                if src.bias is not None or not src.weight.is_contiguous() or any(d % 16 for d in src.weight.shape):
                    raise ValueError(f"Unexpected bias, layout or shape at {name}")
                for value in (src.input_quantizer.amax, src.weight_quantizer.amax, src.weight_quantizer._scale):
                    if value is None or value.numel() != 1 or value.is_meta:
                        raise ValueError(f"Invalid static scale at {name}")
                    scales.append(value.to(device=src.weight.device, dtype=torch.float32).reshape(()))
                dest = _Linear(src, path in _VIDEO, self.eager).eval()
                self.dense_bytes += dest.weight.numel() * dest.weight.element_size()
                replacements.append((layer, path, dest))
                if dest.video:
                    self.video.append(dest)
        values = torch.stack(scales)
        if not (torch.isfinite(values) & (values > 0)).all().item():
            raise ValueError("ModelOpt scales must be finite and positive")
        for layer, path, dest in replacements:
            layer.set_submodule(path, dest, strict=True)
        self.installed_counts = {"generation": len(self.video), "reasoner": len(replacements) - len(self.video)}

    def set_step(self, step_index, num_steps):
        if step_index != len(self.trace) or self.config.reasoner_policy != "high_precision":
            raise RuntimeError("Unexpected denoising order or text policy")
        name = self.config.precision_name(step_index, num_steps)
        if not self.trace or self.trace[-1] != name:
            for layer in self.video:
                layer.use_fp8 = name == "W8A8"
        self.trace.append(name)
        self.active, self.index = True, step_index
        return name

    def reset(self):
        # Diffusers calls this in its finally block. Preserve evidence for verify().
        self.active, self.index = False, None
        for layer in self.video:
            layer.use_fp8 = False

    def clear(self):
        self.reset()
        self.trace.clear()
        self.eager[:] = self.compiled[:] = [0, 0]

    def backend(self, graph, inputs):
        # Count *executed* compiled blocks as well as traced operations. Reject
        # partially quantized graphs, eager fallback and missing precision switches.
        mm = sum(n.op == "call_function" and n.target is torch._scaled_mm for n in graph.graph.nodes)
        if mm not in (0, 7):
            raise RuntimeError(f"Expected zero or seven FP8 GEMMs in a decoder block, got {mm}")
        mode = int(mm == 7)
        self.graphs[mode] += 1
        compiled = torch._dynamo.lookup_backend("inductor")(graph, inputs)

        def execute(*args):
            if not self.active or mode != int(self.trace[-1] == "W8A8"):
                raise RuntimeError("Compiled FP8 graph disagrees with denoising step")
            result = compiled(*args)
            self.compiled[mode] += 1
            return result

        return execute
