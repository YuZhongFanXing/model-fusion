"""Register exported text-only Qwen3.5 checkpoints without a vision processor."""
from vllm.model_executor.models.interfaces import IsHybrid
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
)
from vllm.model_executor.models.utils import WeightsMapper


class Qwen35TextForCausalLM(Qwen3_5ForCausalLM, IsHybrid):
    """Native text decoder with the same GDN cache contract as the wrapper."""

    supports_mrope = True
    # vLLM also applies this mapping to quantization ignore/target names.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )

    def __init__(self, *, vllm_config, prefix=""):
        spec = vllm_config.speculative_config
        if spec and spec.method == 'external_tree':
            if (not vllm_config.model_config.enforce_eager
                    or vllm_config.scheduler_config.max_num_seqs != 1
                    or vllm_config.cache_config.enable_prefix_caching):
                raise ValueError('Qwen3.5 tree replay requires eager mode, max_num_seqs=1 and prefix caching disabled')
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        from mm_infer.vllm_bridge.qwen35_gdn_tree import install_gdn_tree_adapter
        install_gdn_tree_adapter(self)

    def get_mrope_input_positions(self, input_tokens, mm_features):
        import torch
        if mm_features:
            raise ValueError("The exported text-only model does not accept visual inputs")
        return torch.arange(len(input_tokens), dtype=torch.long).expand(3, -1), 0

    def load_weights(self, weights):
        # Text-only training exports retain the conditional model's namespace.
        return super().load_weights(
            (name.replace("model.language_model.", "model.", 1), tensor)
            for name, tensor in weights
            if not name.startswith(("model.visual.", "visual.", "mtp."))
        )

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return Qwen3_5ForConditionalGeneration.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return Qwen3_5ForConditionalGeneration.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return Qwen3_5ForConditionalGeneration.get_mamba_state_copy_func()


def register_qwen35_text_model():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "Qwen3_5ForCausalLM",
        "mm_infer.vllm_bridge.qwen35_text_model:Qwen35TextForCausalLM",
    )
