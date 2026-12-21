"""Configuration, hybrid layer-pattern parsing, and speed presets for Mistral 5 (NemoChonk)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

_HYBRID_MIXER_SYMBOLS = {
    "M": "linear_attention",
    "*": "full_attention",
}
_HYBRID_FFN_SYMBOLS = {
    "-": "dense",
    "E": "moe",
}

PresetName = Literal["exact", "exact-fast-draft", "lean", "turbo"]
KVQuantMode = Literal["bf16", "fp16", "q8", "q4-adaptive"]


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split a Mistral Large 5 hybrid_layer_pattern into mixer and FFN lists per block."""
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: blocks are a mixer (M or *) and at most one FFN (- or E)."
            )
    return mixers, ffns


def _expand_pattern(values: list[str], target_len: int) -> list[str]:
    if len(values) == target_len:
        return list(values)
    if len(values) == 1:
        return values * target_len
    if target_len % len(values) == 0:
        return values * (target_len // len(values))
    raise ValueError(f"Cannot expand pattern of length {len(values)} to {target_len}")


@dataclass(frozen=True)
class MistralLarge5LayerSpec:
    """Architecture spec of one Mistral Large 5 decoder block."""

    layer_idx: int
    mixer_type: str
    ffn_type: str
    use_sparse: bool
    has_indexer: bool

    @property
    def is_linear_attention(self) -> bool:
        return self.mixer_type == "linear_attention"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != "none"


@dataclass(frozen=True)
class PresetConfig:
    """Engine optimization preset (exact lossless vs lean/turbo bandwidth profiles)."""

    name: PresetName
    description: str
    draft_head_q4: bool = False
    lean_dense_q4: bool = False
    lean_lm_head_bits: int | None = None
    kv_quant: KVQuantMode = "bf16"
    moe_top_p: float = 1.0
    moe_min_k: int = 10
    moe_max_k: int = 10
    bitplane_mxfp4_full_m: int = 10
    accept_gamma: float | None = None


PRESETS: dict[PresetName, PresetConfig] = {
    "exact": PresetConfig(
        name="exact",
        description="Original checkpoint weights with compiled decode and speculative verification.",
        draft_head_q4=False,
        lean_dense_q4=False,
        kv_quant="bf16",
    ),
    "exact-fast-draft": PresetConfig(
        name="exact-fast-draft",
        description="Original target weights with a separate 4-bit draft head (~428 MB).",
        draft_head_q4=True,
        lean_dense_q4=False,
        kv_quant="bf16",
    ),
    "lean": PresetConfig(
        name="lean",
        description="Requantizes dense projections to 4 bits and the target output head to 6 bits. May change output.",
        draft_head_q4=True,
        lean_dense_q4=True,
        lean_lm_head_bits=6,
        kv_quant="bf16",
    ),
    "turbo": PresetConfig(
        name="turbo",
        description="4-bit dense projections and output head with dynamic expert routing. May change output.",
        draft_head_q4=True,
        lean_dense_q4=True,
        lean_lm_head_bits=4,
        kv_quant="bf16",
        moe_top_p=0.90,
        moe_min_k=6,
        moe_max_k=10,
        bitplane_mxfp4_full_m=4,
    ),
}


def get_preset(name: str) -> PresetConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {tuple(PRESETS)}")
    return PRESETS[name]  # type: ignore[index]


@dataclass
class TextConfig:
    """Text decoder configuration for Mistral Large 5 (NemoChonk)."""

    model_type: str = "mistral_large5"
    vocab_size: int = 262144
    hidden_size: int = 3072
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    v_head_dim: int | None = None
    intermediate_size: int = 12288
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    hybrid_layer_pattern: str = (
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    )
    layer_types: list[str] = field(default_factory=list)
    ffn_layer_types: list[str] = field(default_factory=list)
    index_topk_pattern: list[str] = field(default_factory=list)
    activation_tanh_clamp_scale: float = 16.0
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1
    linear_num_key_heads: int = 24
    linear_num_value_heads: int = 24
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    linear_decay_lower_bound: float | None = None
    n_routed_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 4096
    moe_latent_size: int = 768
    n_shared_experts: int = 1
    routed_scaling_factor: float = 3.16
    use_load_balancing_bias: bool = True
    router_bias_space: str = "score"
    scoring_func: str = "sigmoid"
    norm_topk_prob: bool = True
    index_topk: int | None = 2048
    index_n_heads: int = 4
    index_head_dim: int = 128
    indexer_norm_eps: float = 1e-6
    unemb_logits_in_fp32: bool = True
    mtp_config: dict[str, Any] | None = None
    num_nextn_predict_layers: int = 0
    eos_token_id: int = 2
    bos_token_id: int = 1

    def __post_init__(self) -> None:
        if not self.layer_types or not self.ffn_layer_types:
            if not self.hybrid_layer_pattern:
                raise ValueError(
                    "TextConfig requires hybrid_layer_pattern or layer_types/ffn_layer_types"
                )
            self.layer_types, self.ffn_layer_types = parse_hybrid_layer_pattern(
                self.hybrid_layer_pattern
            )
            self.num_hidden_layers = len(self.layer_types)
        if not self.index_topk_pattern and self.index_topk is not None:
            self.index_topk_pattern = [
                "F" if lt == "full_attention" else "D" for lt in self.layer_types
            ]
        if self.v_head_dim is None:
            self.v_head_dim = self.head_dim
        if self.num_nextn_predict_layers == 0 and isinstance(self.mtp_config, dict):
            self.num_nextn_predict_layers = int(self.mtp_config.get("n_layers", 1))

    def layer_specs(self) -> list[MistralLarge5LayerSpec]:
        use_dsa = self.index_topk is not None
        specs: list[MistralLarge5LayerSpec] = []
        for idx in range(self.num_hidden_layers):
            mixer = self.layer_types[idx]
            if not use_dsa or mixer != "full_attention":
                is_sparse = False
                has_indexer = False
            elif idx < len(self.index_topk_pattern):
                mode = self.index_topk_pattern[idx]
                is_sparse = mode in ("F", "S")
                has_indexer = mode == "F"
            else:
                is_sparse = True
                has_indexer = True
            specs.append(
                MistralLarge5LayerSpec(
                    layer_idx=idx,
                    mixer_type=mixer,
                    ffn_type=self.ffn_layer_types[idx],
                    use_sparse=is_sparse,
                    has_indexer=has_indexer,
                )
            )
        return specs

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TextConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in valid})


@dataclass
class ModelConfig:
    """Top-level configuration for Mistral Large 5 checkpoints (oQ2e/oQ3e/oQ4e or native params.json)."""

    text_config: TextConfig
    model_type: str = "mistral_large5"
    eos_token_id: int = 2
    quantization: dict[str, Any] | None = None

    @property
    def vocab_size(self) -> int:
        return self.text_config.vocab_size

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelConfig:
        if "text_config" in raw:
            text_cfg = TextConfig.from_dict(raw["text_config"])
            return cls(
                text_config=text_cfg,
                model_type=raw.get("model_type", "mistral_large5"),
                eos_token_id=int(raw.get("eos_token_id", text_cfg.eos_token_id)),
                quantization=raw.get("quantization") or raw.get("quantization_config"),
            )
        if "hybrid_layer_pattern" in raw and "gdp" in raw:
            return cls.from_mistral_params(raw)
        # Pure-text config dict
        text_cfg = TextConfig.from_dict(raw)
        return cls(
            text_config=text_cfg,
            model_type=raw.get("model_type", "mistral_large5"),
            eos_token_id=int(raw.get("eos_token_id", text_cfg.eos_token_id)),
            quantization=raw.get("quantization") or raw.get("quantization_config"),
        )

    @classmethod
    def from_mistral_params(cls, params: dict[str, Any]) -> ModelConfig:
        """Build a normalized ModelConfig directly from Mistral's official params.json."""
        pattern = params["hybrid_layer_pattern"]
        layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
        if len(pattern) != params["n_layers"]:
            raise ValueError(
                f"hybrid_layer_pattern has {len(pattern)} sublayers, expected {params['n_layers']}"
            )
        gdp = params["gdp"]
        decay = gdp.get("decay") or {}
        wide_res = params["residual"]["wide_residual"]
        moe = params["moe"]
        dsa = params.get("dsa") or {}
        index_topk_pattern: list[str] = []
        if dsa and dsa.get("topk"):
            sharing_str = dsa.get("sharing")
            if sharing_str is not None:
                sub_sharing = _expand_pattern(sharing_str.split(","), len(pattern))
                block_sharing = [
                    mode for mode, ch in zip(sub_sharing, pattern, strict=True) if ch in "M*"
                ]
                index_topk_pattern = [
                    {"full": "F", "shared": "S", "off": "D"}[mode] for mode in block_sharing
                ]
            else:
                index_topk_pattern = [
                    "F" if lt == "full_attention" else "D" for lt in layer_types
                ]
        renorm = moe.get("renorm_strategy", "NORMALIZED_SIGMOID")
        text_cfg = TextConfig(
            model_type="mistral_large5",
            vocab_size=int(params["vocab_size"]),
            hidden_size=int(params["dim"]),
            num_hidden_layers=len(layer_types),
            num_attention_heads=int(params["n_heads"]),
            num_key_value_heads=int(params["n_kv_heads"]),
            head_dim=int(params["head_dim"]),
            v_head_dim=params.get("v_head_dim") or int(params["head_dim"]),
            intermediate_size=int(params["hidden_dim"]),
            rms_norm_eps=float(params.get("norm_eps", 1e-5)),
            max_position_embeddings=int(params.get("max_position_embeddings", 1048576)),
            tie_word_embeddings=bool(params.get("tied_embeddings", False)),
            hybrid_layer_pattern=pattern,
            layer_types=layer_types,
            ffn_layer_types=ffn_layer_types,
            index_topk_pattern=index_topk_pattern,
            activation_tanh_clamp_scale=float(params.get("squared_relu_tanh_clamp_scale", 16.0)),
            num_residual_streams=int(wide_res["num_residuals"]),
            wide_residual_max_forget=float(wide_res["retention"]["max_forget"]),
            linear_num_key_heads=int(gdp["n_qk_heads"]),
            linear_num_value_heads=int(gdp["n_v_heads"]),
            linear_key_head_dim=int(gdp["qk_head_dim"]),
            linear_value_head_dim=int(gdp["v_head_dim"]),
            linear_conv_kernel_dim=int(gdp["conv_kernel_size"]),
            linear_num_householder=int(gdp["num_householder"]),
            linear_decay_lower_bound=decay.get("lower_bound"),
            n_routed_experts=int(moe["num_experts"]),
            num_experts_per_tok=int(moe["num_experts_per_tok"]),
            moe_intermediate_size=int(moe["expert_hidden_dim"]),
            moe_latent_size=int(moe["expert_latent_dim"]),
            n_shared_experts=int(moe.get("num_shared_experts", 1)),
            routed_scaling_factor=float(moe.get("routed_scale", 1.0)),
            use_load_balancing_bias=bool(moe.get("use_load_balancing_bias", True)),
            router_bias_space=str(moe.get("router_bias_space", "score")),
            scoring_func="sigmoid" if renorm == "NORMALIZED_SIGMOID" else "softmax",
            norm_topk_prob=renorm in ("NORMALIZED_SIGMOID", "WEIGHTS"),
            index_topk=int(dsa["topk"]) if dsa.get("topk") else None,
            index_n_heads=int(dsa.get("n_heads", 4)),
            index_head_dim=int(dsa.get("head_dim", 128)),
            indexer_norm_eps=float(dsa.get("norm_eps", 1e-6)),
            unemb_logits_in_fp32=bool(params.get("unemb_logits_in_fp32", True)),
            mtp_config=params.get("mtp"),
        )
        return cls(text_config=text_cfg, model_type="mistral_large5")
