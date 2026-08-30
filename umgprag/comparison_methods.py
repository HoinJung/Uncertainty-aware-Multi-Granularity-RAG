from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys

from .data import format_context, item_text_for_reader, load_summaries


CONTEXT_METHOD_RETRIEVAL_SOURCE = {
    "summarized_rag": "standard_rag",
    "longllmlingua": "standard_rag",
    "ms_poe": "standard_rag",
    "ms_poe_fixed": "standard_rag",
    "pine": "standard_rag",
    "replug": "standard_rag",
    "lightrag": "lightrag",
}


def retrieval_source_method(method: str) -> str:
    return CONTEXT_METHOD_RETRIEVAL_SOURCE.get(method, method)


def retrieved_to_prompt_list(retrieved: list[dict]) -> list[str]:
    prompt_list = []
    for row in retrieved:
        doc_id = row.get("doc_id", "")
        title = row.get("title", "")
        text = row.get("text", "")
        if title:
            prompt_list.append(f"[Document {doc_id}]\n{title}\n{text}")
        else:
            prompt_list.append(f"[Document {doc_id}]\n{text}")
    return prompt_list


@dataclass
class ComparisonContextBuilder:
    dataset: str
    cache_dir: str | Path = "database_cache"
    llmlingua_model: str = ""
    llmlingua_device: str = ""
    llmlingua_torch_dtype: str = "bfloat16"
    llmlingua_rate: float = 0.55
    llmlingua_dynamic_ratio: float = 0.3
    llmlingua_context_budget: str = "+100"

    def __post_init__(self) -> None:
        self._llmlingua: Any | None = None
        self._summaries: dict[str, str] | None = None

    def build(self, method: str, question: str, retrieved: list[dict]) -> str | None:
        if not retrieved:
            return None
        if method == "summarized_rag":
            return self._summary_context(retrieved)
        if method == "longllmlingua":
            return self._longllmlingua_context(question, retrieved)
        if method in {"ms_poe", "ms_poe_fixed", "pine", "lightrag"}:
            return format_context(retrieved)
        return format_context(retrieved)

    def _summary_context(self, retrieved: list[dict]) -> str:
        if self._summaries is None:
            self._summaries = load_summaries(self.cache_dir, self.dataset)
        summarized = []
        for row in retrieved:
            nr = dict(row)
            nr["text"] = item_text_for_reader(nr, summaries=self._summaries)
            summarized.append(nr)
        return format_context(summarized)

    def _ensure_llmlingua(self):
        if self._llmlingua is not None:
            return self._llmlingua
        try:
            from llmlingua import PromptCompressor
            import torch
        except Exception as exc:
            raise RuntimeError(
                "LongLLMLingua requires the optional `llmlingua` package. Install it in the comparison "
                "environment with `pip install llmlingua`."
            ) from exc

        kwargs = {}
        if self.llmlingua_model:
            kwargs["model_name"] = self.llmlingua_model
            if "llmlingua-2" in self.llmlingua_model:
                kwargs["use_llmlingua2"] = True
        else:
            kwargs["model_name"] = "NousResearch/Llama-2-7b-hf"
        if self.llmlingua_device:
            kwargs["device_map"] = self.llmlingua_device
        dtype_map = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(str(self.llmlingua_torch_dtype).lower())
        if torch_dtype is not None:
            kwargs["model_config"] = {"torch_dtype": torch_dtype}
        self._llmlingua = PromptCompressor(**kwargs)
        self._llmlingua.model = LongLLMLinguaModelWrapper(self._llmlingua.model)
        return self._llmlingua

    def _longllmlingua_context(self, question: str, retrieved: list[dict]) -> str:
        compressor = self._ensure_llmlingua()
        prompt_list = retrieved_to_prompt_list(retrieved)
        compressed = compressor.compress_prompt(
            context=prompt_list,
            instruction="",
            question=question,
            rate=self.llmlingua_rate,
            condition_in_question="after_condition",
            reorder_context="sort_based_on_metric",
            dynamic_context_compression_ratio=self.llmlingua_dynamic_ratio,
            context_budget=self.llmlingua_context_budget,
            rank_method="longllmlingua",
        )
        if isinstance(compressed, dict):
            return str(compressed.get("compressed_prompt") or compressed.get("prompt") or "")
        return str(compressed)


class LongLLMLinguaModelWrapper:
    def __init__(self, model):
        self._model = model

    def __call__(self, *args, **kwargs):
        from transformers.cache_utils import DynamicCache

        if "past_key_values" in kwargs and isinstance(kwargs["past_key_values"], list):
            legacy_cache = tuple(kwargs["past_key_values"])
            if hasattr(DynamicCache, "from_legacy_cache"):
                kwargs["past_key_values"] = DynamicCache.from_legacy_cache(legacy_cache)
            else:
                kwargs["past_key_values"] = DynamicCache(legacy_cache)
        out = self._model(*args, **kwargs)
        if hasattr(out, "past_key_values"):
            past_key_values = out.past_key_values
            if hasattr(past_key_values, "to_legacy_cache"):
                past_key_values = past_key_values.to_legacy_cache()
            if past_key_values is not None:
                out.past_key_values = [
                    (layer[0], layer[1]) if isinstance(layer, (list, tuple)) and len(layer) >= 2 else layer
                    for layer in past_key_values
                ]
        return out

    def __getattr__(self, name):
        return getattr(self._model, name)


class PineGenerator:
    def __init__(self, generator: str, device: str, repo_path: str | Path = "external/PINE"):
        self.generator = generator
        self.torch = None
        if generator == "llama":
            self._init_transformers("meta-llama/Llama-3.2-3B-Instruct", device)
        elif generator == "qwen":
            self._init_transformers("Qwen/Qwen2.5-3B-Instruct", device)
        else:
            raise ValueError(f"Unknown generator for PINE: {generator}")

    def _init_transformers(self, model_id: str, device: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if getattr(self.tokenizer, "pad_token_id", None) is None and getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float16 if torch.cuda.is_available() and device != "cpu" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map={"": 0} if device != "cpu" else None,
        )
        if device == "cpu":
            self.model.to("cpu")
        if getattr(self.tokenizer, "pad_token_id", None) is not None:
            self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id
        self.model.eval()

    def _encode_pine_prompt(self, question: str, retrieved: list[dict]) -> dict:
        prefix = (
            "You are a factoid QA assistant. Use the context to answer.\n"
            "Return ONLY the answer as a short phrase; no sentences, no punctuation.\n\n"
            "Context:\n"
        )
        context_segments = retrieved_to_prompt_list(retrieved)
        suffix = f"\n\nQuestion: {question}\n\nAnswer:"
        encoded = self.tokenizer(prefix, add_special_tokens=True)
        input_ids = list(encoded["input_ids"])
        attention_mask = list(encoded["attention_mask"])
        position_ids = list(range(len(input_ids)))

        segment_ids = []
        for text in context_segments:
            seg = self.tokenizer(text, add_special_tokens=False)
            segment_ids.append(list(seg["input_ids"]))
        invariant_total = sum(len(ids) for ids in segment_ids)
        doc_start = position_ids[-1] + 1 if position_ids else 0
        end_position = doc_start + invariant_total
        for ids in segment_ids:
            text_len = len(ids)
            input_ids.extend(ids)
            attention_mask.extend([1] * text_len)
            position_ids.extend(range(end_position - text_len, end_position))

        suffix_encoded = self.tokenizer(suffix, add_special_tokens=False)
        suffix_ids = list(suffix_encoded["input_ids"])
        suffix_start = (position_ids[-1] + 1) if position_ids else 0
        input_ids.extend(suffix_ids)
        attention_mask.extend([1] * len(suffix_ids))
        position_ids.extend(range(suffix_start, suffix_start + len(suffix_ids)))

        return {
            "input_ids": self.torch.tensor([input_ids], dtype=self.torch.long, device=self.model.device),
            "attention_mask": self.torch.tensor([attention_mask], dtype=self.torch.long, device=self.model.device),
            "position_ids": self.torch.tensor([position_ids], dtype=self.torch.long, device=self.model.device),
        }

    def generate(self, question: str, retrieved: list[dict]) -> str:
        inputs = self._encode_pine_prompt(question, retrieved)
        generate_kwargs = {"max_new_tokens": 50}
        if self.tokenizer.pad_token_id is not None:
            generate_kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        with self.torch.no_grad():
            output = self.model.generate(**inputs, **generate_kwargs)
        text = self.tokenizer.decode(output[0], skip_special_tokens=True)
        if "Answer:" in text:
            text = text.rsplit("Answer:", 1)[-1]
        return text.strip().split("\n")[0].strip() or "unknown"


class ReplugGenerator:
    def __init__(
        self,
        generator: str,
        device: str,
        temperature: float = 0.1,
        max_new_tokens: int = 50,
        max_input_tokens: int = 0,
    ):
        self.generator = generator
        self.temperature = max(float(temperature), 1e-6)
        self.max_new_tokens = int(max_new_tokens)
        self.max_input_tokens = int(max_input_tokens)
        self.torch = None
        if generator == "llama":
            self._init_transformers("meta-llama/Llama-3.2-3B-Instruct", device)
        elif generator == "qwen":
            self._init_transformers("Qwen/Qwen2.5-3B-Instruct", device)
        else:
            raise ValueError(f"Unknown generator for REPLUG: {generator}")

    def _init_transformers(self, model_id: str, device: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if getattr(self.tokenizer, "pad_token_id", None) is None and getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        dtype = "auto" if self.generator == "qwen" else (torch.float16 if torch.cuda.is_available() and device != "cpu" else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map={"": 0} if device != "cpu" else None,
        )
        if device == "cpu":
            self.model.to("cpu")
        if getattr(self.tokenizer, "pad_token_id", None) is not None:
            self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id
        self.model.eval()

    def _prompt(self, question: str, doc_text: str) -> str:
        user = (
            "You are a factoid QA assistant. Use the context to answer.\n"
            "Return ONLY the answer as a short phrase; no sentences, no punctuation.\n\n"
            f"Context:\n{doc_text}\n\nQuestion: {question}\n\nAnswer:"
        )
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user},
        ]
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return f"{messages[0]['content']}\n\n{user}"

    def _weights(self, retrieved: list[dict]):
        scores = []
        for idx, row in enumerate(retrieved):
            raw = row.get("score")
            try:
                value = float(raw)
            except (TypeError, ValueError):
                value = -float(idx)
            scores.append(value)
        if not scores:
            scores = [0.0]
        tensor = self.torch.tensor(scores, dtype=self.torch.float32, device=self.model.device)
        if not self.torch.isfinite(tensor).all() or float((tensor.max() - tensor.min()).abs().item()) < 1e-12:
            return self.torch.ones_like(tensor) / max(int(tensor.numel()), 1)
        return self.torch.softmax(tensor / self.temperature, dim=0)

    def generate(self, question: str, retrieved: list[dict]) -> str:
        docs = retrieved_to_prompt_list(retrieved) if retrieved else [""]
        prompts = [self._prompt(question, doc) for doc in docs]
        max_length = self.max_input_tokens if self.max_input_tokens > 0 else None
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=max_length is not None,
            max_length=max_length,
        ).to(self.model.device)
        weights = self._weights(retrieved[: len(prompts)])
        generated = []
        eos_ids = self.tokenizer.eos_token_id
        if eos_ids is None:
            eos_set = set()
        elif isinstance(eos_ids, (list, tuple, set)):
            eos_set = {int(x) for x in eos_ids}
        else:
            eos_set = {int(eos_ids)}

        attention_mask = inputs.get("attention_mask")
        input_ids = inputs["input_ids"]
        past_key_values = None
        next_logits = None
        with self.torch.no_grad():
            for step in range(max(self.max_new_tokens, 1)):
                if step == 0:
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
                else:
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                past_key_values = outputs.past_key_values
                next_logits = outputs.logits[:, -1, :]
                probs = self.torch.softmax(next_logits.float(), dim=-1)
                fused = (weights[:, None] * probs).sum(dim=0)
                next_token = int(self.torch.argmax(fused).item())
                if next_token in eos_set:
                    break
                generated.append(next_token)
                input_ids = self.torch.full(
                    (len(prompts), 1),
                    next_token,
                    dtype=self.torch.long,
                    device=self.model.device,
                )
                ones = self.torch.ones((len(prompts), 1), dtype=attention_mask.dtype, device=self.model.device)
                attention_mask = self.torch.cat([attention_mask, ones], dim=-1)

        if not generated and next_logits is not None:
            next_token = int(self.torch.argmax((weights[:, None] * self.torch.softmax(next_logits.float(), dim=-1)).sum(dim=0)).item())
            generated = [] if next_token in eos_set else [next_token]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return text.strip().split("\n")[0].strip() or "unknown"


class MsPoeQwen2Attention:
    def __init__(
        self,
        base_attention,
        compress_ratio_min: float,
        compress_ratio_max: float,
        head_type: str,
    ):
        import torch
        import torch.nn as nn

        class _Attention(nn.Module):
            def __init__(self, base, min_ratio, max_ratio, head_type_value):
                super().__init__()
                self.config = base.config
                self.layer_idx = getattr(base, "layer_idx", None)
                self.q_proj = base.q_proj
                self.k_proj = base.k_proj
                self.v_proj = base.v_proj
                self.o_proj = base.o_proj
                self.num_heads = int(getattr(base, "num_heads", getattr(self.config, "num_attention_heads")))
                self.num_key_value_heads = int(
                    getattr(base, "num_key_value_heads", getattr(self.config, "num_key_value_heads", self.num_heads))
                )
                self.num_key_value_groups = int(
                    getattr(base, "num_key_value_groups", max(1, self.num_heads // self.num_key_value_heads))
                )
                self.head_dim = int(
                    getattr(
                        base,
                        "head_dim",
                        getattr(self.config, "head_dim", int(getattr(self.config, "hidden_size") // self.num_heads)),
                    )
                )
                self.attention_dropout = getattr(base, "attention_dropout", getattr(self.config, "attention_dropout", 0.0))
                self.scaling = getattr(base, "scaling", self.head_dim**-0.5)
                self.sliding_window = getattr(base, "sliding_window", getattr(self.config, "sliding_window", None))
                self.min_ratio = float(min_ratio)
                self.max_ratio = float(max_ratio)
                self.head_type = head_type_value or ""
                self.enable_head_metrics = True
                self.head_order = None
                inv_freq = 1.0 / (
                    float(getattr(self.config, "rope_theta", 1000000.0))
                    ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
                )
                self.register_buffer("inv_freq", inv_freq, persistent=False)

            def _ratios(self, count, device, dtype):
                indices = torch.arange(count, device=device, dtype=dtype)
                ratios = self.min_ratio + (self.max_ratio - self.min_ratio) * (indices / max(count, 1))
                if self.head_order is not None and int(self.head_order.numel()) == count:
                    ratios = ratios[self.head_order.to(device=device)]
                elif self.head_type == "normal":
                    ratios = torch.flip(ratios, dims=[0])
                return ratios.clamp(min=1e-6)

            def _calculate_head_order(self, query_states, key_states, attention_mask):
                from transformers.models.qwen2.modeling_qwen2 import repeat_kv

                if self.head_type == "normal":
                    return torch.arange(
                        self.num_heads - 1,
                        -1,
                        -1,
                        device=query_states.device,
                        dtype=torch.long,
                    )
                key_states_full = repeat_kv(key_states, self.num_key_value_groups)
                attn_weights = torch.matmul(query_states, key_states_full.transpose(2, 3)) * self.scaling
                if attention_mask is not None:
                    attn_weights = attn_weights + attention_mask
                attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
                average = attn_weights.mean(dim=-1, keepdim=True)
                outlier = -((attn_weights > 3 * average).float().mean(dim=-1)[..., -1])
                if outlier.ndim == 2:
                    outlier = outlier.mean(dim=0)
                return outlier.argsort().to(device=query_states.device, dtype=torch.long)

            def _rope(self, x, position_ids, ratios):
                from transformers.models.qwen2.modeling_qwen2 import rotate_half

                pos = position_ids.to(x.device).float()
                scaled_pos = pos[:, None, :] / ratios[None, :, None]
                inv = self.inv_freq.to(device=x.device, dtype=torch.float32)
                freqs = torch.einsum("bhs,d->bhsd", scaled_pos.float(), inv)
                emb = torch.cat((freqs, freqs), dim=-1).to(dtype=x.dtype)
                cos = emb.cos()
                sin = emb.sin()
                return (x * cos) + (rotate_half(x) * sin)

            def forward(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values=None,
                cache_position=None,
                **kwargs,
            ):
                from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward

                position_ids = kwargs.get("position_ids")
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, self.head_dim)
                query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                if position_ids is None:
                    if cache_position is None:
                        cache_position = torch.arange(
                            query_states.shape[-2],
                            device=query_states.device,
                            dtype=torch.long,
                        )
                    position_ids = cache_position.unsqueeze(0).expand(query_states.shape[0], -1)
                if self.enable_head_metrics and self.head_order is None and query_states.shape[-2] > 1:
                    self.head_order = self._calculate_head_order(query_states, key_states, attention_mask)
                    self.enable_head_metrics = False
                q_ratios = self._ratios(self.num_heads, query_states.device, torch.float32)
                k_ratios = q_ratios[:: self.num_key_value_groups][: self.num_key_value_heads]
                query_states = self._rope(query_states, position_ids, q_ratios)
                key_states = self._rope(key_states, position_ids, k_ratios)

                if past_key_values is not None:
                    cache_kwargs = {"cache_position": cache_position}
                    key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

                attn_output, attn_weights = eager_attention_forward(
                    self,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    sliding_window=self.sliding_window,
                    **kwargs,
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                attn_output = self.o_proj(attn_output)
                return attn_output, attn_weights

        self.module = _Attention(base_attention, compress_ratio_min, compress_ratio_max, head_type)


class MsPoeLlamaAttention:
    def __init__(
        self,
        base_attention,
        compress_ratio_min: float,
        compress_ratio_max: float,
        head_type: str,
    ):
        import torch
        import torch.nn as nn

        class _Attention(nn.Module):
            def __init__(self, base, min_ratio, max_ratio, head_type_value):
                super().__init__()
                self.config = base.config
                self.layer_idx = getattr(base, "layer_idx", None)
                self.q_proj = base.q_proj
                self.k_proj = base.k_proj
                self.v_proj = base.v_proj
                self.o_proj = base.o_proj
                self.num_heads = int(getattr(base, "num_heads", getattr(self.config, "num_attention_heads")))
                self.num_key_value_heads = int(
                    getattr(base, "num_key_value_heads", getattr(self.config, "num_key_value_heads", self.num_heads))
                )
                self.num_key_value_groups = int(
                    getattr(base, "num_key_value_groups", max(1, self.num_heads // self.num_key_value_heads))
                )
                self.head_dim = int(
                    getattr(
                        base,
                        "head_dim",
                        getattr(self.config, "head_dim", int(getattr(self.config, "hidden_size") // self.num_heads)),
                    )
                )
                self.attention_dropout = getattr(base, "attention_dropout", getattr(self.config, "attention_dropout", 0.0))
                self.scaling = getattr(base, "scaling", self.head_dim**-0.5)
                self.min_ratio = float(min_ratio)
                self.max_ratio = float(max_ratio)
                self.head_type = head_type_value or ""
                self.enable_head_metrics = True
                self.head_order = None
                inv_freq = 1.0 / (
                    float(getattr(self.config, "rope_theta", 500000.0))
                    ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
                )
                self.register_buffer("inv_freq", inv_freq, persistent=False)

            def _ratios(self, count, device, dtype):
                indices = torch.arange(count, device=device, dtype=dtype)
                ratios = self.min_ratio + (self.max_ratio - self.min_ratio) * (indices / max(count, 1))
                if self.head_order is not None and int(self.head_order.numel()) == count:
                    ratios = ratios[self.head_order.to(device=device)]
                elif self.head_type == "normal":
                    ratios = torch.flip(ratios, dims=[0])
                return ratios.clamp(min=1e-6)

            def _calculate_head_order(self, query_states, key_states, attention_mask):
                from transformers.models.llama.modeling_llama import repeat_kv

                if self.head_type == "normal":
                    return torch.arange(
                        self.num_heads - 1,
                        -1,
                        -1,
                        device=query_states.device,
                        dtype=torch.long,
                    )
                key_states_full = repeat_kv(key_states, self.num_key_value_groups)
                attn_weights = torch.matmul(query_states, key_states_full.transpose(2, 3)) * self.scaling
                if attention_mask is not None:
                    attn_weights = attn_weights + attention_mask
                attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
                average = attn_weights.mean(dim=-1, keepdim=True)
                outlier = -((attn_weights > 3 * average).float().mean(dim=-1)[..., -1])
                if outlier.ndim == 2:
                    outlier = outlier.mean(dim=0)
                return outlier.argsort().to(device=query_states.device, dtype=torch.long)

            def _rope(self, x, position_ids, ratios):
                from transformers.models.llama.modeling_llama import rotate_half

                pos = position_ids.to(x.device).float()
                scaled_pos = pos[:, None, :] / ratios[None, :, None]
                inv = self.inv_freq.to(device=x.device, dtype=torch.float32)
                freqs = torch.einsum("bhs,d->bhsd", scaled_pos.float(), inv)
                emb = torch.cat((freqs, freqs), dim=-1).to(dtype=x.dtype)
                cos = emb.cos()
                sin = emb.sin()
                return (x * cos) + (rotate_half(x) * sin)

            def forward(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values=None,
                cache_position=None,
                **kwargs,
            ):
                from transformers.models.llama.modeling_llama import eager_attention_forward

                position_ids = kwargs.get("position_ids")
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, self.head_dim)
                query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                if position_ids is None:
                    if cache_position is None:
                        cache_position = torch.arange(
                            query_states.shape[-2],
                            device=query_states.device,
                            dtype=torch.long,
                        )
                    position_ids = cache_position.unsqueeze(0).expand(query_states.shape[0], -1)
                if self.enable_head_metrics and self.head_order is None and query_states.shape[-2] > 1:
                    self.head_order = self._calculate_head_order(query_states, key_states, attention_mask)
                    self.enable_head_metrics = False
                q_ratios = self._ratios(self.num_heads, query_states.device, torch.float32)
                k_ratios = q_ratios[:: self.num_key_value_groups][: self.num_key_value_heads]
                query_states = self._rope(query_states, position_ids, q_ratios)
                key_states = self._rope(key_states, position_ids, k_ratios)

                if past_key_values is not None:
                    cache_kwargs = {"cache_position": cache_position}
                    key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

                attn_output, attn_weights = eager_attention_forward(
                    self,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    **kwargs,
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                attn_output = self.o_proj(attn_output)
                return attn_output, attn_weights

        self.module = _Attention(base_attention, compress_ratio_min, compress_ratio_max, head_type)


class MsPoeGenerator:
    def __init__(
        self,
        generator: str,
        device: str,
        repo_path: str | Path = "external/Ms-PoE",
        impl: str = "bair_position_hook",
        apply_layers: str = "",
        head_type: str = "",
        compress_ratio_min: float = 1.2,
        compress_ratio_max: float = 1.8,
        min_prompt_tokens: int = 8192,
        cache_dir: str | None = None,
    ):
        self.generator = generator
        if generator == "qwen":
            self._init_transformer_rope_port(
                model_id="Qwen/Qwen2.5-3B-Instruct",
                attention_wrapper=MsPoeQwen2Attention,
                device=device,
                impl=impl,
                apply_layers=apply_layers,
                head_type=head_type,
                compress_ratio_min=compress_ratio_min,
                compress_ratio_max=compress_ratio_max,
                min_prompt_tokens=min_prompt_tokens,
            )
            return
        if generator == "llama":
            self._init_transformer_rope_port(
                model_id="meta-llama/Llama-3.2-3B-Instruct",
                attention_wrapper=MsPoeLlamaAttention,
                device=device,
                impl=impl,
                apply_layers=apply_layers,
                head_type=head_type,
                compress_ratio_min=compress_ratio_min,
                compress_ratio_max=compress_ratio_max,
                min_prompt_tokens=min_prompt_tokens,
            )
            return
        raise ValueError(f"Unknown generator for Ms-PoE: {generator}")

    def _init_transformer_rope_port(
        self,
        model_id: str,
        attention_wrapper,
        device: str,
        impl: str,
        apply_layers: str,
        head_type: str,
        compress_ratio_min: float,
        compress_ratio_max: float,
        min_prompt_tokens: int,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if model_id.startswith("Qwen/"):
            dtype = "auto"
        else:
            dtype = torch.float16 if torch.cuda.is_available() and device != "cpu" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map={"": 0} if device != "cpu" else None,
        )
        if device == "cpu":
            self.model.to("cpu")
        self.config = self.model.config
        self.mspoe_impl = impl
        self.mspoe_scaling = (float(compress_ratio_min) + float(compress_ratio_max)) / 2.0
        self.mspoe_min_prompt_tokens = max(0, int(min_prompt_tokens))
        self.last_mspoe_applied = False
        self.last_prompt_tokens = 0
        self._mspoe_hook_handle = None
        self._mspoe_attention_layers: list[Any] = []
        if impl == "headwise_rope":
            layers = list(getattr(getattr(self.model, "model", None), "layers", []) or [])
            apply_layer_idxs = self._parse_apply_layers(apply_layers, len(layers))
            for layer_idx in apply_layer_idxs:
                if layer_idx < 0 or layer_idx >= len(layers):
                    continue
                base_attention = getattr(layers[layer_idx], "self_attn", None)
                if base_attention is None:
                    continue
                wrapped = attention_wrapper(
                    base_attention,
                    compress_ratio_min=compress_ratio_min,
                    compress_ratio_max=compress_ratio_max,
                    head_type=head_type,
                ).module
                wrapped.to(device=self.model.device, dtype=next(base_attention.parameters()).dtype)
                layers[layer_idx].self_attn = wrapped
                self._mspoe_attention_layers.append(wrapped)
            if not self._mspoe_attention_layers:
                raise RuntimeError("Ms-PoE headwise_rope could not replace any self-attention layers.")
        elif impl != "bair_position_hook":
            raise ValueError(f"Unknown Ms-PoE implementation: {impl}")
        if self.tokenizer.pad_token_id is not None:
            self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id
        self.model.generation_config.do_sample = False
        self.model.generation_config.max_new_tokens = 50
        self.model.eval()

    @staticmethod
    def _parse_apply_layers(raw: str, n_layers: int) -> list[int]:
        if raw.strip():
            return [int(x) for x in raw.split(",") if x.strip()]
        start = 2 if n_layers > 4 else 0
        return list(range(start, n_layers))

    @staticmethod
    def _default_apply_layers(model_id: str) -> str:
        try:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(model_id)
            n_layers = int(getattr(config, "num_hidden_layers", 32))
        except Exception:
            n_layers = 32
        start = 2 if n_layers > 4 else 0
        return ",".join(str(i) for i in range(start, n_layers))

    def _build_position_ids(self, inputs) -> Any:
        attention_mask = inputs.get("attention_mask")
        input_ids = inputs.get("input_ids")
        if attention_mask is not None:
            pos = attention_mask.long().cumsum(dim=-1) - 1
            return pos.masked_fill(attention_mask.long() == 0, 0)
        return self.torch.arange(input_ids.shape[1], device=input_ids.device, dtype=self.torch.long).unsqueeze(0)

    def _position_hook_target(self):
        if hasattr(self.model, "model"):
            return self.model.model
        return self.model

    def _apply_position_hook(self):
        if self._mspoe_attention_layers:
            return None
        if abs(float(self.mspoe_scaling) - 1.0) < 1e-12:
            return None
        target = self._position_hook_target()
        target._mspoe_delta = 0

        def pre_forward_hook(module, args, kwargs):
            pos_ids = kwargs.get("position_ids")
            if pos_ids is None:
                return args, kwargs
            pos_ids = pos_ids.clone()
            if pos_ids.shape[-1] > 1:
                scaled_pos = (pos_ids.float() / float(self.mspoe_scaling)).long()
                module._mspoe_delta = int(pos_ids[0, -1].item() - scaled_pos[0, -1].item())
                kwargs["position_ids"] = scaled_pos
            else:
                kwargs["position_ids"] = pos_ids - int(getattr(module, "_mspoe_delta", 0))
            return args, kwargs

        return target.register_forward_pre_hook(pre_forward_hook, with_kwargs=True)

    def _reset_attention_state(self) -> None:
        for module in self._mspoe_attention_layers:
            if hasattr(module, "enable_head_metrics"):
                module.enable_head_metrics = True
            if hasattr(module, "head_order"):
                module.head_order = None

    def generate(self, question: str, context: str | None) -> str:
        user = (
            "You are a factoid QA assistant. Use the context to answer.\n"
            "Return ONLY the answer as a short phrase; no sentences, no punctuation.\n\n"
            f"Context:\n{context or ''}\n\nQuestion: {question}\n\nAnswer:"
        )
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user},
        ]
        try:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = f"{messages[0]['content']}\n\n{user}"
        inputs = self.tokenizer([text], return_tensors="pt", truncation=True, max_length=self.config.max_position_embeddings)
        inputs = inputs.to(self.model.device)
        self.last_prompt_tokens = int(inputs.input_ids.shape[-1])
        should_apply_mspoe = (
            bool(self._mspoe_attention_layers)
            or self.last_prompt_tokens >= int(getattr(self, "mspoe_min_prompt_tokens", 0))
        )
        self.last_mspoe_applied = bool(should_apply_mspoe)
        if should_apply_mspoe:
            inputs["position_ids"] = self._build_position_ids(inputs)
        generate_kwargs = {"max_new_tokens": 50, "use_cache": True}
        if self.tokenizer.pad_token_id is not None:
            generate_kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        self._reset_attention_state()
        hook_handle = self._apply_position_hook() if should_apply_mspoe else None
        try:
            with self.torch.no_grad():
                output = self.model.generate(**inputs, **generate_kwargs)
        finally:
            if hook_handle is not None:
                hook_handle.remove()
            self._reset_attention_state()
        gen_only = [out[len(inp) :] for inp, out in zip(inputs.input_ids, output)]
        response = self.tokenizer.batch_decode(gen_only, skip_special_tokens=True)[0]
        return response.strip().split("\n")[0].strip() or "unknown"
