# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only Qwen3 model compatible with HuggingFace weights."""
from collections.abc import Iterable
from typing import Any, Optional, Union

import torch
from torch import nn
from transformers import Qwen3Config

from vllm.attention import Attention, AttentionType
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (QKVParallelLinear,
                                               RowParallelLinear)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.sampling_metadata import SamplingMetadata
from vllm.sequence import IntermediateTensors

from .interfaces import SupportsEagle3, SupportsLoRA, SupportsPP
# from .qwen2 import Qwen2MLP as Qwen3MLP
# from .qwen2 import Qwen2Model
from .qwen3 import Qwen3Model
from .utils import (AutoWeightsLoader, PPMissingLayer, extract_layer_index,
                    maybe_prefix)

logger = init_logger(__name__)


class Qwen3ProbeForCausalLM(nn.Module, SupportsLoRA, SupportsPP, SupportsEagle3):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        lora_config = vllm_config.lora_config

        self.config = config
        self.lora_config = lora_config

        self.quant_config = quant_config
        self.model = Qwen3Model(vllm_config=vllm_config,
                                prefix=maybe_prefix(prefix, "model"))

        if get_pp_group().is_last_rank:
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(config.vocab_size,
                                              config.hidden_size,
                                              quant_config=quant_config,
                                              prefix=maybe_prefix(
                                                  prefix, "lm_head"))
            # NEW
            # self.probe_head = nn.Linear(config.hidden_size, 1, bias=True)
            self.probe_head = nn.Sequential(
                nn.Linear(config.hidden_size, 128),
                nn.ReLU(),              # 也可以换成 nn.ReLU()
                nn.Linear(128, 1),
            )
        else:
            self.lm_head = PPMissingLayer()
            # NEW
            self.probe_head = PPMissingLayer()

        # NEW
        if isinstance(self.probe_head, nn.Linear):
            probe_seed = getattr(config, "probe_init_seed", 1234)

            if isinstance(self.probe_head, nn.Linear):
                gen_device = "cpu" if self.probe_head.weight.device.type == "meta" else self.probe_head.weight.device
            else:
                gen_device = "cpu" if next(self.probe_head.parameters()).device.type == "meta" else next(self.probe_head.parameters()).device
            # gen_device = "cpu" if self.probe_head.weight.device.type == "meta" else self.probe_head.weight.device
            probe_gen = torch.Generator(device=gen_device)
            probe_gen.manual_seed(probe_seed)
            init_std = getattr(config, "initializer_range", None)

            for m in self.probe_head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)   # 适合 GELU/ReLU 的通用选择
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            # if init_std is not None:
            #     nn.init.zeros_(self.probe_head.weight)
            #     # nn.init.normal_(self.probe_head.weight, mean=0.0, std=init_std, generator=probe_gen)
            # else:
            #     # nn.init.xavier_uniform_(self.probe_head.weight, generator=probe_gen)
            #     nn.init.zeros_(self.probe_head.weight)
            # if self.probe_head.bias is not None:
            #     nn.init.zeros_(self.probe_head.bias)

            for p in self.probe_head.parameters():
                p.requires_grad = False

        self.logits_processor = LogitsProcessor(config.vocab_size)

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.aux_hidden_state_layers = layers

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        num_layers = len(self.model.layers)
        return (2, num_layers // 2, num_layers - 3)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, IntermediateTensors]:
        hidden_states = self.model(input_ids, positions, intermediate_tensors,
                                   inputs_embeds)
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> Optional[torch.Tensor]:
        logits = self.logits_processor(self.lm_head, hidden_states,
                                       sampling_metadata)
        return logits

    # NEW
    def compute_probe_logits(
        self,
        hidden_states: torch.Tensor,
        sampling_metadata: Optional[SamplingMetadata] = None,
    ) -> Optional[torch.Tensor]:
        # 只有最后一个 pipeline rank 有真实的 probe_head
        if isinstance(self.probe_head, PPMissingLayer):
            return None
        ret = torch.sigmoid(self.probe_head(hidden_states))
        # 通常 hidden_states 传的是每个序列最后一个 token 的 hidden: [N, hidden_size]
        return ret

    def load_weights(self, weights: Iterable[tuple[str,
                                                   torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=(["lm_head."]
                           if self.config.tie_word_embeddings else None),
        )
        return loader.load_weights(weights)
