# modeling_qwen3_probe.py

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

import logging
import sys
def setup_logger(name: str = __name__) -> logging.Logger:
    fmt = "%(asctime)s [%(levelname)s] [%(process)d:%(threadName)s] %(name)s: %(message)s"
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt))
    logger = logging.getLogger(name)
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logger.propagate = False  # avoid double logs if root has handlers
    return logger

logger = setup_logger()

@dataclass
class CausalLMOutputWithPastAndProbe(CausalLMOutputWithPast):
    probe_logits: Optional[torch.FloatTensor] = None
    probe_loss: Optional[torch.FloatTensor] = None

class Qwen3ProbeForCausalLM(Qwen3ForCausalLM):
    supports_packed_probe = True
    _auto_class = "AutoModelForCausalLM"
    def __init__(self, config):
        super().__init__(config)

        self.probe_head = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.ReLU(),              # 也可以换成 nn.ReLU()
            nn.Linear(128, 1),
        )
        if isinstance(self.probe_head, nn.Linear):
            _gen_device = "cpu" if self.probe_head.weight.device.type == "meta" else self.probe_head.weight.device
        else:
            _gen_device = "cpu" if next(self.probe_head.parameters()).device.type == "meta" else next(self.probe_head.parameters()).device
        _probe_gen = torch.Generator(device=_gen_device)
        _probe_gen.manual_seed(getattr(config, "probe_init_seed", 1234))

        for m in self.probe_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)   # 适合 GELU/ReLU 的通用选择
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        probe_labels: Optional[torch.Tensor] = None,
        early_exit: Optional[torch.Tensor] = None,
        probe_stop_token_num: int = -1,
        probe_stop_token_ids: Optional[list[int]] = [0, 3, 13, 30, 197, 198, 201, 271, 319, 568, 624, 936, 1773, 4292, 4894, 5267, 6313, 7810, 9338, 11319, 11843, 12947, 14085, 15087, 23586, 25046, 26126, 27275, 31716, 41295, 49964, 52402, 55807, 73594, 89478, 94280],
        **kwargs,
    ):
        return_dict = kwargs.pop("return_dict", self.config.use_return_dict)
        probe_padded_ids = kwargs.pop("probe_padded_input_ids", None)
        probe_padded_mask = kwargs.pop("probe_padded_attention_mask", None)
        if (probe_padded_ids is None) != (probe_padded_mask is None):
            raise ValueError("Packed probe requires both original input IDs and attention mask")

        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,  # force dict to make it easy to attach probe output
            **kwargs,
        )

        probe_logits_ = None
        probe_loss = None
        if kwargs.get('pad_zero_num', None) is not None:
            last_hidden = outputs.hidden_states[-1]
            packed_probe = probe_padded_ids is not None
            if packed_probe:
                input_ids = probe_padded_ids
                attention_mask = probe_padded_mask
                padded_to_packed = attention_mask.reshape(-1).long().cumsum(0) - 1

            active_probe_rows = None if early_exit is None else ~early_exit.bool().reshape(-1)

            def gather_probe_hidden(positions):
                if not packed_probe:
                    return last_hidden.gather(
                        1, positions.view(-1, 1, 1).expand(-1, 1, last_hidden.size(-1))
                    ).squeeze(1)
                rows = torch.arange(input_ids.shape[0], device=input_ids.device)
                valid = attention_mask[rows, positions].bool()
                active = torch.ones_like(valid) if active_probe_rows is None else active_probe_rows
                if torch.any(active & ~valid):
                    raise ValueError("A probe position selects padding in an active rollout")
                offsets = rows * input_ids.shape[1] + positions
                packed_positions = padded_to_packed[offsets].clamp_min(0)
                return last_hidden[0].index_select(0, packed_positions)

            if early_exit is not None:
                early_exit = ~(early_exit.bool())

            if attention_mask is not None:
                pad_zero_num = kwargs['pad_zero_num']
                if not torch.is_tensor(pad_zero_num):
                    pad_zero_num = torch.tensor(pad_zero_num, device=attention_mask.device)
                pad_zero_num = pad_zero_num.to(dtype=input_ids.dtype)
                if pad_zero_num.dim() == 0:
                    pad_zero_num = pad_zero_num.expand(attention_mask.shape[0])

                seq_len = attention_mask.shape[1] - pad_zero_num - 1
                seq_len = seq_len.clamp(min=0)

                stop_ids = None
                if probe_stop_token_ids:
                    stop_ids = probe_stop_token_ids
                    if isinstance(stop_ids[0], (list, tuple)):
                        flat_ids = []
                        for sub in stop_ids:
                            if sub is None:
                                continue
                            if isinstance(sub, (list, tuple)):
                                flat_ids.extend(sub)
                            else:
                                flat_ids.append(sub)
                        stop_ids = flat_ids
                    if not stop_ids:
                        stop_ids = None

                if stop_ids:
                    positions = torch.arange(attention_mask.shape[1], device=input_ids.device).view(1, -1)
                    prompt_len = attention_mask.sum(dim=-1).to(dtype=input_ids.dtype)
                    left_pad = attention_mask.shape[1] - pad_zero_num - prompt_len
                    max_pos = left_pad + prompt_len - 1
                    special_ids = torch.tensor(stop_ids, device=input_ids.device, dtype=input_ids.dtype)
                    special_mask = torch.isin(input_ids, special_ids)
                    valid_mask = attention_mask.bool() & (positions <= max_pos.unsqueeze(-1))
                    candidate_mask = special_mask & valid_mask
                    last_pos = positions.masked_fill(~candidate_mask, -1).max(dim=1).values
                    seq_len = torch.where(last_pos >= 0, last_pos, seq_len)

                probe_input = gather_probe_hidden(seq_len)  # [bs, hidden]
            else:
                raise NotImplementedError("attention_mask is required for probe when pad tokens exist.")
            if early_exit is not None:
                probe_input = probe_input[early_exit]

            if probe_stop_token_num > 0:
                if stop_ids:
                    if 'positions' not in locals():
                        positions = torch.arange(attention_mask.shape[1], device=input_ids.device).view(1, -1)
                        prompt_len = attention_mask.sum(dim=-1).to(dtype=input_ids.dtype)
                        left_pad = attention_mask.shape[1] - pad_zero_num - prompt_len

                    effective_len = torch.clamp(prompt_len - 1, max=probe_stop_token_num, min=0)
                    max_pos = left_pad + effective_len
                    special_ids = torch.tensor(stop_ids, device=input_ids.device, dtype=input_ids.dtype)
                    special_mask = torch.isin(input_ids, special_ids)
                    valid_mask = attention_mask.bool() & (positions <= max_pos.unsqueeze(-1))
                    candidate_mask = special_mask & valid_mask
                    last_pos = positions.masked_fill(~candidate_mask, -1).max(dim=1).values
                    stop_pos = torch.where(last_pos >= 0, last_pos, seq_len)
                else:
                    start_pos = attention_mask.sum(dim=-1) - 1 + pad_zero_num
                    effective_len = attention_mask.sum(dim=-1) - 1
                    effective_len = torch.clamp(effective_len, max=probe_stop_token_num, min=0)
                    stop_pos = attention_mask.shape[1] - start_pos + effective_len - 1

                stop_probe = gather_probe_hidden(stop_pos)
                if early_exit is not None:
                    stop_probe = stop_probe[early_exit]
                probe_input = torch.cat([stop_probe, probe_input], dim=0)

            probe_input = probe_input.detach()        # 不让 probe_loss 回传到 backbone

            probe_logits = self.probe_head(probe_input).squeeze(-1)  # [bs]
            probe_logits_ = torch.sigmoid(probe_logits)

            if probe_labels is not None:
                probe_labels = probe_labels.float().view(-1)
                if early_exit is not None:
                    probe_labels = probe_labels[early_exit]
                if probe_labels.shape[0] <= 0:
                    probe_loss = None
                else:
                    if probe_stop_token_num > 0:
                        probe_labels = torch.cat([probe_labels, probe_labels], dim=0)
                    probe_loss = F.binary_cross_entropy_with_logits(
                        probe_logits.view(-1),
                        probe_labels,
                    )
            else:
                probe_loss = None

        if not return_dict:
            return outputs.to_tuple() + (probe_logits_, probe_loss)

        return CausalLMOutputWithPastAndProbe(
            loss=outputs.loss,
            logits=outputs.logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            probe_logits=probe_logits_,
            probe_loss=probe_loss,
        )
