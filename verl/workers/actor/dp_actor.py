# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""
Single Process Actor
"""

import logging
import os

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

class DataParallelPPOActor(BasePPOActor):
    """FSDP DataParallel PPO Actor or Ref worker

    Args:
        config (ActorConfig): Actor config
        actor_module (nn.Module): Actor or ref module
        actor_optimizer (torch.optim.Optimizer, optional): Actor optimizer. Defaults to None.
    """

    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        role = "Ref" if actor_optimizer is None else "Actor"

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()

    def _forward_micro_batch(
        self, micro_batch, temperature, calculate_entropy=False, calculate_probe=False, probe_stop_token_num=-1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
            probe_logits: # (bs,) or None
            probe_loss: # scalar or None
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])
        need_probe = calculate_probe
        probe_logits = None
        probe_loss = None
        if need_probe and self.use_remove_padding:
            if self.use_ulysses_sp or self.use_fused_kernels or multi_modal_inputs:
                raise NotImplementedError("Packed probe currently supports text-only, unfused, SP=1 actors")
            if not getattr(self.actor_module, "supports_packed_probe", False):
                raise ValueError("Re-prepare the ARRoL model with the updated packed-probe modeling code")
            if getattr(self.actor_module.config, "_attn_implementation", None) != "flash_attention_2":
                raise ValueError("Packed probe requires FlashAttention 2 to isolate packed sequences")
        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                if self.use_ulysses_sp:
                    is_vlm_model = hasattr(
                        getattr(self.actor_module, "module", self.actor_module).config, "vision_config"
                    )
                    if is_vlm_model:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True
                if need_probe:
                    extra_args["return_dict"] = True
                    extra_args["compute_probe"] = True
                    acc_labels = micro_batch.get("acc")
                    if acc_labels is not None:
                        acc_labels = (
                            acc_labels.to(device=input_ids.device, dtype=torch.bool)
                            if torch.is_tensor(acc_labels)
                            else torch.tensor(acc_labels, device=input_ids.device, dtype=torch.bool)
                        )
                    extra_args["probe_labels"] = (
                        acc_labels if acc_labels is not None else micro_batch["token_level_scores"].sum(dim=-1) > 0.0
                    )
                    extra_args["probe_stop_token_num"] = probe_stop_token_num
                    extra_args["early_exit"] = micro_batch.get("early_exit")
                    extra_args["pad_zero_num"] = (~micro_batch["response_mask"].bool()).sum(dim=-1) + 1
                    extra_args["probe_padded_input_ids"] = input_ids
                    extra_args["probe_padded_attention_mask"] = attention_mask

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    trust_remote_code=True,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)
                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                        else:
                            entropy_rmpad = torch.utils.checkpoint.checkpoint(
                                self.compute_entropy_from_logits, logits_rmpad
                            )

                if self.use_ulysses_sp:
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                if need_probe:
                    extra_args["return_dict"] = True
                    extra_args["compute_probe"] = True
                    extra_args["probe_stop_token_num"] = probe_stop_token_num
                    acc_labels = micro_batch.get("acc")
                    if acc_labels is not None:
                        acc_labels = (
                            acc_labels.to(device=input_ids.device, dtype=torch.bool)
                            if torch.is_tensor(acc_labels)
                            else torch.tensor(acc_labels, device=input_ids.device, dtype=torch.bool)
                        )
                    extra_args["probe_labels"] = (
                        acc_labels if acc_labels is not None else micro_batch["token_level_scores"].sum(dim=-1) > 1e-6
                    )
                    assert extra_args["probe_labels"].shape[0] > 0, "Probe labels cannot be empty."

                    extra_args["early_exit"] = micro_batch.get("early_exit", None)
                    extra_args["pad_zero_num"] = (~(micro_batch['response_mask'].bool())).sum(dim=-1) + 1

                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)

                if need_probe:
                    probe_logits = getattr(output, "probe_logits", None)
                    probe_loss = getattr(output, "probe_loss", None)

            if need_probe:
                probe_logits = getattr(output, "probe_logits", None)
                probe_loss = getattr(output, "probe_loss", None)

                if probe_logits is not None and probe_logits.dim() > 1:
                    probe_logits = probe_logits.squeeze(-1)

            return entropy, log_probs, probe_logits, probe_loss

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs, _, _ = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)

        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error

        probe_stop_token_num = data.meta_info.get("probe_stop_token_num", -1)

        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if self.config.use_probe:
            select_keys.append("token_level_scores")
            select_keys.append("early_exit")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        if self.config.tis_imp_ratio_cap > 0:
            assert "rollout_log_probs" in data.batch.keys(), (
                "Truncated Importance Sampling (TIS) requires to configure "
                "`actor_rollout_ref.rollout.calculate_log_probs=True` "
                "and is not currently supported in Server mode (agent loop)."
            )
            select_keys.append("rollout_log_probs")

        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        if self.config.use_probe and "acc" in data.non_tensor_batch:
            non_tensor_select_keys.append("acc")

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        mini_batches = data.split(self.config.ppo_mini_batch_size)

        on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1

        metrics = {}
        probe_accs = []
        probe_logits_list = []
        positive_probe_logits_list = []
        negative_probe_logits_list = []
        for _ in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for micro_batch in micro_batches:
                    micro_batch = micro_batch.to(get_device_id())
                    micro_batch_metrics = {}

                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                    response_mask = model_inputs["response_mask"]
                    old_log_prob = model_inputs["old_log_probs"]
                    rollout_log_probs = model_inputs["rollout_log_probs"] if self.config.tis_imp_ratio_cap > 0 else None
                    advantages = model_inputs["advantages"]

                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    loss_scale_factor = response_mask.shape[0] / len(mini_batch)

                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True

                    if self.config.use_probe and "acc" in model_inputs:
                        assert len(model_inputs["acc"]) == model_inputs["early_exit"].shape[0]
                    entropy, log_prob, probe_logits, probe_loss = self._forward_micro_batch(
                        model_inputs, temperature=temperature, calculate_entropy=calculate_entropy,
                        calculate_probe=self.config.use_probe,
                        probe_stop_token_num=probe_stop_token_num,
                    )

                    if on_policy:
                        old_log_prob = log_prob.detach()
                    else:
                        old_log_prob = model_inputs["old_log_probs"]

                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    policy_loss_fn = get_policy_loss_fn(loss_mode)
                    effective_response_mask = response_mask
                    early_exit_mask = model_inputs.get("early_exit")
                    if early_exit_mask is not None:
                        early_exit_mask = ~early_exit_mask.bool()
                        if early_exit_mask.dim() < response_mask.dim():
                            early_exit_mask = early_exit_mask.unsqueeze(-1)
                        effective_response_mask = response_mask * early_exit_mask

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=effective_response_mask,
                        loss_agg_mode=loss_agg_mode,
                        config=self.config,
                        rollout_log_probs=rollout_log_probs,
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(
                            loss_mat=entropy, loss_mask=effective_response_mask, loss_agg_mode=loss_agg_mode
                        )

                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = model_inputs["ref_log_prob"]
                        kld = kl_penalty(
                            logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                        )
                        kl_loss_mask = effective_response_mask
                        if early_exit_mask is not None and early_exit_mask.dim() < kld.dim():
                            kl_loss_mask = kl_loss_mask.unsqueeze(-1)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=kl_loss_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        micro_batch_metrics["actor/kl_loss"] = kl_loss.detach().item() * loss_scale_factor
                        micro_batch_metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * loss_scale_factor
                    else:
                        loss = policy_loss * loss_scale_factor
                    if probe_loss is not None:
                        probe_weight = getattr(self.config, "probe_loss_coef", 1.0)
                        loss = loss + probe_weight * probe_loss * loss_scale_factor

                        with torch.no_grad():
                            micro_batch_metrics["actor/probe_loss"] = probe_loss.detach().item() * probe_weight * loss_scale_factor
                            if probe_stop_token_num > 0:
                                stop_logits = probe_logits[:probe_logits.size(0) // 2]
                                last_logits = probe_logits[probe_logits.size(0) // 2: ]
                            else:
                                stop_logits = probe_logits.detach()
                                last_logits = stop_logits
                            acc_labels = model_inputs.get("acc")
                            if acc_labels is not None:
                                acc_labels = (
                                    acc_labels.to(device=last_logits.device, dtype=torch.bool)
                                    if torch.is_tensor(acc_labels)
                                    else torch.tensor(acc_labels, device=last_logits.device, dtype=torch.bool)
                                )
                                probe_labels = acc_labels
                            else:
                                probe_labels = model_inputs["token_level_scores"].sum(dim=-1) > 1e-6
                            if model_inputs.get("early_exit") is not None:
                                early_exit = ~(model_inputs["early_exit"].bool())
                                probe_labels = probe_labels[early_exit]

                            probe_preds = (last_logits > 0.5).float()
                            probe_acc = (probe_preds == probe_labels.float()).float().tolist()
                            if len(probe_labels) > 0:
                                probe_accs.extend(probe_acc)
                                probe_logits_list.extend(stop_logits.tolist())
                                positive_probe_logits = stop_logits[probe_labels]
                                negative_probe_logits = stop_logits[~probe_labels]
                                if positive_probe_logits.shape[0] > 0:
                                    positive_probe_logits_list.extend(positive_probe_logits.tolist())
                                if negative_probe_logits.shape[0] > 0:
                                    negative_probe_logits_list.extend(negative_probe_logits.tolist())

                    loss.backward()

                    micro_batch_metrics.update(
                        {
                            "actor/pg_loss": pg_loss.detach().item() * loss_scale_factor,
                            "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                            "actor/ppo_kl": ppo_kl.detach().item(),
                            "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                        }
                    )
                    append_to_dict(metrics, micro_batch_metrics)

                grad_norm = self._optimizer_step()
                mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, mini_batch_metrics)
        self.actor_optimizer.zero_grad()
        if len(probe_accs) > 0:
            with torch.no_grad():
                avg_probe_acc = sum(probe_accs) / len(probe_accs)
                metrics["actor/probe_acc"] = avg_probe_acc
                print('probe_logits_list', probe_logits_list)
                quantiles = torch.quantile(
                        torch.as_tensor(probe_logits_list),
                        torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]),
                    )
                metrics["actor/probe_logits_q10"] = quantiles[0].item()
                metrics["actor/probe_logits_q25"] = quantiles[1].item()
                metrics["actor/probe_logits_q50"] = quantiles[2].item()
                metrics["actor/probe_logits_q75"] = quantiles[3].item()
                metrics["actor/probe_logits_q90"] = quantiles[4].item()
                if len(positive_probe_logits_list) > 0:
                    pos_quantiles = torch.quantile(
                            torch.as_tensor(positive_probe_logits_list),
                            torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]),
                        )
                    metrics["actor/pos_probe_logits_q10"] = pos_quantiles[0].item()
                    metrics["actor/pos_probe_logits_q50"] = pos_quantiles[2].item()
                    metrics["actor/pos_probe_logits_q90"] = pos_quantiles[4].item()
                else:
                    metrics["actor/pos_probe_logits_q10"] = -1
                    metrics["actor/pos_probe_logits_q50"] = -1
                    metrics["actor/pos_probe_logits_q90"] = -1
                if len(negative_probe_logits_list) > 0:
                    neg_quantiles = torch.quantile(
                            torch.as_tensor(negative_probe_logits_list),
                            torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]),
                        )
                    metrics["actor/neg_probe_logits_q10"] = neg_quantiles[0].item()
                    metrics["actor/neg_probe_logits_q50"] = neg_quantiles[2].item()
                    metrics["actor/neg_probe_logits_q90"] = neg_quantiles[4].item()
                else:
                    metrics["actor/neg_probe_logits_q10"] = -1
                    metrics["actor/neg_probe_logits_q50"] = -1
                    metrics["actor/neg_probe_logits_q90"] = -1
                if (len(positive_probe_logits_list) + len(negative_probe_logits_list)) > 0:
                    metrics['actor/pos_label_ratio'] = len(positive_probe_logits_list) / (len(positive_probe_logits_list) + len(negative_probe_logits_list))
                    metrics['actor/neg_label_ratio'] = len(negative_probe_logits_list) / (len(positive_probe_logits_list) + len(negative_probe_logits_list))

        return metrics, positive_probe_logits_list, negative_probe_logits_list
