# ARROL

Code for [Prune as You Generate: Online Rollout Pruning for Faster and Better RLVR](https://arxiv.org/abs/2603.24840).

ARROL trains a quality head during RLVR, prunes rollouts during generation, and re-batches surviving rollouts for log-probability computation and policy updates. This repository includes the modified verl trainer and vLLM backend.

## Installation

Use Linux, Python 3.10, CUDA-enabled PyTorch 2.8.0, and FlashAttention 2. Install PyTorch for your CUDA version and CPU architecture first, then install from the repository root:

```bash
pip install -r requirements.txt
pip install -r verl_vllm/requirements/build.txt
pip install flash-attn==2.8.3 --no-build-isolation
pip install -e ./verl_vllm --no-build-isolation
pip install -e . --no-build-isolation
```

The modified `verl_vllm` must be used for online pruning. Building its CUDA extensions requires the CUDA toolkit and a C++ compiler. The experiments use NVIDIA GH200 GPUs.

## Prepare data and model

```bash
python scripts/prepare_data.py --output data
python scripts/prepare_model.py \
  --model Qwen/Qwen3-1.7B-Base \
  --output arrol_models/Qwen3-1.7B-Base
```

The data script downloads DAPO-Math-17k, MATH500, MinervaMath, OlympiadBench, AMC23, AIME24, and AIME25. It preserves the training prompt and reward format. Prompts longer than 512 tokens are filtered by the training and evaluation loaders.

The model script supports Qwen3-1.7B/4B/8B and Llama-3.2-1B-Instruct. It adds the quality-head architecture in a new directory, with weights linked to the downloaded snapshot. Qwen3 uses the bundled chat template; Llama preserves its pretrained instruction tokenizer template. Use `--source` for an existing local model.

## Training

```bash
# ARROL + DAPO
ALGORITHM=dapo METHOD=arrol bash scripts/train.sh

# ARROL + GRPO
ALGORITHM=grpo METHOD=arrol bash scripts/train.sh

# Baseline
ALGORITHM=dapo METHOD=baseline bash scripts/train.sh
```

Defaults: 2 GPUs, rollout tensor parallelism 2, prompt batch size 16, 16 rollouts per prompt, learning rate 1e-6, quality-head learning rate 0.01, 20 warmup steps, detection length 512, keep ratio 0.5, sequence budget 8192, and one epoch. GRPO uses clipping bounds 0.2/0.2; DAPO uses 0.2/0.28 with a 1024-token overlength penalty buffer. Detection length counts prompt plus generated tokens.

Set `ARROL_MODEL_PATH`, `ARROL_DATA_DIR`, `ARROL_RUN_DIR`, `ARROL_GPUS`, and `ARROL_TP` to select paths and resources. Other Hydra overrides can be appended to the command:

```bash
ARROL_MODEL_PATH=arrol_models/Qwen3-4B-Base \
  bash scripts/train.sh trainer.test_freq=50 trainer.save_freq=50
```

Periodic training evaluation uses greedy accuracy every 50 steps. Checkpoints are also saved every 50 steps. Resume is disabled by default; append `trainer.resume_mode=auto` and reuse `ARROL_RUN_DIR` to resume. Padding-free actor computation is enabled with FlashAttention 2 and sequence parallel size 1.

## Evaluation

Export a saved actor checkpoint:

```bash
python scripts/export_model.py \
  --checkpoint checkpoints/RUN/global_step_250/actor \
  --output merged_models/RUN-step250
```

Run the main benchmark metrics: single-response accuracy on MATH500, MinervaMath and OlympiadBench; pass@16 on AMC23, AIME24 and AIME25.

```bash
python scripts/evaluate.py \
  --model merged_models/RUN-step250 \
  --data-dir data \
  --output outputs/RUN-step250.json
```

For test-time voting, generate 32 candidates per question and report both majority and quality-weighted voting:

```bash
python scripts/evaluate.py \
  --model merged_models/RUN-step250 \
  --datasets amc23 aime2024 aime2025 --voting \
  --output outputs/RUN-step250-voting.json
```

## Citation

```bibtex
@inproceedings{xu2026prune,
  title={Prune as you generate: Online rollout pruning for faster and better rlvr},
  author={Xu, Haobo and Chen, Sirui and Qiu, Ruizhong and Yan, Yuchen and Luo, Chen and Cheng, Monica Xiao and He, Jingrui and Tong, Hanghang},
  booktitle={Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages={13876--13893},
  year={2026}
}
```

## License

Apache-2.0. This project builds on [verl](https://github.com/volcengine/verl) and [vLLM](https://github.com/vllm-project/vllm). Third-party copyright and license notices are retained in the source tree.
