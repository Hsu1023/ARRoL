# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

def default_compute_score(data_source, solution_str, ground_truth, extra_info=None,
                          sandbox_fusion_url=None, concurrent_semaphore=None,
                          memory_limit_mb=None, use_format_reward=False):
    """Score a mathematical response with the training experiment's grader."""
    if data_source == "grpo" or data_source.startswith("grpo_"):
        if "dapo" in data_source.lower():
            from .grpo import compute_score
        else:
            from .math_reward import compute_score
    elif data_source in {"math_dapo", "math", "math_dapo_reasoning"} or data_source.startswith("aime"):
        from .math_dapo import compute_score
    else:
        raise ValueError(f"Unsupported mathematical data source: {data_source}")
    return compute_score(solution_str, ground_truth, use_format_reward=use_format_reward)


_default_compute_score = default_compute_score
