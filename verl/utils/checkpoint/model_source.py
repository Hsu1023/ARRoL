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

"""Capture and save self-contained ARROL modeling code with checkpoints."""

import ast
import sys
from pathlib import Path


def capture_model_source(model):
    if not getattr(model, "supports_packed_probe", False):
        return None
    module = sys.modules[type(model).__module__]
    path = Path(module.__file__)
    if path.name not in {"modeling_qwen_probe.py", "modeling_llama_probe.py"}:
        return None
    source = path.read_bytes()
    if any(isinstance(node, ast.ImportFrom) and node.level for node in ast.walk(ast.parse(source))):
        raise ValueError("ARROL modeling files must use absolute imports")
    return path.name, source, type(model).__name__


def save_model_source(captured, folder, config):
    filename, source, class_name = captured
    destination = Path(folder) / filename
    temporary = destination.with_suffix(".py.tmp")
    temporary.write_bytes(source)
    temporary.replace(destination)
    config.auto_map = dict(getattr(config, "auto_map", {}) or {})
    config.auto_map["AutoModelForCausalLM"] = f"{Path(filename).stem}.{class_name}"
    config.save_pretrained(folder)
