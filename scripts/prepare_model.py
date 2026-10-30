#!/usr/bin/env python3
"""Attach the ARROL quality head to a pretrained Qwen3 or Llama model."""

import argparse
import json
import shutil
from pathlib import Path


def prepare(source, output, tokenizer_source=None):
    root = Path(__file__).resolve().parents[1]
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}")
    config = json.loads((source / "config.json").read_text())
    family = config["model_type"]
    classes = {"qwen3": ("modeling_qwen_probe", "Qwen3ProbeForCausalLM"),
               "llama": ("modeling_llama_probe", "LlamaProbeForCausalLM")}
    if family not in classes:
        raise ValueError(f"Unsupported model type: {family}")
    module, architecture = classes[family]
    tokenizer_source = Path(tokenizer_source).resolve() if tokenizer_source else source
    tokenizer_config = json.loads((tokenizer_source / "tokenizer_config.json").read_text())
    if family == "qwen3":
        template = (root / "models" / family / "chat_template.jinja").read_text()
    else:
        template_file = tokenizer_source / "chat_template.jinja"
        template = (template_file.read_text() if template_file.is_file()
                    else tokenizer_config.get("chat_template"))
        if not template:
            raise ValueError("Llama-3.2-Instruct requires its pretrained tokenizer chat template")
    tokenizer_config["chat_template"] = template
    output.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if not path.is_file() or path.name in {"config.json", "tokenizer_config.json"}:
            continue
        if path.suffix in {".safetensors", ".bin"}:
            (output / path.name).symlink_to(path.resolve())
        elif path.suffix in {".json", ".model", ".txt", ".jinja"}:
            shutil.copy2(path, output / path.name)
    if tokenizer_source != source:
        for path in tokenizer_source.iterdir():
            if path.is_file() and ("token" in path.name or path.name in {"vocab.json", "merges.txt"}):
                shutil.copy2(path, output / path.name)
    config["architectures"] = [architecture]
    config["auto_map"] = {"AutoModelForCausalLM": f"{module}.{architecture}"}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "tokenizer_config.json").write_text(json.dumps(tokenizer_config, indent=2) + "\n")
    (output / "chat_template.jinja").write_text(template)
    shutil.copy2(root / "models" / family / f"{module}.py", output / f"{module}.py")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--source", type=Path, help="Local pretrained model directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Optional local tokenizer directory")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.source:
        source = args.source
    else:
        from huggingface_hub import snapshot_download
        source = snapshot_download(args.model, local_files_only=args.local_files_only)
    print(prepare(source, args.output, args.tokenizer))


if __name__ == "__main__":
    main()
