"""Inspect local Ollama inventory, GPU use and an optional structured-output probe."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.providers.ollama import DEFAULT_MODEL, OllamaAdapter
from contracts.registry import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    provider = OllamaAdapter(args.model, args.base_url, num_ctx=args.num_ctx, max_tokens=64)
    report = {"version": provider.api("/api/version"), "models": provider.api("/api/tags")["models"],
        "disk_free_gb": round(shutil.disk_usage(Path.cwd()).free / 1e9, 2)}
    cache_candidates = []
    homes = [Path.home()] + list(Path("/home").glob("*")) if Path("/home").exists() else [Path.home()]
    for home in homes:
        for cache in (home / ".cache" / "huggingface" / "hub", home / ".ollama" / "models"):
            if cache.exists():
                cache_candidates.append({"path": str(cache), "qwen_entries": [p.name for p in cache.glob("*Qwen*")]})
    report["user_model_caches"] = cache_candidates
    gpu = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    try:
        report["gpu"] = subprocess.run([gpu, "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        report["gpu"] = "not detected"
    if args.smoke:
        text, response = provider._chat("Return only the requested JSON.", {"request": "Return ok=true"},
            {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False})
        report["probe"] = {"output": json.loads(text), "prompt_tokens": response.get("prompt_eval_count"),
            "output_tokens": response.get("eval_count"), "seconds": response.get("total_duration", 0) / 1e9}
    report["loaded_models"] = provider.api("/api/ps").get("models", [])
    if args.out:
        atomic_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
