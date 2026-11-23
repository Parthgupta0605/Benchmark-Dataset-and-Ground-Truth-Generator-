"""Explicit runtime profiles; accepted contract formats remain provider independent."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from contracts.models import decode


@dataclass
class ModelProfile:
    model: str
    mode: str = "full"
    num_ctx: int = 32768
    max_tokens: int = 12288
    num_thread: int | None = None
    temperature: float = 0.7
    top_p: float | None = 0.8
    presence_penalty: float | None = 1.5
    thinking: bool = False
    timeout: float = 1200
    base_url: str = "http://127.0.0.1:11436"
    evidence_transport: str = "lossless"


def apply_profile(args, argv):
    """A selected profile overrides defaults; explicit command flags override profile."""
    if not getattr(args, "profile", None):
        return args
    profile = decode(ModelProfile, json.loads(Path(args.profile).read_text(encoding="utf-8")))
    if profile.mode not in ("compact", "full", "semantic", "shared") or profile.num_ctx < 512 or profile.max_tokens < 1 or profile.evidence_transport not in ("lossless", "off"):
        raise ValueError("Invalid model profile")
    supplied = {token.split("=", 1)[0] for token in argv if token.startswith("--")}
    for name, value in asdict(profile).items():
        flag = "--" + name.replace("_", "-")
        if flag not in supplied and not (name == "thinking" and "--no-thinking" in supplied):
            setattr(args, name, value)
    return args
