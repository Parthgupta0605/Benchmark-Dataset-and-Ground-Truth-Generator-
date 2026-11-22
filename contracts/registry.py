"""Immutable, versioned contracts and generator definitions; atomic disk updates."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .models import AttributeContract, ContractRef, Identity, MethodSpec, decode, to_json
from .shared_models import Vocabulary


def identity_key(identity: Identity) -> str:
    return hashlib.sha256(to_json(identity).encode()).hexdigest()


def contract_id(identity: Identity) -> str:
    return "attribute_" + identity_key(identity)[:24]


def execution_sources():
    """Current repository source fingerprints, separate from historical approvals."""
    root = Path(__file__).parent
    return {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.glob("*.py"))}


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(json.loads(to_json(value)), indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


@dataclass
class RegisteredMethod:
    spec: MethodSpec
    state: str = "proposed"
    implementation_hash: str | None = None
    mechanical_report: dict = field(default_factory=dict)


@dataclass
class RegistryData:
    contracts: list[AttributeContract] = field(default_factory=list)
    methods: list[RegisteredMethod] = field(default_factory=list)
    version: str = "1"
    vocabularies: list[Vocabulary] = field(default_factory=list)


class Registry:
    """Single-writer registry. A version's content can never be overwritten."""
    def __init__(self, path: str | Path | None = None):
        self.runtime_checks = {}  # Trusted local callables; never deserialize executable code.
        self.vocabulary_cache = {}  # Bounded, reproducible recipe banks; virtual resources are never cached here.
        self.path = Path(path) if path is not None else None
        self.data = decode(RegistryData, json.loads(self.path.read_text(encoding="utf-8"))) \
            if self.path and self.path.exists() else RegistryData()

    def save(self):
        if self.path:
            atomic_json(self.path, self.data)

    def get(self, ref: ContractRef) -> AttributeContract | None:
        return next((c for c in self.data.contracts if (c.id, c.version) == (ref.id, ref.version)), None)

    def vocabulary(self, identifier, version):
        return next((v for v in self.data.vocabularies if (v.id, v.version) == (identifier, version)), None)

    def add_vocabulary(self, resource):
        from .vocabularies import validate_vocabulary
        resource = decode(Vocabulary, asdict(resource))
        validate_vocabulary(resource, self)
        previous = self.vocabulary(resource.id, resource.version)
        if previous and asdict(previous) != asdict(resource):
            raise ValueError("Immutable vocabulary conflict: " + resource.id + "@" + resource.version)
        if previous is None:
            self.data.vocabularies.append(resource)

    def find(self, identity: Identity) -> AttributeContract | None:
        key = identity_key(identity)
        return next((c for c in reversed(self.data.contracts) if identity_key(c.identity) == key), None)

    def reusable(self, identity: Identity) -> AttributeContract | None:
        latest = self.find(identity)
        return latest if latest and latest.generation is not None else None

    def expected_version(self, identity: Identity) -> str:
        latest = self.find(identity)
        if latest is None:
            return "1"
        if latest.generation is not None:
            return latest.version
        return str(int(latest.version) + 1) if latest.version.isdigit() else latest.version + ".profile2"

    def add_contract(self, contract: AttributeContract):
        if contract.id != contract_id(contract.identity):
            raise ValueError("canonical contract ID does not match semantic identity")
        previous = self.get(ContractRef(contract.id, contract.version))
        if previous and asdict(previous) != asdict(contract):
            raise ValueError(f"immutable contract conflict: {contract.id}@{contract.version}")
        if previous is None:
            self.data.contracts.append(decode(AttributeContract, asdict(contract)))

    def method(self, ref: ContractRef) -> RegisteredMethod | None:
        return next((m for m in self.data.methods if (m.spec.id, m.spec.version) == (ref.id, ref.version)), None)

    def add_method(self, spec: MethodSpec, state="proposed", report=None):
        previous = self.method(ContractRef(spec.id, spec.version))
        if previous and asdict(previous.spec) != asdict(spec):
            raise ValueError(f"immutable method conflict: {spec.id}@{spec.version}")
        if previous and previous.state == "accepted":
            # Re-checking parameters cannot mutate an already accepted version/hash.
            return previous
        if previous is None:
            previous = RegisteredMethod(decode(MethodSpec, asdict(spec)))
            self.data.methods.append(previous)
        if state == "accepted":
            if not report or not report.get("passed"):
                raise ValueError("acceptance requires a passing mechanical report")
            previous.state = state
            previous.mechanical_report = report
            previous.implementation_hash = hashlib.sha256(
                (spec.implementation or "builtin:" + spec.id + ":" + spec.version).encode()).hexdigest()
            if spec.implementation is None:
                sources = b"".join((Path(__file__).parent / name).read_bytes() for name in
                    ("method_builder.py", "value_rules.py", "temporal.py"))
                previous.implementation_hash = hashlib.sha256(sources + spec.id.encode() + spec.version.encode()).hexdigest()
        return previous


def builtin_methods() -> list[MethodSpec]:
    def schema(properties, required):
        return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return [
        MethodSpec("sample_integer", "1", "Synthetic integer sampling", {"value": "integer"},
                   schema({"min": {"type": "integer"}, "max": {"type": "integer"}}, ["min", "max"])),
        MethodSpec("sample_decimal", "1", "Synthetic decimal sampling", {"value": "decimal"},
                   schema({"min": {"type": "number"}, "max": {"type": "number"},
                           "scale": {"type": "integer", "minimum": 0, "maximum": 8}}, ["min", "max", "scale"])),
        MethodSpec("synthetic_name", "1", "Synthetic labels; no real-person claim", {"value": "string"},
                   schema({"prefix": {"type": "string"}}, ["prefix"])),
        MethodSpec("expand_seed_string", "1", "Artificial open-vocabulary strings from representative examples; recombines tokens and adds a stable synthetic suffix", {"value": "string"},
                   schema({"examples": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1}}, ["examples"])),
        MethodSpec("compose_tokens", "1", "Reusable token composition from explicit components and a template; no opaque suffix or factual-name claim", {"value": "string"},
                   schema({"components": {"type": "object", "minProperties": 1, "additionalProperties": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1}},
                           "template": {"type": "string", "minLength": 1}}, ["components", "template"])),
        MethodSpec("formatted_identifier", "1", "Stable bounded identifier from an explicit alphabet, width, prefix, suffix and starting ordinal", {"value": "string"},
                   schema({"alphabet": {"type": "string", "minLength": 2}, "width": {"type": "integer", "minimum": 1, "maximum": 32},
                           "prefix": {"type": "string"}, "suffix": {"type": "string"}, "start": {"type": "integer", "minimum": 0}},
                          ["alphabet", "width", "prefix", "suffix", "start"])),
        MethodSpec("entity_identifier", "1", "Unique value equal to the entity key", {"value": "integer"},
                   schema({}, []), validation_conditions=["entity keys must be distinct integers"]),
        MethodSpec("sample_normal", "1", "Normal sampling with optional truncation before decimal rounding; mean/stddev are explicit assumptions or input facts", {"value": "decimal"},
                   schema({"mean": {"type": "number"}, "stddev": {"type": "number", "minimum": 0},
                           "min": {"type": "number"}, "max": {"type": "number"},
                           "scale": {"type": "integer", "minimum": 0, "maximum": 8}}, ["mean", "stddev", "scale"])),
        MethodSpec("sample_lognormal", "1", "Lognormal sampling, with mu/sigma in log space and optional positive truncation before rounding", {"value": "decimal"},
                   schema({"mu": {"type": "number"}, "sigma": {"type": "number", "minimum": 0},
                           "min": {"type": "number"}, "max": {"type": "number"},
                           "scale": {"type": "integer", "minimum": 0, "maximum": 8}}, ["mu", "sigma", "scale"])),
        MethodSpec("sample_categorical", "1", "Weighted finite categories; probabilities are normalized from explicit weights", {"value": "string"},
                   schema({"values": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                           "weights": {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 1}}, ["values", "weights"])),
        MethodSpec("sample_boolean", "1", "Entity-stable Bernoulli sampling with explicit probability_true", {"value": "boolean"},
                   schema({"probability_true": {"type": "number", "minimum": 0, "maximum": 1}}, ["probability_true"])),
        MethodSpec("sample_date", "1", "Uniform inclusive calendar-day sampling from explicit YYYY-MM-DD bounds; no implicit current date", {"value": "date"},
                   schema({"start": {"type": "string"}, "end": {"type": "string"}}, ["start", "end"])),
        MethodSpec("sample_conditional_date", "1", "Uniform date in absolute window intersected with parent_date plus nonnegative lag bounds; empty intersections fail", {"value": "date"},
                   schema({"start": {"type": "string"}, "end": {"type": "string"},
                           "min_days": {"type": "integer", "minimum": 0}, "max_days": {"type": "integer", "minimum": 0}}, ["start", "end"]),
                   inputs={"parent_date": "date"}),
        MethodSpec("lookup_mapping", "1", "Total string-to-string functional mapping; unknown and null inputs fail explicitly", {"value": "string"},
                   schema({"mapping": {"type": "object", "additionalProperties": {"type": "string"}}}, ["mapping"]),
                   inputs={"source": "string"}),
        MethodSpec("sample_datetime", "1", "Uniform timestamp grid from explicit offset-aware bounds; output UTC Z at second precision", {"value": "datetime"},
                   schema({"start": {"type": "string"}, "end": {"type": "string"},
                           "step_seconds": {"type": "integer", "minimum": 1}}, ["start", "end", "step_seconds"])),
    ]


def install_builtins(registry: Registry):
    for spec in builtin_methods():
        registry.add_method(spec, "accepted", {"passed": True, "kind": "repository_implementation", "interface_version": "1"})
    registry.save()


def install_shared_methods(registry: Registry):
    """Install the additive shared-resource interface only when that mode is used."""
    from .vocabularies import method_specs
    for spec in method_specs():
        registry.add_method(spec, "accepted", {"passed": True, "kind": "repository_implementation", "interface_version": "1"})
    registry.save()
