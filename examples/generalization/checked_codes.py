"""Reviewed synthetic extension fixture. Not automatically installed by production.

Its weighted check digit is a fictional algorithm, not a real barcode standard.
The same method serves two unrelated schemas; parameter values stay assumptions.
"""
from contracts.capabilities import (CapabilityIntent, CapabilityRequest, ExtensionImpact,
    ExtensionProposal, IntentSlot, ReuseConsidered, ReviewFixture)
from contracts.models import Identity, InputBundle, InputColumn, InputTable, MethodSpec, OntologyContext


CODE = '''def generate(context, parameters, entity_keys):
    result = []
    for key in entity_keys:
        if not isinstance(key, int) or isinstance(key, bool) or key < 0 or key >= 10 ** parameters["width"]:
            raise ValueError("unsupported entity key")
        digits = str(key).zfill(parameters["width"])
        check = sum((i + 1) * int(digit) for i, digit in enumerate(digits)) % 10
        result.append({"value": parameters["prefix"] + digits + str(check)})
    return result
'''


def checked_spec():
    return MethodSpec("weighted_mod10_code", "1", "Synthetic bounded entity code with a position-weighted check digit", {"value": "string"},
        {"type": "object", "properties": {"prefix": {"type": "string", "maxLength": 32},
            "width": {"type": "integer", "minimum": 3, "maximum": 9}},
         "required": ["prefix", "width"], "additionalProperties": False},
        implementation=CODE, validation_conditions=["checked_code"])


def validate_codes(records, parameters, context):
    prefix, width = parameters["prefix"], parameters["width"]
    values = [r["value"] for r in records]
    for value in values:
        if not value.startswith(prefix) or len(value) != len(prefix) + width + 1:
            return False
        digits = value[len(prefix):]
        if not digits.isdigit() or int(digits[-1]) != sum((i + 1) * int(d) for i, d in enumerate(digits[:-1])) % 10:
            return False
    # Mechanical acceptance includes a repeated first entity. Runtime batches may
    # have distinct keys only; equal codes for different digits would also violate
    # the contract's unique-per-entity value guard in population.
    return len(set(values)) > 1 if len(records) == 3 else True


def request_for(target="Museum.asset_code"):
    return CapabilityRequest("generator", CapabilityIntent("Generate bounded unique synthetic codes with a weighted check digit", [],
        [IntentSlot(target, "string")], ["correct check digit", "no collisions within the bounded integer entity domain"], "row entity"),
        "String check-digit generation is absent from accepted primitives",
        [ReuseConsidered("synthetic_name", "No configurable check-digit law"),
         ReuseConsidered("formula + lookup_mapping", "Numeric formula output and finite lookup cannot express this parametric string format without enumerating the key space")],
        assumptions=["Fictional synthetic code format; no factual barcode standard is claimed"],
        proposal=ExtensionProposal("runtime_method", "generate(context, parameters, entity_keys) -> [{value: string}]",
            ["integer entity keys 0 <= key < 10**width; width 3..9"], ["prefix + padded digits + weighted-mod10 check"],
            ["boundary and malformed inputs checked", "determinism, null rejection and collision fixtures"],
            ExtensionImpact("pure keyed algorithm; seed-independent", "existing restricted worker limits",
                "O(rows * width)", "O(chunk * width)", "existing single-output interface, no migration", "no new join labels; reuse explicit lineage only"),
            method=checked_spec()))


def review_fixtures():
    params = {"prefix": "SYN-", "width": 3}
    return [ReviewFixture("normal", params),
        ReviewFixture("boundary", params, entity_keys=[0, 999, 0]),
        ReviewFixture("malformed", {"prefix": "SYN-", "width": "3"}, expected_acceptance=False),
        ReviewFixture("null", params, entity_keys=[None, 202, None], expected_acceptance=False),
        ReviewFixture("collision", params, entity_keys=[1, 2, 1])]


def unrelated_bundle(name="Museum"):
    owner = "urn:generalization:" + name
    key = InputColumn(name + ".id", "id", "integer", Identity(owner, owner + ":id"), primary_key=True)
    code = InputColumn(name + ".code", "asset_code", "string", Identity(owner, owner + ":code"))
    return InputBundle(OntologyContext("reviewed synthetic extension fixture", "d" * 64), [InputTable(name, name, [owner], [key, code])])


def add_inherited_view(bundle):
    """Reviewed generic FK/path fixture, independent of display names."""
    from copy import deepcopy
    from contracts.models import Evidence, Relationship
    parent = bundle.tables[0]
    name = parent.name + "View"
    owner, relation = "urn:generalization:" + name, "urn:generalization:" + name + ":parent"
    key = InputColumn(name + ".id", "id", "integer", Identity(owner, owner + ":id"), primary_key=True)
    fk = InputColumn(name + ".parent", "parent_id", "integer", deepcopy(parent.columns[0].identity),
        entity_path=[relation], foreign_table=parent.id, foreign_column=parent.columns[0].id)
    code = deepcopy(parent.columns[1]); code.id = name + ".code"; code.entity_path = [relation]
    code.semantic_owner_iri = parent.class_iris[0]
    bundle.tables.append(InputTable(name, name, [owner], [key, fk, code]))
    bundle.relationships.append(Relationship(relation, owner, parent.class_iris[0], Evidence("schema_explicit", "reviewed inherited-view fixture")))
    return bundle
