"""Reviewed offline fixture, not an automatic or measured LLM planner."""
from __future__ import annotations

from dataclasses import asdict

from .models import (AttributeContract, Binding, ContractRef, Dependency, Evidence,
                     DistributionSpec, Expression, Fact, GenerationProfile, Identity, InputBundle, InputColumn, InputTable,
                     OntologyContext, Parameter, Proposal, Relationship, decode)
from .registry import contract_id

NS = "https://example.org/contracts#"


def reviewed_profile(family, bindings, pattern, rationale, evidence, *, unique=False, capacity=None, dependencies=None):
    """Explicit reviewed fixture values. Production providers must supply profiles."""
    return GenerationProfile(DistributionSpec(Parameter(family, evidence), bindings),
        Parameter(pattern, evidence), Parameter({"rate": 0, "mechanism": "entity_seeded"}, evidence),
        Parameter({"policy": "unique_per_entity" if unique else "natural_repeats",
                   "rate": "implied by law and runtime entity count", "scope": "canonical_entities"}, evidence),
        Parameter({"capacity": capacity, "basis": "explicit finite support" if capacity is not None else "runtime entity domain or generator support"}, evidence),
        Parameter(dependencies or [], evidence), Parameter(rationale, evidence))


def demo_bundle():
    def column(id, name, owner, prop, dtype="string", pk=False, path=None, target=None):
        facts = [Fact("primary_key", True, Evidence("schema_conversion", id))] if pk else []
        return InputColumn(id, name, dtype, Identity(NS + owner, NS + prop), NS + prop,
                           path or [], pk, target[0] if target else None, target[1] if target else None, facts)
    person = InputTable("persons", "Persons", [NS + "Person"], [
        column("persons.id", "ID", "Person", "id", "integer", True),
        column("persons.name", "Full Name", "Person", "personName")])
    accounts = InputTable("accounts", "Accounts", [NS + "Account"], [
        column("accounts.id", "ID", "Account", "id", "integer", True),
        column("accounts.holder_id", "Holder ID", "Person", "id", "integer", path=[NS + "accountHolder"], target=("persons", "persons.id")),
        column("accounts.holder_name", "Holder Name", "Person", "personName", path=[NS + "accountHolder"])])
    organization = InputTable("organizations", "Organizations", [NS + "Organization"], [
        column("organizations.name", "Full Name", "Organization", "organizationName")])
    orders = InputTable("order_lines", "Order Lines", [NS + "OrderLine"], [
        column("orders.quantity", "Quantity", "OrderLine", "quantity", "integer"),
        column("orders.unit_price", "Unit Price", "OrderLine", "unitPrice", "decimal"),
        column("orders.subtotal", "Subtotal", "OrderLine", "subtotal", "decimal")])
    formula = Expression("multiply", [{"column": "orders.quantity"}, {"column": "orders.unit_price"}])
    orders.facts.append(Fact("subtotal_formula", asdict(formula), Evidence("schema_explicit", "order-subtotal-definition")))
    return InputBundle(OntologyContext("reviewed-example", "reviewed-example-v1", [NS]),
        [person, accounts, organization, orders],
        [Relationship(NS + "accountHolder", NS + "Account", NS + "Person",
                      Evidence("ontology_explicit", "account-holder-definition"))])


def reviewed_response(request):
    """Use hand-reviewed choices only for this fixture. Unknown IDs fail loudly."""
    table = request.payload["table"]
    if table["id"] not in {"persons", "accounts", "organizations", "order_lines"}:
        raise ValueError("fake provider only supports the reviewed demo fixture")
    fixed = [decode(AttributeContract, d) for d in request.payload["fixed_definitions"]]
    definitions, bindings, reused = [], [], [ContractRef(d.id, d.version) for d in fixed]
    known = {d.id: d for d in fixed}
    policy = Evidence("policy_default", "reviewed-demo-policy", "Synthetic bounds and labels for the offline example")
    for value in table["columns"]:
        c = decode(InputColumn, value)
        id = contract_id(c.identity)
        role = "reference" if c.entity_path else "derived" if c.id == "orders.subtotal" else "base"
        if id not in known:
            method, parameters, constraints = None, {}, {}
            if c.primary_key:
                method = ContractRef("entity_identifier", "1")
                constraints = {"unique": Parameter(True, Evidence("schema_conversion", c.id)),
                               "nullable": Parameter(False, Evidence("schema_conversion", c.id))}
            elif c.dtype == "string":
                method = ContractRef("synthetic_name", "1")
                parameters = {"prefix": Parameter("Person" if c.identity.owner_iri == NS + "Person" else "Organization", policy)}
            elif c.id == "orders.quantity":
                method = ContractRef("sample_integer", "1")
                parameters = {"min": Parameter(1, policy), "max": Parameter(20, policy)}
            elif c.id == "orders.unit_price":
                method = ContractRef("sample_decimal", "1")
                parameters = {"min": Parameter(1, policy), "max": Parameter(500, policy), "scale": Parameter(2, policy)}
            if method and method.id == "entity_identifier":
                profile = reviewed_profile("deterministic", {}, {"kind": "integer_identifier"},
                    "A converter key identifies the entity and must not be randomly resampled.", policy, unique=True)
            elif method and method.id in ("sample_integer", "sample_decimal"):
                profile = reviewed_profile("discrete_uniform" if c.dtype == "integer" else "uniform",
                    {"min": "min", "max": "max"}, {"kind": c.dtype, **({"scale": 2} if c.dtype == "decimal" else {})},
                    "Uniform is an explicit smoke-test prior for the reviewed toy order example, not a fitted real-world distribution.", policy,
                    capacity=20 if c.dtype == "integer" else None)
            elif method:
                profile = reviewed_profile("algorithmic", {"prefix": "prefix"}, {"kind": "synthetic_label"},
                    "Reviewed synthetic labels preserve entity identity; no realistic name frequency is claimed.", policy,
                    capacity=16 ** 16)
            else:
                profile = reviewed_profile("derived", {}, {"kind": "decimal", "scale": 2},
                    "Subtotal follows the explicitly supplied row formula; it has no independent sampling law.", policy,
                    dependencies=[{"kind": "formula", "operation": "multiply",
                        "inputs": [contract_id(Identity(NS + "OrderLine", NS + p)) for p in ("quantity", "unitPrice")]}] if c.id == "orders.subtotal" else [])
            definition = AttributeContract(id, request.payload["expected_contract_versions"][id], c.identity, c.dtype,
                "identifier" if c.primary_key else "numeric" if c.dtype in ("integer", "decimal") else "names_labels",
                policy, method, parameters=parameters, constraints=constraints, generation=profile)
            definitions.append(definition)
            known[id] = definition
        bindings.append(Binding(c.id, ContractRef(id, known[id].version), role, c.entity_path,
                                "referenced_entity" if c.entity_path else "row_entity",
                                entity_owner_iri=c.semantic_owner_iri or c.identity.owner_iri))
    dependencies = []
    if table["id"] == "accounts":
        dependencies.append(Dependency("holder_name_lookup", "lookup",
            ["accounts.holder_id", "persons.name"], ["accounts.holder_name"],
            Evidence("ontology_explicit", "account-holder-definition"), "entity", source_table="persons"))
    if table["id"] == "order_lines":
        dependencies.append(Dependency("subtotal", "formula", ["orders.quantity", "orders.unit_price"],
            ["orders.subtotal"], Evidence("schema_explicit", "order-subtotal-definition"),
            expression=Expression("multiply", [{"column": "orders.quantity"}, {"column": "orders.unit_price"}]),
            parameters={"scale": Parameter(2, policy)}, rounding="half_even"))
    return Proposal(table["id"], definitions, reused, bindings, dependencies,
                    assumptions=["Ranges, labels and row scope are synthetic reviewed demo choices."],
                    row_meaning=Parameter("one row per " + table["class_iris"][0].rsplit("#", 1)[-1], policy))
