"""Reviewed population fixture: arbitrary keys, inherited units and deferred totals.

These are explicitly authored contracts, not an LLM quality measurement.
"""
from dataclasses import asdict

from contracts import Registry, install_builtins
from contracts.demo import reviewed_profile
from contracts.models import (AttributeContract, Binding, ContractRef, Dependency, Evidence,
    Expression, Fact, Identity, InputBundle, InputColumn, InputTable, MembershipRule,
    OntologyContext, Parameter, PlanResult, Proposal, Relationship, Variation)
from contracts.registry import contract_id
from contracts.validator import validate

NS = "https://example.org/population-scan#"
EV = Evidence("policy_default", "reviewed-parent-scan-example", "Synthetic research fixture; no empirical realism claim")


def fixture(*, include_names=False):
    def column(id, name, owner, prop, dtype, *, pk=False, path=None, target=None):
        return InputColumn(id, name, dtype, Identity(NS + owner, NS + prop), NS + prop,
            path or [], pk, target[0] if target else None, target[1] if target else None,
            [Fact("primary_key", True, Evidence("schema_conversion", id))] if pk else [])
    accounts = InputTable("accounts", "Accounts", [NS + "Account"], [
        column("account.id", "Account ID", "Account", "id", "string", pk=True),
        column("account.weight", "Weight", "Account", "weight", "decimal"),
        column("account.total", "Transaction Total", "Account", "transactionTotal", "decimal")])
    transactions = InputTable("transactions", "Transactions", [NS + "Transaction"], [
        column("transaction.id", "Transaction ID", "Transaction", "id", "string", pk=True),
        column("transaction.account", "Account ID", "Account", "id", "string", path=[NS + "account"], target=("accounts", "account.id")),
        column("transaction.weight", "Account Weight", "Account", "weight", "decimal", path=[NS + "account"]),
        column("transaction.quantity", "Quantity", "Transaction", "quantity", "integer"),
        column("transaction.price", "Unit Price", "Transaction", "price", "decimal"),
        column("transaction.total", "Total", "Transaction", "total", "decimal")])
    if include_names:
        accounts.columns.append(column("account.label", "Account Name", "Account", "label", "string"))
        transactions.columns.append(column("transaction.label", "Account Name", "Account", "label", "string", path=[NS + "account"]))
    bundle = InputBundle(OntologyContext("reviewed-population-example", "parent-scan-v1", [NS]),
        [accounts, transactions], [Relationship(NS + "account", NS + "Transaction", NS + "Account", EV)])
    registry = Registry()
    install_builtins(registry)
    definitions = {}
    def define(c, method, parameters, family, *, unique=False, dependencies=None):
        bindings = {k: k for k in parameters if k != "scale"}
        pattern = {"kind": c.dtype}
        if c.dtype == "decimal":
            pattern["scale"] = 3 if c.id == "account.weight" else 2
        d = AttributeContract(contract_id(c.identity), "1", c.identity, c.dtype,
            "identifier" if unique else "numeric", EV,
            ContractRef(method, "1") if method else None,
            parameters={k: Parameter(v, EV) for k, v in parameters.items()},
            constraints={"nullable": Parameter(False, EV), **({"unique": Parameter(True, EV)} if unique else {})},
            generation=reviewed_profile(family, bindings, pattern,
                "Illustrative synthetic laws for dependency execution, not fitted domain data.", EV,
                unique=unique, dependencies=dependencies))
        definitions[c.id] = d
        return d
    define(accounts.columns[0], "synthetic_name", {"prefix": "acct"}, "algorithmic", unique=True)
    weight = define(accounts.columns[1], "sample_decimal", {"min": 50, "max": 100, "scale": 3}, "uniform")
    weight.canonical_unit = "kg"
    weight.allowed_variations = [Variation("kilograms", "identity", EV, unit="kg"),
        Variation("pounds", "affine", EV, unit="lb", factor="2.20462262185", scale=3, tolerance="0.0005")]
    define(transactions.columns[0], "synthetic_name", {"prefix": "txn"}, "algorithmic", unique=True)
    define(transactions.columns[3], "sample_integer", {"min": 1, "max": 8}, "discrete_uniform")
    define(transactions.columns[4], "sample_decimal", {"min": 2, "max": 99, "scale": 2}, "uniform")
    define(transactions.columns[5], None, {}, "derived", dependencies=[{"kind": "formula", "inputs": [definitions[c].id for c in ("transaction.quantity", "transaction.price")]}])
    define(accounts.columns[2], None, {}, "derived", dependencies=[{"kind": "aggregate", "inputs": [definitions["transaction.total"].id]}])
    formula = Dependency("line_total", "formula", ["transaction.quantity", "transaction.price"], ["transaction.total"], EV,
        expression=Expression("multiply", [{"column": "transaction.quantity"}, {"column": "transaction.price"}]),
        parameters={"scale": Parameter(2, EV)}, rounding="half_even")
    lookup = Dependency("account_weight", "lookup", ["transaction.account", "account.weight"], ["transaction.weight"], EV,
        scope="entity", source_table="accounts")
    aggregate = Dependency("account_transaction_total", "aggregate", ["transaction.total"], ["account.total"], EV,
        scope="cross_table", source_table="transactions", group_keys=["transaction.account"], phase="after_source_population",
        parameters={"function": Parameter("sum", EV), "scale": Parameter(2, EV)}, rounding="half_even")
    name_lookup = []
    if include_names:
        names = ["Northwind Limited", "Contoso Incorporated", "Fabrikam Corporation"]
        label = define(accounts.columns[-1], "sample_categorical", {"values": names, "weights": [0.4, 0.3, 0.3]}, "categorical")
        label.variation_scope = "row"
        import json
        label.allowed_variations = [Variation("full", "identity", EV, category="abbreviation"),
            Variation("abbreviated", "mapping", EV, mapping={json.dumps(n): v for n, v in zip(names, ["Northwind Ltd", "Contoso Inc", "Fabrikam Corp"])}, category="abbreviation")]
        name_lookup = [Dependency("account_label", "lookup", ["transaction.account", "account.label"], ["transaction.label"], EV, scope="entity", source_table="accounts")]
    proposals = []
    for table, ops in ((accounts, [aggregate]), (transactions, [lookup, formula] + name_lookup)):
        bindings = []
        for c in table.columns:
            d = definitions.get(c.id) or definitions["account.label" if c.id == "transaction.label" else "account.id" if c.foreign_table else "account.weight"]
            role = "reference" if c.entity_path else "derived" if c.id in {"account.total", "transaction.total"} else "base"
            bindings.append(Binding(c.id, ContractRef(d.id, d.version), role, c.entity_path,
                "referenced_entity" if c.entity_path else "row_entity", c.identity.owner_iri))
        proposals.append(Proposal(table.id, [], [], bindings, ops,
            assumptions=["Reviewed synthetic laws, account membership and measurement units for a population example."],
            row_meaning=Parameter("One row per " + table.name, EV),
            memberships={"transaction.account": MembershipRule(distinct_parents=8, children_per_parent=4)} if table.id == "transactions" else {}))
    for d in definitions.values():
        registry.add_contract(d)
    results = []
    for p in proposals:
        p.reused = list({(b.contract.id, b.contract.version): b.contract for b in p.bindings}.values())
        report = validate(p, bundle, registry)
        if not report.executable:
            raise ValueError("Reviewed example is invalid: " + str(asdict(report)))
        results.append(PlanResult(p.table_id, p, report))
    return bundle, results, registry
