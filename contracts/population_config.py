"""Small, strict runtime scenario extension; contracts continue to own transformations."""
from dataclasses import dataclass, field

from .models import MembershipRule


@dataclass
class PopulationScenario:
    memberships: dict[str, MembershipRule] = field(default_factory=dict)
    driving_relationships: dict[str, str] = field(default_factory=dict)
    # Optional restrictions within the allowed set, useful for controlled experiments.
    variations: dict[str, str] = field(default_factory=dict)
    # Distinct nonnull visible values also present in the declared inherited source.
    exact_value_overlap: dict[str, int] = field(default_factory=dict)


def reference_cardinality(column):
    policies = [f.value for f in column.facts if f.predicate == "reference_cardinality"]
    return policies[0] if policies else None


def validate_reference_membership(column, rule):
    policy = reference_cardinality(column)
    if policy and policy.get("max_children_per_parent") == 1 and rule.children_per_parent is not None and rule.children_per_parent != 1:
        raise ValueError("Source one-to-one reference forbids multiple children per parent: " + column.id)


def check_reference_counts(column, children, parents):
    policy = reference_cardinality(column)
    if not policy:
        return
    if policy.get("parent_participation_required") and children != parents:
        raise ValueError("Both ends require participation; one-to-one row counts must agree: " + column.id)
    if children > parents:
        raise ValueError("One-to-one child count exceeds available distinct parents: " + column.id)


def validate_membership(rule, registry):
    from .validator import parameter_errors
    if rule.distinct_parents is not None and (type(rule.distinct_parents) is not int or rule.distinct_parents < 0):
        raise ValueError("distinct_parents must be a nonnegative integer")
    if not 0 <= rule.participation_probability <= 1:
        raise ValueError("participation_probability must be in [0,1]")
    if rule.distinct_parents is not None and rule.participation_probability != 1:
        raise ValueError("Specify exact distinct_parents or probabilistic participation, not both")
    if rule.children_per_parent is not None and (type(rule.children_per_parent) is not int or rule.children_per_parent < 1):
        raise ValueError("children_per_parent must be a positive integer")
    if rule.children_per_parent is not None and rule.count_method:
        raise ValueError("Specify a fixed count or a count method, not both")
    if rule.count_method:
        method = registry.method(rule.count_method)
        if not method or method.state != "accepted" or method.spec.inputs or method.spec.outputs != {"value": "integer"} or method.spec.resources:
            raise ValueError("Count rule requires an accepted, resource-free integer value method without inputs")
        errors = parameter_errors({k: v.value for k, v in rule.parameters.items()}, method.spec.parameter_schema)
        if errors:
            raise ValueError("Invalid count-rule parameters: " + "; ".join(errors))
    elif rule.parameters:
        raise ValueError("Count parameters require a count method")
