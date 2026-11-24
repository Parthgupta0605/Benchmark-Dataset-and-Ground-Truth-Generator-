"""Execute model-specified resource recipes through reviewed methods.

Recipes are dataset-independent virtual record banks. Dependency-keyed steps
preserve declared functional dependencies without storing a population lookup.
"""
import hashlib
from decimal import Decimal, localcontext

import networkx as nx

from .models import to_json


def validate_generator(resource, registry=None):
    from .validator import parameter_errors
    recipe = resource.generator
    prefix = "Vocabulary " + resource.id + ": "
    if recipe is None or type(recipe.capacity) is not int or not 1 <= recipe.capacity <= 10**9:
        raise ValueError(prefix + "generator needs capacity in 1..1000000000")
    if type(recipe.seed) is not int or not recipe.steps:
        raise ValueError(prefix + "generator needs an integer seed and nonempty steps")
    if recipe.materialize and recipe.capacity > 10000:
        raise ValueError(prefix + "materialized resource capacity exceeds bounded seed-bank limit")
    steps, writers = {}, {}
    for step in recipe.steps:
        if not step.id.strip() or step.id in steps or not step.outputs:
            raise ValueError(prefix + "generator steps need unique IDs and outputs")
        steps[step.id] = step
        for field in step.outputs:
            if field not in resource.fields or field in writers:
                raise ValueError(prefix + "resource fields need exactly one generator writer: " + field)
            writers[field] = step.id
    if set(writers) != set(resource.fields):
        raise ValueError(prefix + "generator does not cover every resource field")
    graph = nx.DiGraph()
    graph.add_nodes_from(steps)
    for step in recipe.steps:
        reads = set(step.inputs.values()) | set(step.key_fields)
        if not reads <= set(resource.fields) or reads & set(step.outputs) or len(set(step.key_fields)) != len(step.key_fields):
            raise ValueError(prefix + "unknown, repeated or self-dependent generator coordinate")
        graph.add_edges_from((writers[field], step.id) for field in reads)
        if registry is not None:
            method = registry.method(step.method)
            if method is None or method.state != "accepted":
                raise ValueError(prefix + "missing reviewed generator method " + step.method.id + "@" + step.method.version)
            spec = method.spec
            if spec.resources or spec.id.startswith("sample_resource_"):
                raise ValueError(prefix + "recursive/external vocabulary methods need a reviewed resource resolver")
            if spec.reproducibility != "entity_key_seed_method_version":
                raise ValueError(prefix + "resource methods must be key-stable")
            if set(step.inputs) != set(spec.inputs) or any(resource.fields[field] != spec.inputs[role] for role, field in step.inputs.items()):
                raise ValueError(prefix + "generator input fields/types disagree with " + spec.id)
            if any(spec.outputs.get(output) != resource.fields[field] for field, output in step.outputs.items()):
                raise ValueError(prefix + "generator output fields/types disagree with " + spec.id)
            errors = parameter_errors(step.parameters, spec.parameter_schema)
            if errors:
                raise ValueError(prefix + "; ".join(errors))
            if any(condition not in registry.runtime_checks for condition in spec.validation_conditions) and spec.implementation is not None:
                raise ValueError(prefix + "reviewed generator runtime validators are not loaded")
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError(prefix + "cyclic vocabulary generator dependencies")
    for output, determinants in resource.dependencies.items():
        if output not in writers or not determinants or not set(determinants) <= set(resource.fields):
            raise ValueError(prefix + "invalid generated functional dependency")
        step = steps[writers[output]]
        if not recipe.materialize and (set(step.key_fields) != set(determinants) or not set(step.inputs.values()) <= set(determinants)):
            raise ValueError(prefix + output + " must be generated using only its declared determinant fields")
    return [steps[identifier] for identifier in nx.lexicographical_topological_sort(graph)]


def check_dependencies(resource, records):
    """Exhaustive only over a bounded seed bank, never a dataset population."""
    for output, determinants in resource.dependencies.items():
        dependency_mapping(resource, records, output, determinants)


def dependency_mapping(resource, records, output, determinants):
    """Index an exact typed functional mapping from an already bounded bank."""
    from .join_observations import value_token
    mapping = {}
    for row in records:
        key = tuple(value_token(row[field], resource.fields[field]) for field in determinants)
        if key in mapping and value_token(mapping[key], resource.fields[output]) != value_token(row[output], resource.fields[output]):
            reason = ("generated bank violates dependency" if resource.kind == "generator" and records is not resource.examples
                      else "violates declared dependency")
            raise ValueError(f"Vocabulary {resource.id}: {reason} {output} for key {key}")
        mapping.setdefault(key, row[output])
    return mapping


def _normalized(value, dtype):
    if dtype == "decimal":
        number = Decimal(str(value))
        if number.is_zero():
            return "0"
        with localcontext() as context:
            context.prec = max(1, len(number.as_tuple().digits))
            return format(number.normalize(), "f")
    if dtype == "datetime":
        from .temporal import parse_timestamp, format_timestamp
        return format_timestamp(parse_timestamp(value))
    return value


def generate_records(resource, indices, registry):
    from .method_builder import sample_records, typed
    order = validate_generator(resource, registry)
    unique = list(dict.fromkeys(indices))
    rows = {index: {} for index in unique}
    for step in order:
        inputs, keys, coordinates = [], [], []
        for index in unique:
            row = rows[index]
            inputs.append({role: _normalized(row[field], resource.fields[field]) for role, field in step.inputs.items()})
            if step.key_fields:
                coordinate = to_json([[field, _normalized(row[field], resource.fields[field])]
                                      for field in sorted(step.key_fields)])
                coordinates.append(coordinate)
                keys.append(int(hashlib.sha256(coordinate.encode()).hexdigest(), 16))
            else:
                keys.append(index + 1)
        context = {"seed": resource.generator.seed,
                   "contract_id": "vocabulary:" + resource.id + "@" + resource.version + ":" + step.id,
                   "inputs": inputs}
        if step.key_fields:
            context["entity_key_mode"] = "determinant_tuple"
        if step.key_fields and set(step.inputs.values()) <= set(step.key_fields):
            # This lookup lasts only for this batch. Repeated determinants share
            # one draw; later batches reconstruct the draw from the same key.
            slots, positions, distinct_keys, distinct_inputs = {}, [], [], []
            for coordinate, key, values in zip(coordinates, keys, inputs):
                if coordinate not in slots:
                    slots[coordinate] = len(distinct_keys)
                    distinct_keys.append(key)
                    distinct_inputs.append(values)
                positions.append(slots[coordinate])
            context["inputs"] = distinct_inputs
            sampled = sample_records(registry, step.method, step.parameters, distinct_keys, context)
            generated = [sampled[position] for position in positions]
        else:
            generated = sample_records(registry, step.method, step.parameters, keys, context)
        for index, record in zip(unique, generated):
            for field, output in step.outputs.items():
                value = record[output]
                if not typed(value, resource.fields[field]):
                    raise ValueError("Vocabulary " + resource.id + ": generated null/invalid typed field " + field)
                rows[index][field] = value
    return [dict(rows[index]) for index in indices]


def field_capacities(resource, registry):
    """Algebraic support upper bounds, without enumerating a virtual vocabulary.

    A small dependent domain limits that field, not the determinant domain or
    record bank. Joint methods retain their declared method/record upper bound.
    """
    from .decisions import GenerationDecision, profile_for
    from math import prod
    bounds = {}
    for step in validate_generator(resource, registry):
        spec = registry.method(step.method).spec
        for field in step.outputs:
            decision = GenerationDecision(step.method.id, step.parameters, "Compiled generator support",
                {}, 0, False, family="algorithmic", capacity=spec.capacity)
            capacity = profile_for(decision, resource.fields[field], resource.evidence).cardinality.value["capacity"]
            if step.method.id == "sample_categorical":
                capacity = len({to_json(value) for value, weight in zip(step.parameters["values"],
                    step.parameters["weights"]) if weight > 0})
            bound = min(resource.generator.capacity, capacity) if capacity is not None else resource.generator.capacity
            if step.key_fields:
                bound = min(bound, prod(bounds[f] for f in step.key_fields))
            bounds[field] = bound
    return bounds
