"""Scoped executable OWL value rules; unsupported restrictions stay explicit."""
from decimal import Decimal
from rdflib import BNode, Literal, OWL, RDF, RDFS, URIRef
from .models import Evidence, Fact
from .temporal import bound_value


def value_facts(graph, classes, property_iri, dtype):
    if not property_iri:
        return [], []
    prop = URIRef(property_iri)
    rules, unresolved, visited = {}, [], set()
    def unsupported(node, reason):
        unresolved.append(f"{property_iri}: unsupported applicable OWL rule {reason} at {node}")
    def add(name, value, node):
        prior = rules.get(name)
        if prior:
            if name == "min":
                value = max((prior.value, value), key=lambda v: bound_value(dtype, v))
            elif name == "max":
                value = min((prior.value, value), key=lambda v: bound_value(dtype, v))
            elif name == "min_length":
                value = max(prior.value, value)
            elif name == "max_length":
                value = min(prior.value, value)
            elif name == "enum":
                value = [v for v in prior.value if v in value]
        projected = name == "nullable"
        ev = Evidence("schema_conversion" if projected else "ontology_explicit", f"{node} scoped rule for {property_iri}",
            "Closed-world scalar projection of OWL existence/cardinality; OWL does not require an explicitly recorded SQL value." if projected else "")
        if prior:
            ev = Evidence("schema_conversion", prior.evidence.source + " & " + ev.source,
                "Effective intersection of supported scalar constraints; retained source assertions justify the result, which is not a new asserted OWL axiom.")
        rules[name] = Fact(name, value, ev)
        if projected:
            rules["owl_scalar_projection"] = Fact("owl_scalar_projection", {
                "source_node": str(node), "property_iri": property_iri, "constraint": name,
                "generation_policy": "materialize_required_scalar_witness", "owl_open_world": True,
                "not_a_direct_sql_axiom": True}, ev)
    def literal(value):
        if not isinstance(value, Literal):
            raise ValueError("non-literal value")
        result = value.toPython()
        if isinstance(result, Decimal):
            return str(result)
        if dtype == "datetime":
            from .temporal import parse_timestamp, format_timestamp
            return format_timestamp(parse_timestamp(str(value)))
        return str(value) if dtype == "date" else result
    def datatype(node):
        if isinstance(node, URIRef):
            if str(node).startswith("http://www.w3.org/2001/XMLSchema#"):
                if str(node) == "http://www.w3.org/2001/XMLSchema#int":
                    add("min", -2147483648, node)
                    add("max", 2147483647, node)
                return
            if not any(graph.predicate_objects(node)):
                unsupported(node, "unresolved named datatype")
                return
        if node in visited:
            return
        visited.add(node)
        for base in graph.objects(node, OWL.onDatatype):
            datatype(base)
        handled = False
        for values in graph.objects(node, OWL.oneOf):
            handled = True
            try:
                add("enum", [literal(v) for v in graph.items(values)], node)
            except (ValueError, TypeError):
                unsupported(node, "non-literal enumeration")
        for restrictions in graph.objects(node, OWL.withRestrictions):
            handled = True
            for restriction in graph.items(restrictions):
                for facet, value in graph.predicate_objects(restriction):
                    name = str(facet).split("#")[-1]
                    supported = {"minInclusive": "min", "maxInclusive": "max", "minLength": "min_length", "maxLength": "max_length"}
                    if name not in supported:
                        unsupported(restriction, name)
                        continue
                    try:
                        add(supported[name], literal(value), restriction)
                    except (ValueError, TypeError, ArithmeticError):
                        unsupported(restriction, "invalid " + name)
        if not handled:
            unsupported(node, "datatype expression")
    for node in graph.objects(prop, RDFS.range):
        datatype(node)
    pending, owners = [URIRef(c) for c in classes], set()
    while pending:
        owner = pending.pop()
        if owner in owners:
            continue
        owners.add(owner)
        for parent in graph.objects(owner, RDFS.subClassOf):
            if isinstance(parent, URIRef):
                pending.append(parent)
            elif (parent, OWL.onProperty, prop) in graph:
                for target in graph.objects(parent, OWL.allValuesFrom):
                    datatype(target)
                for target in graph.objects(parent, OWL.someValuesFrom):
                    if isinstance(target, BNode):
                        unsupported(parent, "restricted someValuesFrom requires explicit scalar mapping")
                    else:
                        add("nullable", False, parent)
                for value in graph.objects(parent, OWL.hasValue):
                    try:
                        add("enum", [literal(value)], parent)
                        add("nullable", False, parent)
                    except (ValueError, TypeError):
                        unsupported(parent, "non-literal hasValue")
                supported_predicates = {RDF.type, OWL.onProperty, OWL.allValuesFrom, OWL.someValuesFrom, OWL.hasValue}
                for predicate, value in graph.predicate_objects(parent):
                    if predicate in (OWL.minCardinality, OWL.maxCardinality, OWL.cardinality):
                        if str(value) not in ("0", "1") or (predicate != OWL.minCardinality and str(value) == "0"):
                            unsupported(parent, "cardinality requires non-scalar mapping")
                        elif str(value) == "1" and predicate in (OWL.minCardinality, OWL.cardinality):
                            add("nullable", False, parent)
                    elif predicate not in supported_predicates:
                        unsupported(parent, str(predicate))
    return list(rules.values()), sorted(set(unresolved))
