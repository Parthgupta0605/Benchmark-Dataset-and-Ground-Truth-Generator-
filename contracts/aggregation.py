"""Typed aggregate grouping through explicit forward PK/FK paths."""
from decimal import Decimal


def grouping(op, columns, owners, target_table):
    path = op.group_path or op.group_keys
    if not path or len(op.inputs) != 1 or len(op.outputs) != 1:
        raise ValueError("Aggregate needs one input/output and an explicit grouping path")
    owner = op.source_table
    for column_id in path:
        column = columns.get(column_id)
        if column is None or owners.get(column_id) != owner or not column.foreign_table:
            raise ValueError("Aggregate grouping path must follow declared FK columns")
        referenced = columns.get(column.foreign_column)
        if referenced is None or not referenced.primary_key or column.dtype != referenced.dtype:
            raise ValueError("Aggregate grouping path must reach compatible primary keys")
        owner = column.foreign_table
    if owner != target_table or owners.get(op.inputs[0]) != op.source_table:
        raise ValueError("Aggregate grouping path must reach its output table")
    if op.group_keys != [path[0]]:
        raise ValueError("Aggregate group key must be the first path column")
    if op.aggregate_filter:
        rule = op.aggregate_filter
        if set(rule) != {"source", "target", "operator"} or rule["operator"] not in ("eq", "lt", "le", "gt", "ge"):
            raise ValueError("Invalid aggregate filter")
        if owners.get(rule["source"]) != op.source_table or owners.get(rule["target"]) != target_table:
            raise ValueError("Aggregate filter fields must belong to the source and output rows")
        a, b = columns[rule["source"]].dtype, columns[rule["target"]].dtype
        if a != b and not {a, b} <= {"integer", "decimal"} and not {a, b} <= {"date", "datetime"}:
            raise ValueError("Aggregate filter fields have incompatible types")
    return path, columns[path[-1]].foreign_column


def execution_inputs(op, columns):
    path = op.group_path or op.group_keys
    inputs = set(op.inputs + list(path))
    if path:
        target = columns[path[-1]].foreign_column
        if target is not None and target in columns:
            inputs.add(target)
    if op.aggregate_filter:
        inputs.update(op.aggregate_filter[key] for key in ("source", "target"))
    return inputs


def selected_key(op, row, parents, store, columns):
    source = row
    path = op.group_path or op.group_keys
    # The final FK already contains the target key. Preserve the direct scan
    # engine's zero-parent-lookup path when no target-row filter is needed.
    if not op.aggregate_filter:
        for column_id in path[:-1]:
            pointer = parents.get(column_id)
            if pointer is None or row.get(column_id) is None:
                return None
            row, parents = store.additional_parent(columns[column_id].foreign_table, pointer)
        return row.get(path[-1])
    for column_id in path:
        pointer = parents.get(column_id)
        if pointer is None or row.get(column_id) is None:
            return None
        row, parents = store.additional_parent(columns[column_id].foreign_table, pointer)
    if op.aggregate_filter:
        rule = op.aggregate_filter
        a, b = source.get(rule["source"]), row.get(rule["target"])
        if a is None or b is None:
            return None
        def comparable(value, dtype):
            if dtype in ("integer", "decimal"):
                return Decimal(str(value))
            if dtype in ("date", "datetime"):
                from .temporal import parse_timestamp
                return parse_timestamp(value + "T00:00:00Z" if dtype == "date" else value)
            return value
        a, b = comparable(a, columns[rule["source"]].dtype), comparable(b, columns[rule["target"]].dtype)
        if not {"eq": a == b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[rule["operator"]]:
            return None
    return row[columns[(op.group_path or op.group_keys)[-1]].foreign_column]
