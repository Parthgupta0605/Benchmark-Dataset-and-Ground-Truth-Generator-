"""Disk-backed row store. The simple scan path never indexes visible parent IDs."""
import json
import sqlite3
from functools import lru_cache

from .models import to_json


class RowStore:
    def __init__(self, path, cache_rows=128):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA cache_size=-8192")
        self.db.execute("PRAGMA temp_store=FILE")
        self.db.execute("CREATE TABLE rows (tab TEXT, ordinal INTEGER, canonical TEXT, parents TEXT, visible TEXT, representations TEXT, PRIMARY KEY(tab, ordinal))")
        self.db.execute("CREATE TABLE unique_values (col TEXT, value TEXT, entity TEXT, PRIMARY KEY(col,value))")
        self.db.execute("CREATE TABLE rendered_values (col TEXT, value TEXT, canonical TEXT, PRIMARY KEY(col,value))")
        self.db.execute("CREATE TABLE aggregate_values (operation TEXT, key TEXT, total TEXT, n INTEGER, low TEXT, high TEXT, PRIMARY KEY(operation,key))")
        self._cached = lru_cache(maxsize=cache_rows)(self.get)
        self.additional_parent_reads = 0

    def insert(self, table, ordinal, canonical, parents):
        self.db.execute("INSERT INTO rows VALUES (?,?,?,?,NULL,NULL)", (table, ordinal, to_json(canonical), to_json(parents)))

    def scan(self, table, size):
        cursor = self.db.execute("SELECT ordinal,canonical,parents,visible FROM rows WHERE tab=? ORDER BY ordinal", (table,))
        while True:
            batch = cursor.fetchmany(size)
            if not batch:
                break
            yield [(n, json.loads(c), json.loads(p), json.loads(v) if v is not None else None) for n, c, p, v in batch]

    def get(self, table, ordinal):
        result = self.db.execute("SELECT canonical,parents FROM rows WHERE tab=? AND ordinal=?", (table, ordinal)).fetchone()
        if result is None:
            raise ValueError("Missing parent row: " + table + "/" + str(ordinal))
        return json.loads(result[0]), json.loads(result[1])

    def additional_parent(self, table, ordinal):
        self.additional_parent_reads += 1
        return self._cached(table, ordinal)

    def index_reverse_references(self, foreign_keys, owners):
        """Index row pointers once per used inverse FK, independently of its consumers."""
        self.db.execute("CREATE TABLE reverse_references (fk TEXT, parent INTEGER, child INTEGER, "
                        "PRIMARY KEY(fk, parent)) WITHOUT ROWID")
        for fk in foreign_keys:
            pointer = "$." + json.dumps(fk)
            try:
                self.db.execute("INSERT INTO reverse_references "
                                "SELECT ?, json_extract(parents, ?), ordinal FROM rows "
                                "WHERE tab=? AND json_extract(parents, ?) IS NOT NULL",
                                (fk, pointer, owners[fk], pointer))
            except sqlite3.IntegrityError as exc:
                raise ValueError("Scalar inverse reference has multiple matches: " + fk) from exc

    def follow_path(self, table, ordinal, data, parents, path, columns, owners):
        """Read a validated scalar FK route using the stored row pointers."""
        for fk in path:
            if owners[fk] == table:
                table, ordinal = columns[fk].foreign_table, parents.get(fk)
            else:
                table = owners[fk]
                child = self.db.execute("SELECT child FROM reverse_references WHERE fk=? AND parent=?",
                                        (fk, ordinal)).fetchone()
                ordinal = child[0] if child else None
            if ordinal is None:
                return None
            data, parents = self.get(table, ordinal)
        return data

    def update(self, table, ordinal, canonical):
        self.db.execute("UPDATE rows SET canonical=? WHERE tab=? AND ordinal=?", (to_json(canonical), table, ordinal))
        self._cached.cache_clear()

    def visible(self, table, ordinal, values, representations):
        self.db.execute("UPDATE rows SET visible=?,representations=? WHERE tab=? AND ordinal=?", (to_json(values), to_json(representations), table, ordinal))

    def unique(self, column, value, entity):
        if value is None:
            return
        token, key = to_json(value), to_json(entity)
        previous = self.db.execute("SELECT entity FROM unique_values WHERE col=? AND value=?", (column, token)).fetchone()
        if previous and previous[0] != key:
            raise ValueError("Uniqueness collision across distinct entities: " + column)
        self.db.execute("INSERT OR IGNORE INTO unique_values VALUES (?,?,?)", (column, token, key))

    def collision(self, column, canonical, visible):
        if visible is None:
            return
        token, underlying = to_json(visible), to_json(canonical)
        previous = self.db.execute("SELECT canonical FROM rendered_values WHERE col=? AND value=?", (column, token)).fetchone()
        if previous and previous[0] != underlying:
            raise ValueError("Transformation collision between distinct canonical values: " + column)
        self.db.execute("INSERT OR IGNORE INTO rendered_values VALUES (?,?,?)", (column, token, underlying))

    def close(self):
        self.db.close()
