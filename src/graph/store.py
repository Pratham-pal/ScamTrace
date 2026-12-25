"""Knowledge graph of cases and the entities they mention.

Nodes:  Case, Phone, UPI, URL, Brand, ScamType
Edges:  (Case)-[:MENTIONS_PHONE]->(Phone)   (Case)-[:MENTIONS_UPI]->(UPI)
        (Case)-[:CONTAINS_URL]->(URL)       (Case)-[:IMPERSONATES]->(Brand)
        (Case)-[:HAS_TYPE]->(ScamType)

Two interchangeable backends implement the same two primitives:
    InMemoryGraph  dictionaries; no server needed (used for tests, evaluation, demos)
    Neo4jGraph     the same schema in Neo4j (see docker-compose.yml)

All linking logic (`find_linked_cases`) is written once, on top of those primitives.

Linking rule (README): phones and UPI IDs link cases. A shared URL is optional (it is
weaker evidence). A shared brand NEVER links cases by default, because many unrelated
scams impersonate the same company.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field

from src.entities.extract import Entities, extract_entities, mask_value

DEFAULT_LINK_TYPES = ("phone", "upi")
ALL_KINDS = ("phone", "upi", "url", "brand")


@dataclass
class CaseRecord:
    id: str
    scam_type: str | None = None
    phones: list[str] = field(default_factory=list)
    upis: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    brands: list[str] = field(default_factory=list)

    @classmethod
    def from_text(cls, case_id: str, text: str, scam_type: str | None) -> "CaseRecord":
        e = extract_entities(text)
        return cls(case_id, scam_type, e.phones, e.upi_ids, e.urls, e.brands)

    def values(self, kind: str) -> list[str]:
        return {"phone": self.phones, "upi": self.upis, "url": self.urls, "brand": self.brands}[kind]


@dataclass
class LinkedCase:
    case_id: str
    scam_type: str | None
    shared: dict[str, list[str]]       # entity kind -> shared normalised values
    hop: int = 1                       # 1 = shares an entity with the message; 2 = shares one with a hop-1 case


class GraphStore(ABC):
    """The two primitives every backend provides."""

    @abstractmethod
    def add_case(self, case: CaseRecord) -> None: ...

    @abstractmethod
    def cases_mentioning(self, values: dict[str, list[str]]) -> dict[str, dict[str, list[str]]]:
        """{kind: [value, ...]} -> {case_id: {kind: [matching values]}}"""

    @abstractmethod
    def get_case(self, case_id: str) -> CaseRecord | None: ...

    @abstractmethod
    def stats(self) -> dict[str, int]: ...

    def add_cases(self, cases: list[CaseRecord]) -> None:
        for c in cases:
            self.add_case(c)


# --------------------------------------------------------------------------- #
# In-memory backend
# --------------------------------------------------------------------------- #

class InMemoryGraph(GraphStore):
    def __init__(self) -> None:
        self._cases: dict[str, CaseRecord] = {}
        self._index: dict[str, dict[str, set[str]]] = {k: defaultdict(set) for k in ALL_KINDS}

    def add_case(self, case: CaseRecord) -> None:
        self._cases[case.id] = case
        for kind in ALL_KINDS:
            for v in case.values(kind):
                self._index[kind][v].add(case.id)

    def cases_mentioning(self, values):
        out: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for kind, vals in values.items():
            for v in vals:
                for cid in self._index[kind].get(v, ()):
                    out[cid][kind].append(v)
        return {cid: dict(kinds) for cid, kinds in out.items()}

    def get_case(self, case_id):
        return self._cases.get(case_id)

    def stats(self):
        nodes = {"Case": len(self._cases), **{_LABEL[k][0]: len(self._index[k]) for k in ALL_KINDS}}
        edges = sum(len(c.values(k)) for c in self._cases.values() for k in ALL_KINDS)
        return {**nodes, "relationships": edges}


# --------------------------------------------------------------------------- #
# Neo4j backend
# --------------------------------------------------------------------------- #

_LABEL = {"phone": ("Phone", "MENTIONS_PHONE"), "upi": ("UPI", "MENTIONS_UPI"),
          "url": ("URL", "CONTAINS_URL"), "brand": ("Brand", "IMPERSONATES")}


class Neo4jGraph(GraphStore):
    """Same schema in Neo4j. Needs a running server (docker compose up -d).

    NOTE: this backend is written against the Neo4j 5 Cypher and Python driver
    documentation, and its query construction is unit-tested with a fake driver. It
    has not been run against a live Neo4j server in this project's development
    environment (no Docker was available)."""

    def __init__(self, uri: str, user: str, password: str, database: str | None = None, driver=None):
        if driver is None:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(uri, auth=(user, password))
        self._driver, self._database = driver, database

    def close(self) -> None:
        self._driver.close()

    def _run(self, query: str, **params):
        with self._driver.session(database=self._database) as session:
            return list(session.run(query, **params))

    def create_constraints(self) -> None:
        self._run("CREATE CONSTRAINT case_id IF NOT EXISTS FOR (c:Case) REQUIRE c.id IS UNIQUE")
        for kind, (label, _) in _LABEL.items():
            self._run(f"CREATE CONSTRAINT {kind}_value IF NOT EXISTS FOR (n:{label}) REQUIRE n.value IS UNIQUE")
        self._run("CREATE CONSTRAINT scamtype_name IF NOT EXISTS FOR (t:ScamType) REQUIRE t.name IS UNIQUE")

    def add_case(self, case: CaseRecord) -> None:
        self._run("MERGE (c:Case {id: $id})", id=case.id)
        if case.scam_type:
            self._run("MATCH (c:Case {id: $id}) MERGE (t:ScamType {name: $t}) MERGE (c)-[:HAS_TYPE]->(t)", id=case.id, t=case.scam_type)
        for kind, (label, rel) in _LABEL.items():
            for value in case.values(kind):
                self._run(f"MATCH (c:Case {{id: $id}}) MERGE (n:{label} {{value: $v}}) MERGE (c)-[:{rel}]->(n)", id=case.id, v=value)

    def cases_mentioning(self, values):
        out: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for kind, vals in values.items():
            if not vals:
                continue
            label, rel = _LABEL[kind]
            rows = self._run(
                f"UNWIND $vals AS v MATCH (c:Case)-[:{rel}]->(n:{label} {{value: v}}) RETURN c.id AS case_id, n.value AS value",
                vals=list(vals),
            )
            for row in rows:
                out[row["case_id"]][kind].append(row["value"])
        return {cid: dict(kinds) for cid, kinds in out.items()}

    def get_case(self, case_id):
        rows = self._run(
            "MATCH (c:Case {id: $id}) OPTIONAL MATCH (c)-[:HAS_TYPE]->(t:ScamType) "
            "OPTIONAL MATCH (c)-[:MENTIONS_PHONE]->(p:Phone) OPTIONAL MATCH (c)-[:MENTIONS_UPI]->(u:UPI) "
            "OPTIONAL MATCH (c)-[:CONTAINS_URL]->(l:URL) OPTIONAL MATCH (c)-[:IMPERSONATES]->(b:Brand) "
            "RETURN c.id AS id, t.name AS scam_type, collect(DISTINCT p.value) AS phones, collect(DISTINCT u.value) AS upis, "
            "collect(DISTINCT l.value) AS urls, collect(DISTINCT b.value) AS brands",
            id=case_id,
        )
        if not rows or rows[0]["id"] is None:
            return None
        r = rows[0]
        return CaseRecord(r["id"], r["scam_type"], r["phones"], r["upis"], r["urls"], r["brands"])

    def stats(self):
        rows = self._run("MATCH (n) RETURN labels(n)[0] AS label, count(n) AS n")
        out = {r["label"]: r["n"] for r in rows}
        out["relationships"] = self._run("MATCH ()-[r]->() RETURN count(r) AS n")[0]["n"]
        return out


def readme_linked_case_query() -> str:
    """The Cypher from the README, for linking an EXISTING case to earlier cases."""
    return (
        "MATCH (c:Case {id: $case_id})-[:MENTIONS_UPI|MENTIONS_PHONE]->(e)\n"
        "      <-[:MENTIONS_UPI|MENTIONS_PHONE]-(other:Case)\n"
        "WHERE other.id <> c.id\n"
        "RETURN other.id AS linked_case, collect(DISTINCT e.value) AS shared_entities\n"
        "ORDER BY size(shared_entities) DESC\n"
        "LIMIT 10"
    )


# --------------------------------------------------------------------------- #
# Linking (backend independent)
# --------------------------------------------------------------------------- #

def find_linked_cases(
    store: GraphStore,
    entities: Entities,
    link_types: tuple[str, ...] = DEFAULT_LINK_TYPES,
    hops: int = 1,
    exclude: set[str] | None = None,
    limit: int = 10,
) -> list[LinkedCase]:
    """Cases connected to a message through shared entities.

    hops=1: cases that share at least one entity of `link_types` with the message.
    hops=2: also cases that share an entity with a hop-1 case (a wider net around a
            ring, at the price of more false links through borrowed entities).
    Ordered by number of shared entities, then case id (deterministic)."""
    exclude = exclude or set()
    query = {
        "phone": entities.phones, "upi": entities.upi_ids, "url": entities.urls, "brand": entities.brands,
    }
    first = store.cases_mentioning({k: query[k] for k in link_types})
    found: dict[str, LinkedCase] = {}
    for cid, shared in first.items():
        if cid not in exclude:
            case = store.get_case(cid)
            found[cid] = LinkedCase(cid, case.scam_type if case else None, shared, hop=1)

    if hops >= 2:
        frontier = list(found)
        for cid in frontier:
            case = store.get_case(cid)
            if case is None:
                continue
            second = store.cases_mentioning({k: case.values(k) for k in link_types if k != "brand"})
            for other, shared in second.items():
                if other in found or other in exclude or other == cid:
                    continue
                o = store.get_case(other)
                found[other] = LinkedCase(other, o.scam_type if o else None, shared, hop=2)

    ranked = sorted(found.values(), key=lambda l: (l.hop, -sum(len(v) for v in l.shared.values()), l.case_id))
    return ranked[:limit]


_KIND_LABEL = {"phone": "Phone number", "upi": "UPI ID", "url": "Link", "brand": "Brand"}


def graph_evidence(store: GraphStore, entities: Entities, link_types: tuple[str, ...] = DEFAULT_LINK_TYPES) -> list[dict]:
    """Evidence items in the README output format, one per shared entity.

    Example: {"source": "graph", "detail": "UPI ID k***@examplebank shared with 2 earlier cases",
              "cases": ["CASE-014", "CASE-032"]}"""
    values = {"phone": entities.phones, "upi": entities.upi_ids, "url": entities.urls, "brand": entities.brands}
    items = []
    for kind in link_types:
        if not values[kind]:
            continue
        hits = store.cases_mentioning({kind: values[kind]})
        by_value: dict[str, list[str]] = defaultdict(list)
        for cid, shared in hits.items():
            for v in shared.get(kind, []):
                by_value[v].append(cid)
        for value, cids in sorted(by_value.items()):
            cids = sorted(cids)
            n = len(cids)
            items.append({
                "source": "graph", "entity_type": kind,
                "detail": f"{_KIND_LABEL[kind]} {mask_value(kind, value)} shared with {n} earlier case{'s' if n != 1 else ''}",
                "cases": cids,
            })
    return items
