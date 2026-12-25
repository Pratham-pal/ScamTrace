from src.entities.extract import extract_entities
from src.graph.store import (
    CaseRecord,
    InMemoryGraph,
    Neo4jGraph,
    find_linked_cases,
    graph_evidence,
    readme_linked_case_query,
)


def _graph():
    g = InMemoryGraph()
    texts = {
        "CASE-014": "Dear customer, your KYC expires today. Pay Rs 10 to kyc-update@examplebank or call 90000 00000 to avoid block. HDFC Bank",
        "CASE-032": "Update KYC now: pay to KYC-UPDATE@ExampleBank. HDFC Bank",
        "CASE-040": "Refund pending, call +91 90000-00000. SBI",
        "CASE-050": "Win a prize at http://claim-prize.xyz/a now. HDFC Bank",
        "CASE-060": "Your HDFC Bank account will be blocked, call 9111122222",
    }
    for cid, text in texts.items():
        g.add_case(CaseRecord.from_text(cid, text, "fake_kyc"))
    return g


def test_graph_stores_normalised_entities():
    c = _graph().get_case("CASE-040")
    assert c.phones == ["9000000000"]


def test_different_spellings_link_via_upi_and_phone():
    g = _graph()
    links = find_linked_cases(g, extract_entities("pay kyc-update@examplebank or call 090000 00000"))
    ids = [l.case_id for l in links]
    assert set(ids) == {"CASE-014", "CASE-032", "CASE-040"}
    assert ids[0] == "CASE-014"  # shares both the UPI ID and the phone, so it ranks first
    assert set(links[0].shared) == {"phone", "upi"}


def test_shared_brand_alone_does_not_link_by_default():
    g = _graph()
    assert find_linked_cases(g, extract_entities("Your HDFC Bank KYC is pending")) == []


def test_brand_linking_is_available_only_when_asked_for():
    g = _graph()
    links = find_linked_cases(g, extract_entities("Your HDFC Bank KYC is pending"), link_types=("brand",))
    assert {l.case_id for l in links} == {"CASE-014", "CASE-032", "CASE-050", "CASE-060"}


def test_url_links_only_when_enabled():
    g = _graph()
    e = extract_entities("visit https://www.CLAIM-PRIZE.xyz/a")
    assert find_linked_cases(g, e) == []
    assert [l.case_id for l in find_linked_cases(g, e, link_types=("phone", "upi", "url"))] == ["CASE-050"]


def test_two_hops_reach_cases_that_only_share_with_a_neighbour():
    g = InMemoryGraph()
    g.add_case(CaseRecord("A", phones=["9000000001"], upis=["x@okaxis"]))
    g.add_case(CaseRecord("B", upis=["x@okaxis"], phones=["9000000002"]))
    g.add_case(CaseRecord("C", phones=["9000000002"]))
    e = extract_entities("call 9000000001")
    assert [l.case_id for l in find_linked_cases(g, e, hops=1)] == ["A"]
    two = find_linked_cases(g, e, hops=2)
    assert [(l.case_id, l.hop) for l in two] == [("A", 1), ("B", 2)]  # C is 3 hops away


def test_exclude_and_limit():
    g = _graph()
    e = extract_entities("kyc-update@examplebank")
    assert [l.case_id for l in find_linked_cases(g, e, exclude={"CASE-014"})] == ["CASE-032"]
    assert len(find_linked_cases(g, e, limit=1)) == 1


def test_graph_evidence_masks_values_and_counts_cases():
    g = _graph()
    items = graph_evidence(g, extract_entities("kyc-update@examplebank, call 9000000000"))
    by_type = {i["entity_type"]: i for i in items}
    assert by_type["upi"]["detail"] == "UPI ID k***@examplebank shared with 2 earlier cases"
    assert by_type["upi"]["cases"] == ["CASE-014", "CASE-032"]
    assert by_type["phone"]["detail"] == "Phone number 90******00 shared with 2 earlier cases"
    assert "kyc-update" not in str(items) and "9000000000" not in str(items)


def test_stats():
    s = _graph().stats()
    assert s["Case"] == 5 and s["Phone"] == 2 and s["UPI"] == 1


# ---- Neo4j backend: query construction with a fake driver -------------------

class _FakeSession:
    def __init__(self, log, rows):
        self.log, self.rows = log, rows

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, query, **params):
        self.log.append((" ".join(query.split()), params))
        return self.rows.pop(0) if self.rows else []


class _FakeDriver:
    def __init__(self, rows=None):
        self.log, self.rows = [], rows or []

    def session(self, database=None):
        return _FakeSession(self.log, self.rows)

    def close(self):
        pass


def test_neo4j_add_case_uses_merge_with_schema_names():
    d = _FakeDriver()
    Neo4jGraph("", "", "", driver=d).add_case(CaseRecord("C1", "fake_kyc", ["9000000000"], ["a@okaxis"], ["x.xyz"], ["HDFC Bank"]))
    text = "\n".join(q for q, _ in d.log)
    for expected in ("MERGE (c:Case {id: $id})", "MERGE (t:ScamType", "MENTIONS_PHONE", "MENTIONS_UPI", "CONTAINS_URL", "IMPERSONATES", "HAS_TYPE"):
        assert expected in text
    assert all("$" in q or "constraint" in q.lower() for q, _ in d.log)  # values always passed as parameters


def test_neo4j_cases_mentioning_parses_rows():
    d = _FakeDriver(rows=[[{"case_id": "CASE-1", "value": "x@okaxis"}, {"case_id": "CASE-2", "value": "x@okaxis"}]])
    out = Neo4jGraph("", "", "", driver=d).cases_mentioning({"upi": ["x@okaxis"], "phone": []})
    assert out == {"CASE-1": {"upi": ["x@okaxis"]}, "CASE-2": {"upi": ["x@okaxis"]}}
    query, params = d.log[0]
    assert "MENTIONS_UPI" in query and "UNWIND $vals" in query and params == {"vals": ["x@okaxis"]}


def test_readme_cypher_is_parameterised_and_excludes_self():
    q = readme_linked_case_query()
    assert "$case_id" in q and "other.id <> c.id" in q and "LIMIT 10" in q
