"""Generate synthetic linked cases for the knowledge graph.

    python -m src.graph.cases           # writes data/synthetic_cases.json

Everything here is invented. The structure imitates what the graph is meant to
find, and it deliberately includes things that make linking imperfect:

* Scam rings. Each ring owns a small pool of phones, UPI IDs and URLs; every case
  from the ring uses only the entities that appear in its message body, picked from
  the pool. So two cases of one ring do not always share an entity.
* Different spellings. The same phone / UPI / URL is written in several formats, so
  linking only works if extraction and normalisation work.
* Borrowed entities. A few unrelated cases reuse a ring's entity (a recycled or spoofed
  number). A shared entity is a signal, not proof.
* Brand decoys. Rings and isolated cases impersonate the same brands, so a shared
  brand alone says nothing.

Ground truth (`ring`) is stored in the file for evaluation only; the graph never sees it.
"""
from __future__ import annotations

import json
import random
import string
from pathlib import Path

from src.data.templates import BODIES, _BRANDS, _fill
from src.entities.extract import extract_entities

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "synthetic_cases.json"
SCAM_TYPES = ["fake_kyc", "refund", "job_offer", "upi_collect", "other_scam"]

_NAMES = ["kyc-update", "refund.desk", "helpdesk", "payment-care", "rewards", "verify", "customer.care",
          "hr-recruit", "claim-now", "prize", "ordersupport", "cashback", "easyjobs", "seller.pay", "loan.help", "tax.refund"]
_PROVIDERS = ["examplebank", "demopay", "testupi", "sampleupi", "okaxis", "ybl", "paytm", "oksbi"]
_WORDS = ["kyc-update", "secure-verify", "refund-claim", "bank-support", "quick-loan", "jobs-apply", "reward-center",
          "pay-now", "account-safe", "verify-id", "claim-prize", "update-pan", "tasks-earn", "festival-offer"]
_TLDS = ["xyz", "top", "link", "in", "online", "site", "club", "info", "cc"]


class _Pool:
    """Hands out entity values that have never been used before."""

    def __init__(self, rng: random.Random):
        self.rng, self.used = rng, set()

    def _unique(self, make) -> str:
        while True:
            value = make()
            if value not in self.used:
                self.used.add(value)
                return value

    def phone(self) -> str:
        return self._unique(lambda: self.rng.choice("6789") + "".join(self.rng.choice(string.digits) for _ in range(9)))

    def upi(self) -> str:
        r = self.rng
        return self._unique(lambda: f"{r.choice(_NAMES)}{''.join(r.choice(string.digits) for _ in range(r.choice([2, 3, 4])))}@{r.choice(_PROVIDERS)}")

    def url(self) -> str:
        r = self.rng
        return self._unique(lambda: f"{r.choice(_WORDS)}{''.join(r.choice(string.digits) for _ in range(r.choice([2, 3])))}.{r.choice(_TLDS)}"
                                    + r.choice(["", "", "/kyc", "/claim", "/pay"]))


# --- different ways of writing the same entity ------------------------------

def spell_phone(number: str, rng: random.Random) -> str:
    style = rng.choice(["plain", "split", "plus91", "dash", "plus91plain"])
    return {
        "plain": number, "split": f"{number[:5]} {number[5:]}", "plus91": f"+91 {number[:5]} {number[5:]}",
        "dash": f"{number[:5]}-{number[5:]}", "plus91plain": f"+91{number}",
    }[style]


def spell_upi(upi: str, rng: random.Random) -> str:
    return rng.choice([upi, upi, upi.upper(), upi.title()])


def spell_url(url: str, rng: random.Random) -> str:
    out = rng.choice(["https://", "http://", "", "www."]) + (url.upper() if rng.random() < 0.1 else url)
    return out + ("/" if "/" not in url and rng.random() < 0.15 else "")


def _entities_for_body(body: str, entities: dict[str, str], rng: random.Random) -> dict[str, str]:
    """Fill the entity slots of a body with the given (canonical) values, spelled randomly."""
    overrides = {}
    if "{phone}" in body and "phone" in entities:
        overrides["phone"] = spell_phone(entities["phone"], rng)
    if "{upi}" in body and "upi" in entities:
        overrides["upi"] = spell_upi(entities["upi"], rng)
    if "{url}" in body and "url" in entities:
        overrides["url"] = spell_url(entities["url"], rng)
    return overrides


def _make_message(scam_type: str, entities: dict[str, list[str]], brand: str, rng: random.Random, pool: _Pool) -> tuple[str, dict[str, str]]:
    """Build one message. Returns (text, latent canonical entities that appear in it)."""
    body = rng.choice(BODIES[scam_type])
    picked: dict[str, str] = {}
    for kind, slot in (("phone", "{phone}"), ("upi", "{upi}"), ("url", "{url}")):
        if slot in body:
            picked[kind] = rng.choice(entities[kind]) if entities.get(kind) else getattr(pool, kind)()
    overrides = _entities_for_body(body, picked, rng)
    overrides["brand"] = brand
    return _fill(body, rng, overrides), picked


def generate(seed: int = 21, n_rings: int = 14, n_isolated: int = 150, n_new_ring: int = 45,
             n_new_isolated: int = 40, borrow_rate: float = 0.06) -> dict:
    rng = random.Random(seed)
    pool = _Pool(rng)

    rings = []
    for r in range(n_rings):
        main_type = SCAM_TYPES[r % len(SCAM_TYPES)]
        rings.append({
            "id": f"RING-{r + 1:02d}", "types": [main_type] + ([rng.choice(SCAM_TYPES)] if rng.random() < 0.3 else []),
            "brands": rng.sample(_BRANDS, rng.choice([1, 2])),
            "entities": {"phone": [pool.phone() for _ in range(2)], "upi": [pool.upi() for _ in range(2)], "url": [pool.url() for _ in range(rng.choice([1, 2]))]},
            "size": rng.randint(5, 12),
        })

    cases, case_no = [], 0

    def add(text: str, scam_type: str, ring: str | None, latent: dict, borrowed: bool = False) -> None:
        nonlocal case_no
        case_no += 1
        cases.append({"id": f"CASE-{case_no:03d}", "text": text, "scam_type": scam_type, "ring": ring,
                      "latent_entities": latent, "borrowed_entity": borrowed})

    # Ring cases and isolated cases are shuffled together so ids carry no information.
    pending: list[tuple] = []
    for ring in rings:
        for _ in range(ring["size"]):
            st = rng.choice(ring["types"])
            text, latent = _make_message(st, ring["entities"], rng.choice(ring["brands"]), rng, pool)
            pending.append((text, st, ring["id"], latent, False))
    all_ring_entities = [(k, v) for ring in rings for k, vals in ring["entities"].items() for v in vals]
    for _ in range(n_isolated):
        st = rng.choice(SCAM_TYPES)
        text, latent = _make_message(st, {}, rng.choice(_BRANDS), rng, pool)
        borrowed = False
        if rng.random() < borrow_rate:  # recycled / spoofed entity from some ring
            kind, value = rng.choice(all_ring_entities)
            body = rng.choice([b for b in BODIES[st] if "{" + kind + "}" in b] or BODIES[st])
            if "{" + kind + "}" in body:
                latent = {kind: value}
                text = _fill(body, rng, {**_entities_for_body(body, latent, rng), "brand": rng.choice(_BRANDS)})
                borrowed = True
        pending.append((text, st, None, latent, borrowed))
    rng.shuffle(pending)
    for item in pending:
        add(*item)

    new_messages = []
    for i in range(n_new_ring):
        ring = rng.choice(rings)
        st = rng.choice(ring["types"])
        text, latent = _make_message(st, ring["entities"], rng.choice(ring["brands"]), rng, pool)
        new_messages.append({"id": f"NEW-{i + 1:03d}", "text": text, "scam_type": st, "ring": ring["id"], "latent_entities": latent})
    for i in range(n_new_isolated):
        st = rng.choice(SCAM_TYPES)
        text, latent = _make_message(st, {}, rng.choice(_BRANDS), rng, pool)
        new_messages.append({"id": f"NEW-{n_new_ring + i + 1:03d}", "text": text, "scam_type": st, "ring": None, "latent_entities": latent})
    rng.shuffle(new_messages)

    # Sanity: what the extractor sees must agree with what we planted.
    for c in cases + new_messages:
        got = extract_entities(c["text"])
        planted = c["latent_entities"]
        for kind, found in (("phone", got.phones), ("upi", got.upi_ids), ("url", got.urls)):
            if kind in planted and not any(planted[kind].lower().split("/")[0] in f for f in found):
                c.setdefault("extraction_warnings", []).append(kind)
    return {
        "note": "Synthetic. All phone numbers, UPI IDs and URLs are invented. 'ring' and 'latent_entities' are evaluation ground truth and are never loaded into the graph.",
        "seed": seed, "rings": rings, "cases": cases, "new_messages": new_messages,
    }


if __name__ == "__main__":
    data = generate()
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    warn = sum(1 for c in data["cases"] + data["new_messages"] if c.get("extraction_warnings"))
    print(f"wrote {len(data['cases'])} cases, {len(data['new_messages'])} new messages, {len(data['rings'])} rings -> {OUT}")
    print(f"messages where the extractor missed a planted entity: {warn}")
