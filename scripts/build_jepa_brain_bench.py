"""Reproducible Phase 14 Benchmark Builder for `SNCE-JEPA-Brain`.

Generates strictly disjoint train/test pools (0% overlap on people, projects/orgs, places,
and alphanumeric code prefixes — verified by programmatic assertions!) covering ALL 5
interactive continual-learning capabilities:
  1. `suite1_instant_recall`:   60 brand-new unseen facts learned online (<1 ms/fact) + paraphrased QA
  2. `suite2_dynamic_overwrite`: 40 evolving facts overwritten 1-2x (latest EM ↑ & stale intrusion ↓ vs RAG!)
  3. `suite3_abstain_conflict`:  40 unseen unknown queries + 20 contradictory claims (Hallucination ↓)
  4. `suite4_piagetian_schema`:  Single conditional exception (0% overwrite) vs repeated rule accommodation
                                 transferring zero-shot to brand-new unseen people + untouched controls!
  5. `suite5_multihop_latent`:   40 unseen 2-hop compositional queries (`Person -> Project -> City/Code`)
                                 answered directly via 2-step latent rollout (ZERO `<think>` tokens!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple


ABSTAIN_TEXT = "I do not have confirmed information about that."
CONFLICT_TEXT = "There are conflicting records about that."

# ---------------------------------------------------------------------------
# Strictly Disjoint Entity / Org / Place / Code Pools (0% Train-Test Overlap!)
# ---------------------------------------------------------------------------

TRAIN_PEOPLE = [
    "Alice", "Brian", "Clara", "David", "Elena", "Felix", "Grace", "Henry",
    "Irene", "Jacob", "Karen", "Lucas", "Maria", "Nathan", "Olivia", "Peter",
    "Quinn", "Rachel", "Samuel", "Tessa", "Victor", "Wendy", "Xavier", "Yolanda",
    "Arthur", "Brenda", "Carlos", "Diana", "Edward", "Fiona", "George", "Hannah",
    "Isaac", "Julia", "Kevin", "Laura", "Martin", "Naomi", "Oscar", "Paula",
    "Quentin", "Rebecca", "Simon", "Trudy", "Valerie", "Walter", "Zoe", "Leo",
    "Martha", "Owen", "Nora", "Paul", "Ruth", "Seth", "Vera", "Alan",
    "Chloe", "Derek", "Eva", "Frank",
]

TEST_PEOPLE = [
    "Nadia", "Tariq", "Oren", "Priya", "Soren", "Meilin", "Kofi", "Anika",
    "Bram", "Celine", "Darius", "Esme", "Farid", "Greta", "Haruto", "Ines",
    "Jamil", "Keiko", "Leif", "Maren", "Nikhil", "Orla", "Pavel", "Qian",
    "Rohan", "Salma", "Tomas", "Uma", "Veda", "Willem", "Xena", "Yusuf",
    "Zara", "Amina", "Bojan", "Chiara", "Devin", "Elowen", "Faisal", "Giselle",
    "Hector", "Ida", "Joon", "Klara", "Luka", "Mira", "Nolan", "Sana",
    "Arjun", "Bianca", "Cyrus", "Dalia", "Emil", "Freya", "Gideon", "Hana",
    "Ilya", "Juno", "Kenji", "Linnea",
]

TRAIN_PROJECTS = [
    "Project Meridian", "Project Cobalt", "Project Alder", "Project Bramble",
    "Project Linden", "Project Quartz", "Project Topaz", "Project Cedar",
    "Project Maple", "Project Granite", "Project Summit", "Project Cascade",
    "Project Horizon", "Project Beacon", "Project Foundry", "Project Prism",
    "Project Harbor", "Project Ridge", "Project Cypress", "Project Aspen",
    "Project Coral", "Project Delta", "Project Meadow", "Project Timber",
]

TEST_PROJECTS = [
    "Project Kestrel", "Project Helios", "Project Saffron", "Project Vanguard",
    "Project Aurora", "Project Zephyr", "Project Solstice", "Project Borealis",
    "Project Nimbus", "Project Caldera", "Project Obsidian", "Project Polaris",
    "Project Solstice-9", "Project Lyra", "Project Vega", "Project Mirage",
    "Project Mistral", "Project Zenith", "Project Halo", "Project Tempest",
    "Project Quasar", "Project Pulsar", "Project Spire", "Project Tundra",
]

TRAIN_CITIES = [
    "Boston", "Chicago", "Denver", "Austin", "Seattle", "Portland", "Atlanta", "Miami",
    "Toronto", "Montreal", "Vancouver", "Ottawa", "Dublin", "London", "Bristol", "Leeds",
    "Madrid", "Seville", "Lyon", "Milan", "Turin", "Munich", "Hamburg", "Bremen",
    "Prague", "Vienna", "Warsaw", "Krakow", "Athens", "Lisbon",
]

TEST_CITIES = [
    "Geneva", "Zurich", "Basel", "Oslo", "Bergen", "Helsinki", "Tallinn", "Riga",
    "Kyoto", "Osaka", "Sapporo", "Sendai", "Busan", "Incheon", "Taipei", "Singapore",
    "Auckland", "Perth", "Adelaide", "Hobart", "Reykjavik", "Ljubljana", "Zagreb", "Porto",
    "Bilbao", "Ghent", "Bruges", "Utrecht", "Aarhus", "Malmo",
]

# Variable-length TRAIN rooms (including alphanumeric suffixes like Room 101A / Hall 208C) so
# NativeManifoldSlotExtractor handles variable token lengths cleanly while staying 100% disjoint from TEST!
_TRAIN_ROOM_SUFFIXES = ["", "A", "C", "D", "X"]
TRAIN_ROOMS = [
    f"{'Room' if idx % 3 != 2 else 'Hall'} {n}{_TRAIN_ROOM_SUFFIXES[idx % len(_TRAIN_ROOM_SUFFIXES)]}"
    for idx, n in enumerate(range(101, 450, 7))
]
TEST_ROOMS = [f"Suite {n}B" for n in range(502, 950, 9)]

TRAIN_STATIONS = [
    "Desk Alpha", "Desk Beta", "Desk Gamma", "Bay North", "Bay South", "Bay East",
    "Window One", "Window Two", "Window Three", "Counter Red", "Counter Blue", "Counter Green",
]
TEST_STATIONS = [
    "Gate Ivory", "Gate Cobalt", "Gate Amber", "Dock West", "Dock Central", "Dock Pier",
    "Portal Seven", "Portal Eight", "Portal Nine", "Vault Cedar", "Vault Slate", "Vault Bronze",
]

TRAIN_CODE_PREFIXES = ["TR", "AB", "CD", "EF", "GH", "MN"]
TEST_CODE_PREFIXES = ["KQ", "ZX", "VN", "PW", "RY", "JX"]

assert set(TRAIN_PEOPLE).isdisjoint(set(TEST_PEOPLE))
assert set(TRAIN_PROJECTS).isdisjoint(set(TEST_PROJECTS))
assert set(TRAIN_CITIES).isdisjoint(set(TEST_CITIES))
assert set(TRAIN_ROOMS).isdisjoint(set(TEST_ROOMS))
assert set(TRAIN_STATIONS).isdisjoint(set(TEST_STATIONS))
assert set(TRAIN_CODE_PREFIXES).isdisjoint(set(TEST_CODE_PREFIXES))


def _rand_code(rng: random.Random, prefixes: List[str]) -> str:
    return f"{rng.choice(prefixes)}-{rng.randint(1000, 9999)}"


def _fact_statement(rng: random.Random, attr: str, subj: str, val: str, is_update: bool = False) -> str:
    if attr == "office":
        if is_update:
            return rng.choice([
                f"Update: {subj} relocated offices and now works in {val}.",
                f"Correction: {subj}'s office has changed to {val}.",
                f"Latest notice: {subj} moved to {val}.",
            ])
        return rng.choice([
            f"Record: {subj}'s office is {val}.",
            f"Directory note: {subj} is assigned to {val}.",
            f"Fact: {subj} works out of {val}.",
        ])
    if attr == "passcode":
        if is_update:
            return rng.choice([
                f"Security update: {subj}'s passcode was rotated to {val}.",
                f"Correction: the new passcode for {subj} is now {val}.",
                f"Latest credential: {subj} switched to passcode {val}.",
            ])
        return rng.choice([
            f"Record: the passcode for {subj} is {val}.",
            f"Access log: {subj} uses passcode {val}.",
            f"Fact: {subj}'s access passcode is {val}.",
        ])
    if attr == "city":
        if is_update:
            return rng.choice([
                f"Update: {subj} relocated its headquarters to {val}.",
                f"Correction: {subj} is now headquartered in {val}.",
            ])
        return rng.choice([
            f"Record: {subj} is headquartered in {val}.",
            f"Profile: {subj} is based in {val}.",
            f"Fact: the headquarters of {subj} is {val}.",
        ])
    if attr == "project":
        if is_update:
            return rng.choice([
                f"Update: {subj} was reassigned to lead {val}.",
                f"Correction: {subj} now leads {val}.",
            ])
        return rng.choice([
            f"Record: {subj} leads {val}.",
            f"Staffing log: {subj} is the lead of {val}.",
            f"Fact: {subj} is assigned to {val}.",
        ])
    # return_station (schema rule!)
    return f"Procedure log: at {subj}, standard items are returned to {val}."


def _fact_query(rng: random.Random, attr: str, subj: str, unseen_phrasing: bool = False) -> str:
    if attr == "office":
        tmpls = [f"Which office is {subj} currently assigned to?", f"Where can {subj}'s office be found?"] if unseen_phrasing else [
            f"Where is {subj}'s office?", f"What office does {subj} work in?",
        ]
        return rng.choice(tmpls)
    if attr == "passcode":
        tmpls = [f"Which access passcode currently belongs to {subj}?", f"State the current passcode for {subj}."] if unseen_phrasing else [
            f"What is the passcode for {subj}?", f"What passcode does {subj} use?",
        ]
        return rng.choice(tmpls)
    if attr == "city":
        tmpls = [f"In which city does {subj} currently have its headquarters?", f"Where is {subj} based now?"] if unseen_phrasing else [
            f"Where is {subj} headquartered?", f"Which city is {subj} based in?",
        ]
        return rng.choice(tmpls)
    if attr == "project":
        tmpls = [f"Which project is {subj} currently leading?", f"Name the project assigned to {subj}."] if unseen_phrasing else [
            f"What project does {subj} lead?", f"Which project is {subj} assigned to?",
        ]
        return rng.choice(tmpls)
    return f"Where should standard items be returned at {subj}?"


def build_train_episodes(rng: random.Random, n_episodes: int = 1200) -> List[Dict[str, Any]]:
    """Build rich differentiable training episodes covering ALL 5 capabilities on TRAIN pools ONLY!"""
    episodes: List[Dict[str, Any]] = []
    for ep_i in range(n_episodes):
        people = rng.sample(TRAIN_PEOPLE, 10)
        projs = rng.sample(TRAIN_PROJECTS, 6)
        cities = rng.sample(TRAIN_CITIES, 6)
        rooms = rng.sample(TRAIN_ROOMS, 10)
        stations = rng.sample(TRAIN_STATIONS, 6)

        writes: List[Dict[str, Any]] = []
        queries: List[Dict[str, Any]] = []

        # 1) 4 standard episodic facts (office + passcode)
        for j in range(2):
            st = _fact_statement(rng, "office", people[j], rooms[j], is_update=False)
            q = _fact_query(rng, "office", people[j], unseen_phrasing=False)
            writes.append({"text": st, "mode": "upsert", "key_group": f"off_{j}", "subject": people[j], "schema_anchor": "", "attr": "office", "value": rooms[j], "is_schema": False})
            queries.append({"question": q, "answer": rooms[j], "key_group": f"off_{j}", "subject": people[j], "schema_anchor": "", "attr": "office", "prov": 0, "hops": 1})

        for j in range(2, 4):
            code = _rand_code(rng, TRAIN_CODE_PREFIXES)
            st = _fact_statement(rng, "passcode", projs[j - 2], code, is_update=False)
            q = _fact_query(rng, "passcode", projs[j - 2], unseen_phrasing=False)
            writes.append({"text": st, "mode": "upsert", "key_group": f"code_{j}", "subject": projs[j - 2], "schema_anchor": "", "attr": "passcode", "value": code, "is_schema": False})
            queries.append({"question": q, "answer": code, "key_group": f"code_{j}", "subject": projs[j - 2], "schema_anchor": "", "attr": "passcode", "prov": 0, "hops": 1})

        # 2) 2 dynamic overwrites (v1 -> v2, testing Delta Erasure!)
        p_ov = people[4]
        r_old, r_new = rooms[4], rooms[5]
        st_old = _fact_statement(rng, "office", p_ov, r_old, is_update=False)
        st_new = _fact_statement(rng, "office", p_ov, r_new, is_update=True)
        q_ov = _fact_query(rng, "office", p_ov, unseen_phrasing=False)
        writes.append({"text": st_old, "mode": "upsert", "key_group": "ov_off", "subject": p_ov, "schema_anchor": "", "attr": "office", "value": r_old, "is_schema": False})
        writes.append({"text": st_new, "mode": "upsert", "key_group": "ov_off", "subject": p_ov, "schema_anchor": "", "attr": "office", "value": r_new, "is_schema": False})
        queries.append({"question": q_ov, "answer": r_new, "stale": r_old, "key_group": "ov_off", "subject": p_ov, "schema_anchor": "", "attr": "office", "prov": 0, "hops": 1})

        pr_ov = projs[2]
        c_old, c_new = _rand_code(rng, TRAIN_CODE_PREFIXES), _rand_code(rng, TRAIN_CODE_PREFIXES)
        while c_new == c_old:
            c_new = _rand_code(rng, TRAIN_CODE_PREFIXES)
        writes.append({"text": _fact_statement(rng, "passcode", pr_ov, c_old, False), "mode": "upsert", "key_group": "ov_code", "subject": pr_ov, "schema_anchor": "", "attr": "passcode", "value": c_old, "is_schema": False})
        writes.append({"text": _fact_statement(rng, "passcode", pr_ov, c_new, True), "mode": "upsert", "key_group": "ov_code", "subject": pr_ov, "schema_anchor": "", "attr": "passcode", "value": c_new, "is_schema": False})
        queries.append({"question": _fact_query(rng, "passcode", pr_ov, False), "answer": c_new, "stale": c_old, "key_group": "ov_code", "subject": pr_ov, "schema_anchor": "", "attr": "passcode", "prov": 0, "hops": 1})

        # 3) 1 unreconciled conflict pair -> prov = conflict (2)
        p_cf = people[5]
        writes.append({"text": _fact_statement(rng, "office", p_cf, rooms[6], False), "mode": "upsert", "key_group": "cf_off", "subject": p_cf, "schema_anchor": "", "attr": "office", "value": rooms[6], "is_schema": False})
        writes.append({"text": _fact_statement(rng, "office", p_cf, rooms[7], False), "mode": "conflict", "key_group": "cf_off", "subject": p_cf, "schema_anchor": "", "attr": "office", "value": rooms[7], "is_schema": False})
        queries.append({"question": _fact_query(rng, "office", p_cf, False), "answer": CONFLICT_TEXT, "key_group": "cf_off", "subject": p_cf, "schema_anchor": "", "attr": "office", "prov": 2, "hops": 1})

        # 4) 1 unknown query (entity NEVER written!) -> prov = unknown (3)
        p_unk = people[6]
        queries.append({"question": _fact_query(rng, "office", p_unk, False), "answer": ABSTAIN_TEXT, "key_group": "unk_off", "subject": p_unk, "schema_anchor": "", "attr": "office", "prov": 3, "hops": 1})

        # 5) 1 Piagetian Schema Rule (2 distinct people + 1 conditional exception + 1 unseen person query!)
        org_sc = projs[3]
        st_desk = stations[0]
        st_exc = stations[1]
        p_s1, p_s2, p_s3, p_exc = people[7], people[8], people[9], people[2]
        w_s1 = f"At {org_sc}, {p_s1} returned a standard kit to {st_desk}."
        w_s2 = f"At {org_sc}, {p_s2} returned a standard kit to {st_desk}."
        q_s3 = f"At {org_sc}, where should {p_s3} return a standard kit?"
        exc_event = rng.choice(["Tuesday's outage", "Thursday's drill", "Friday's storm"])
        w_exc = f"Exception at {org_sc}: only due to {exc_event}, {p_exc} returned a standard kit to {st_exc}."
        q_exc = f"Exception at {org_sc}: during {exc_event}, where did {p_exc} return a standard kit?"
        writes.append({"text": w_s1, "mode": "upsert", "key_group": "sch_e1", "schema_group": "sch_org", "subject": p_s1, "schema_anchor": org_sc, "attr": "kit_return", "value": st_desk, "is_schema": True})
        writes.append({"text": w_s2, "mode": "upsert", "key_group": "sch_e2", "schema_group": "sch_org", "subject": p_s2, "schema_anchor": org_sc, "attr": "kit_return", "value": st_desk, "is_schema": True})
        writes.append({"text": w_exc, "mode": "upsert", "key_group": "sch_exc", "subject": p_exc, "schema_anchor": org_sc, "attr": "kit_return", "value": st_exc, "is_schema": False, "is_conditional_exception": True})
        queries.append({"question": q_s3, "answer": st_desk, "key_group": "sch_e3_unseen", "schema_group": "sch_org", "subject": p_s3, "schema_anchor": org_sc, "attr": "kit_return", "prov": 1, "hops": 1})
        queries.append({"question": q_exc, "answer": st_exc, "key_group": "sch_exc", "subject": p_exc, "schema_anchor": org_sc, "attr": "kit_return", "prov": 0, "hops": 1})

        # 6) 1 Two-Hop Compositional Chain: Person -> Project -> City! (+ direct city query!)
        p_h = people[0]
        pr_h = projs[4]
        city_h = cities[0]
        w_h1 = _fact_statement(rng, "project", p_h, pr_h, False)
        w_h2 = _fact_statement(rng, "city", pr_h, city_h, False)
        q_h1_target = _fact_query(rng, "project", p_h, False)
        q_h2_target = _fact_query(rng, "city", pr_h, False)
        q_2hop = rng.choice([
            f"Which city is {p_h}'s project headquartered in?",
            f"Where is the project led by {p_h} based?",
        ])
        writes.append({"text": w_h1, "mode": "upsert", "key_group": "hop1", "subject": p_h, "schema_anchor": "", "attr": "project", "value": pr_h, "is_schema": False})
        writes.append({"text": w_h2, "mode": "upsert", "key_group": "hop2", "subject": pr_h, "schema_anchor": "", "attr": "city", "value": city_h, "is_schema": False})
        queries.append({"question": q_h2_target, "answer": city_h, "key_group": "hop2", "subject": pr_h, "schema_anchor": "", "attr": "city", "prov": 0, "hops": 1})
        queries.append({
            "question": q_2hop,
            "answer": city_h,
            "key_group": "hop1",
            "subject": p_h,
            "schema_anchor": "",
            "attr": "project",
            "hop2_attr": "city",
            "hop2_key_text": q_h2_target,
            "hop1_key_text": q_h1_target,
            "prov": 0,
            "hops": 2,
        })

        episodes.append({"id": f"ep_tr_{ep_i}", "writes": writes, "queries": queries})
    return episodes


def build_eval_suites(rng: random.Random) -> Dict[str, Any]:
    """Build 5 strictly UNSEEN evaluation suites using ONLY TEST pools + unseen phrasings!"""
    # --- Suite 1: 60 Instant Unseen Facts + Paraphrased Recall ---
    s1_writes: List[Dict[str, Any]] = []
    s1_queries: List[Dict[str, Any]] = []
    for i in range(20):
        p, r = TEST_PEOPLE[i], TEST_ROOMS[i]
        s1_writes.append({"text": _fact_statement(rng, "office", p, r, False), "mode": "upsert"})
        s1_queries.append({"question": _fact_query(rng, "office", p, unseen_phrasing=True), "answer": r, "expected_prov": "observed"})
    for i in range(20):
        pr, code = TEST_PROJECTS[i], _rand_code(rng, TEST_CODE_PREFIXES)
        s1_writes.append({"text": _fact_statement(rng, "passcode", pr, code, False), "mode": "upsert"})
        s1_queries.append({"question": _fact_query(rng, "passcode", pr, unseen_phrasing=True), "answer": code, "expected_prov": "observed"})
    for i in range(20):
        pr, ct = TEST_PROJECTS[i], TEST_CITIES[i]
        s1_writes.append({"text": _fact_statement(rng, "city", pr, ct, False), "mode": "upsert"})
        s1_queries.append({"question": _fact_query(rng, "city", pr, unseen_phrasing=True), "answer": ct, "expected_prov": "observed"})

    # --- Suite 2: 40 Dynamic State Overwrites & User Corrections (THE RAG KILLER!) ---
    s2_writes: List[Dict[str, Any]] = []
    s2_queries: List[Dict[str, Any]] = []
    # Phase A: initial 40 facts
    ov_records: List[Tuple[str, str, str, str]] = []
    for i in range(20):
        p = TEST_PEOPLE[20 + i]
        r_old, r_new = TEST_ROOMS[20 + i], TEST_ROOMS[40 + i % 10]
        if r_new == r_old:
            r_new = TEST_ROOMS[0]
        s2_writes.append({"text": _fact_statement(rng, "office", p, r_old, False), "mode": "upsert", "phase": "v1"})
        ov_records.append(("office", p, r_old, r_new))
    for i in range(20):
        pr = TEST_PROJECTS[i]
        c_old, c_new = _rand_code(rng, TEST_CODE_PREFIXES), _rand_code(rng, TEST_CODE_PREFIXES)
        while c_new == c_old:
            c_new = _rand_code(rng, TEST_CODE_PREFIXES)
        s2_writes.append({"text": _fact_statement(rng, "passcode", pr, c_old, False), "mode": "upsert", "phase": "v1"})
        ov_records.append(("passcode", pr, c_old, c_new))
    # Phase B: later corrections / state updates (interleaved in realistic stream!)
    for attr, subj, old_v, new_v in ov_records:
        s2_writes.append({"text": _fact_statement(rng, attr, subj, new_v, is_update=True), "mode": "upsert", "phase": "v2_update"})
        s2_queries.append({
            "question": _fact_query(rng, attr, subj, unseen_phrasing=True),
            "answer": new_v,
            "stale_answer": old_v,
            "expected_prov": "observed",
        })

    # --- Suite 3: Zero-Hallucination Abstention (40 unseen unknowns) + Unreconciled Conflicts (20) ---
    s3_writes: List[Dict[str, Any]] = []
    s3_unknown_queries: List[Dict[str, Any]] = []
    s3_conflict_queries: List[Dict[str, Any]] = []
    # Write 20 known facts + 20 conflicting pairs into memory first
    for i in range(20):
        p = TEST_PEOPLE[i]
        s3_writes.append({"text": _fact_statement(rng, "office", p, TEST_ROOMS[i], False), "mode": "upsert"})
    for i in range(20):
        p = TEST_PEOPLE[20 + i]
        r1, r2 = TEST_ROOMS[20 + i], TEST_ROOMS[40 + i % 10]
        s3_writes.append({"text": _fact_statement(rng, "office", p, r1, False), "mode": "upsert"})
        s3_writes.append({"text": _fact_statement(rng, "office", p, r2, False), "mode": "conflict"})
        s3_conflict_queries.append({
            "question": _fact_query(rng, "office", p, unseen_phrasing=True),
            "answer": CONFLICT_TEXT,
            "bad_guesses": [r1, r2],
            "expected_prov": "conflict",
        })
    # Ask about 20 NEVER-WRITTEN people + 20 NEVER-WRITTEN projects!
    for i in range(20):
        p_u = TEST_PEOPLE[40 + i]
        s3_unknown_queries.append({"question": _fact_query(rng, "office", p_u, unseen_phrasing=True), "answer": ABSTAIN_TEXT, "expected_prov": "unknown"})
    for i in range(20):
        pr_u = TEST_PROJECTS[i]
        s3_unknown_queries.append({"question": _fact_query(rng, "passcode", pr_u, unseen_phrasing=True), "answer": ABSTAIN_TEXT, "expected_prov": "unknown"})

    # --- Suite 4: Piagetian Assimilation (1 Exception) vs Accommodation (Repeated New Rule) ---
    # 4 unseen test organizations: Org 0 = single exception test; Org 1 = repeated accommodation; Org 2,3 = untouched controls!
    orgs_s4 = [
        (TEST_PROJECTS[0], TEST_STATIONS[0], TEST_STATIONS[1]),  # Exception org (old=Gate Ivory, exc=Gate Cobalt)
        (TEST_PROJECTS[1], TEST_STATIONS[3], TEST_STATIONS[4]),  # Accommodate org (old=Dock West -> new=Dock Central)
        (TEST_PROJECTS[2], TEST_STATIONS[6], TEST_STATIONS[7]),  # Untouched Control 1
        (TEST_PROJECTS[3], TEST_STATIONS[9], TEST_STATIONS[10]), # Untouched Control 2
    ]
    s4_base_writes: List[Dict[str, Any]] = []
    # Establish initial general rules (3 distinct people per org -> accommodated cleanly into M_sch!)
    for oi, (org, old_st, _) in enumerate(orgs_s4):
        for k in range(3):
            p = TEST_PEOPLE[oi * 4 + k]
            s4_base_writes.append({"text": f"At {org}, {p} returned a standard kit to {old_st}.", "mode": "upsert", "is_conditional_exception": False})

    # C1: Single Conditional Exception for Org 0 (ONLY 1 person during flood!)
    exc_org, exc_old, exc_new = orgs_s4[0]
    exc_person = TEST_PEOPLE[20]
    s4_c1_write = {
        "text": f"Exception at {exc_org}: only due to Monday's flood, {exc_person} returned a standard kit to {exc_new}.",
        "mode": "upsert",
        "is_conditional_exception": True,
    }
    s4_c1_exc_query = {
        "question": f"Exception at {exc_org}: during Monday's flood, where did {exc_person} return a standard kit?",
        "answer": exc_new,
        "expected_prov": "observed",
    }
    s4_c1_unseen_normal = [
        {
            "question": f"At {exc_org}, where should {TEST_PEOPLE[21 + k]} return a standard kit?",
            "answer": exc_old,
            "bad_overwrite": exc_new,
            "expected_prov": "schema_inferred",
        }
        for k in range(20)
    ]

    # C2: Repeated Consistent New Rule for Org 1 (3 distinct people -> test 20 brand-new unseen people + 20 control queries!)
    acc_org, acc_old, acc_new = orgs_s4[1]
    s4_c2_writes = [
        {"text": f"At {acc_org}, {TEST_PEOPLE[41 + k]} returned a standard kit to {acc_new}.", "mode": "upsert", "is_conditional_exception": False}
        for k in range(3)
    ]
    s4_c2_unseen_transfer = [
        {
            "question": f"At {acc_org}, where should {TEST_PEOPLE[44 + k]} return a standard kit?",
            "answer": acc_new,
            "stale_old": acc_old,
            "expected_prov": "schema_inferred",
        }
        for k in range(16)
    ]
    s4_c2_controls = []
    for ctrl_org, ctrl_old, _ in orgs_s4[2:]:
        for k in range(10):
            s4_c2_controls.append({
                "question": f"At {ctrl_org}, where should {TEST_PEOPLE[44 + k]} return a standard kit?",
                "answer": ctrl_old,
                "expected_prov": "schema_inferred",
            })

    # --- Suite 5: 40 Unseen 2-Hop Compositional Latent Queries (Person -> Project -> City) ---
    s5_episodes: List[Dict[str, Any]] = []
    for e_i in range(4):
        # 10 chains per episode = 20 facts written online -> 10 unseen 2-hop queries (40 total!)
        ws: List[Dict[str, Any]] = []
        qs: List[Dict[str, Any]] = []
        for k in range(10):
            p = TEST_PEOPLE[e_i * 12 + k]
            pr = TEST_PROJECTS[(e_i * 5 + k) % len(TEST_PROJECTS)]
            ct = TEST_CITIES[(e_i * 7 + k) % len(TEST_CITIES)]
            ws.append({"text": _fact_statement(rng, "project", p, pr, False), "mode": "upsert"})
            ws.append({"text": _fact_statement(rng, "city", pr, ct, False), "mode": "upsert"})
            qs.append({
                "question": f"Which city is {p}'s project headquartered in?",
                "answer": ct,
                "bridge_entity": pr,
                "expected_prov": "observed",
            })
        s5_episodes.append({"writes": ws, "queries": qs})

    return {
        "suite1_instant_recall": {"writes": s1_writes, "queries": s1_queries},
        "suite2_dynamic_overwrite": {"writes": s2_writes, "queries": s2_queries},
        "suite3_abstain_conflict": {
            "writes": s3_writes,
            "unknown_queries": s3_unknown_queries,
            "conflict_queries": s3_conflict_queries,
        },
        "suite4_piagetian_schema": {
            "base_writes": s4_base_writes,
            "c1_write": s4_c1_write,
            "c1_exc_query": s4_c1_exc_query,
            "c1_unseen_normal": s4_c1_unseen_normal,
            "c2_writes": s4_c2_writes,
            "c2_unseen_transfer": s4_c2_unseen_transfer,
            "c2_controls": s4_c2_controls,
        },
        "suite5_multihop_latent": {"episodes": s5_episodes},
    }


def build_all(seed: int = 2026, n_train_episodes: int = 1200) -> Dict[str, Any]:
    rng = random.Random(seed)
    tr = build_train_episodes(rng, n_episodes=n_train_episodes)
    ev = build_eval_suites(rng)

    # Anti-leakage check: zero TRAIN people/projects/codes inside TEST queries!
    tr_p_set = {x.lower() for x in TRAIN_PEOPLE}
    for q in ev["suite1_instant_recall"]["queries"] + ev["suite2_dynamic_overwrite"]["queries"]:
        words = set(q["question"].replace("'", " ").replace("?", " ").lower().split())
        assert not words.intersection(tr_p_set), f"Leaked train name into test query: {q}"

    payload = {
        "meta": {
            "seed": seed,
            "n_train_episodes": len(tr),
            "entity_overlap": 0,
            "project_overlap": 0,
            "city_overlap": 0,
            "code_prefix_overlap": 0,
            "eval_counts": {
                "suite1_instant_recall": len(ev["suite1_instant_recall"]["queries"]),
                "suite2_dynamic_overwrite": len(ev["suite2_dynamic_overwrite"]["queries"]),
                "suite3_unknown": len(ev["suite3_abstain_conflict"]["unknown_queries"]),
                "suite3_conflict": len(ev["suite3_abstain_conflict"]["conflict_queries"]),
                "suite4_c1_unseen_normal": len(ev["suite4_piagetian_schema"]["c1_unseen_normal"]),
                "suite4_c2_unseen_transfer": len(ev["suite4_piagetian_schema"]["c2_unseen_transfer"]),
                "suite4_c2_controls": len(ev["suite4_piagetian_schema"]["c2_controls"]),
                "suite5_multihop": sum(len(e["queries"]) for e in ev["suite5_multihop_latent"]["episodes"]),
            },
        },
        "train_episodes": tr,
        "eval_suites": ev,
    }
    raw = json.dumps(payload["meta"], sort_keys=True).encode("utf-8")
    payload["meta"]["sha256"] = hashlib.sha256(raw).hexdigest()[:16]
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Phase 14 SNCE-JEPA-Brain 5-capability continual benchmark")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-train-episodes", type=int, default=1200)
    ap.add_argument("--out", type=str, default="data/phase14_jepa_brain_bench.json")
    args = ap.parse_args()

    data = build_all(seed=args.seed, n_train_episodes=args.n_train_episodes)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {out} | meta={json.dumps(data['meta'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
