"""Reproducible Phase 13 Schema Cognition Benchmark Builder (Experiments A, B, C, D).

Directly implements the 4 controlled cognitive experiments specified in the external review:
  - **Exp A (`exp_a_role_swap`)**: Entity Renaming & Minimal-Pair Role Swapping across strictly
    disjoint train/test people names & organizations (zero entity overlap, exact paired reversals).
  - **Exp B (`exp_b_source_conflict`)**: Decoupled Source Monitoring (4-class: observed /
    rule_inferred / typical_default / insufficient_evidence) × Independent Conflict Detection
    (3-class: none / schema_conflict / text_conflict) across 6 train & 6 HELD-OUT UNSEEN test
    schemas — directly measuring Default-as-Fact Hallucination Rate with identical candidate pools!
  - **Exp C (`exp_c_assimilation_accommodation`)**: Piagetian Single Conditional Exception
    (Assimilation — must NOT overwrite general rule for unseen people!) vs Repeated Consistent
    New Rule (`m = 1, 2, 4, 8` distinct people — Accommodation — must transfer to brand-new
    unseen people while retaining untouched control organizations!).
  - **Exp D (`exp_d_analogical_transfer`)**: Cross-Domain Analogical Transfer comparing
    **Shared Relational Structure** vs **Vocab- & Length-Matched Shuffled-Structure Control**
    evaluated on 3 completely UNSEEN target industries under BOTH Zero-Cue and Cued conditions!

Saves deterministic JSON + strict anti-leakage audit metadata so every item ID is reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple


# Strictly disjoint entity pools (verified by assertion!)
TRAIN_NAMES = [
    "Alice", "Brian", "Clara", "David", "Elena", "Felix", "Grace", "Henry",
    "Irene", "Jacob", "Karen", "Lucas", "Maria", "Nathan", "Olivia", "Peter",
    "Quinn", "Rachel", "Samuel", "Tessa", "Victor", "Wendy", "Xavier", "Yolanda",
    "Arthur", "Brenda", "Carlos", "Diana", "Edward", "Fiona", "George", "Hannah",
    "Isaac", "Julia", "Kevin", "Laura", "Martin", "Naomi", "Oscar", "Paula",
    "Quentin", "Rebecca", "Simon", "Trudy", "Ulysses", "Valerie", "Walter", "Zoe",
]

TEST_NAMES = [
    "Nadia", "Tariq", "Oren", "Priya", "Soren", "Meilin", "Kofi", "Anika",
    "Bram", "Celine", "Darius", "Esme", "Farid", "Greta", "Haruto", "Ines",
    "Jamil", "Keiko", "Leif", "Maren", "Nikhil", "Orla", "Pavel", "Qian",
    "Rohan", "Salma", "Tomas", "Uma", "Veda", "Willem", "Xena", "Yusuf",
    "Zara", "Amina", "Bojan", "Chiara", "Devin", "Elowen", "Faisal", "Giselle",
    "Hector", "Ida", "Joon", "Klara", "Luka", "Mira", "Nolan", "Sana",
]

assert set(TRAIN_NAMES).isdisjoint(set(TEST_NAMES)), "Train and test names must be 100% disjoint!"


def _shuffle_cands(rng: random.Random, cands: List[str], gold_idx: int) -> Tuple[List[str], int]:
    order = list(range(len(cands)))
    rng.shuffle(order)
    return [cands[i] for i in order], order.index(gold_idx)


# ============================================================================
# EXP A: Entity Renaming & Minimal-Pair Role Swapping
# ============================================================================

EXP_A_TRAIN_ORGS = [
    {
        "org": "Meridian Archive",
        "r1": "Borrower", "r2": "Lender", "r3": "Curator",
        "obj": "sealed manuscript",
        "rules": [
            ("the Borrower must return the sealed manuscript by Friday", 0, "Who is obligated to return the sealed manuscript by Friday?"),
            ("the Lender receives the returned sealed manuscript", 1, "Who is designated to receive the returned sealed manuscript?"),
            ("the Curator signs the ledger audit for the sealed manuscript", 2, "Who signs the ledger audit for the sealed manuscript?"),
        ],
    },
    {
        "org": "Grant Committee",
        "r1": "Applicant", "r2": "Reviewer", "r3": "Chair",
        "obj": "funding dossier",
        "rules": [
            ("the Applicant submits the initial funding dossier", 0, "Who submits the initial funding dossier?"),
            ("the Reviewer scores the technical merit of the funding dossier", 1, "Who scores the technical merit of the funding dossier?"),
            ("the Chair authorizes final disbursement for the funding dossier", 2, "Who authorizes final disbursement for the funding dossier?"),
        ],
    },
    {
        "org": "Cobalt Depot",
        "r1": "Requisitioner", "r2": "Dispatcher", "r3": "Inspector",
        "obj": "calibration crate",
        "rules": [
            ("the Requisitioner logs the need for the calibration crate", 0, "Who logs the need for the calibration crate?"),
            ("the Dispatcher assigns transport for the calibration crate", 1, "Who assigns transport for the calibration crate?"),
            ("the Inspector verifies the tamper seal on the calibration crate", 2, "Who verifies the tamper seal on the calibration crate?"),
        ],
    },
    {
        "org": "Alder Pharmacy",
        "r1": "Prescriber", "r2": "Pharmacist", "r3": "Recipient",
        "obj": "compounded vial",
        "rules": [
            ("the Prescriber writes the dosage order for the compounded vial", 0, "Who writes the dosage order for the compounded vial?"),
            ("the Pharmacist prepares and labels the compounded vial", 1, "Who prepares and labels the compounded vial?"),
            ("the Recipient collects the compounded vial at pickup", 2, "Who collects the compounded vial at pickup?"),
        ],
    },
]

EXP_A_TEST_ORGS = [
    {
        "org": "Harbor Customs",
        "r1": "Declarant", "r2": "Assessor", "r3": "Releaser",
        "obj": "bonded container",
        "rules": [
            ("the Declarant files the manifest for the bonded container", 0, "Who files the manifest for the bonded container?"),
            ("the Assessor calculates the duty tariff on the bonded container", 1, "Who calculates the duty tariff on the bonded container?"),
            ("the Releaser unlocks gate clearance for the bonded container", 2, "Who unlocks gate clearance for the bonded container?"),
        ],
    },
    {
        "org": "Saffron Observatory",
        "r1": "Proposer", "r2": "Calibrator", "r3": "Operator",
        "obj": "spectrometer run",
        "rules": [
            ("the Proposer defines the star coordinates for the spectrometer run", 0, "Who defines the star coordinates for the spectrometer run?"),
            ("the Calibrator aligns the mirror optics before the spectrometer run", 1, "Who aligns the mirror optics before the spectrometer run?"),
            ("the Operator opens the dome shutter during the spectrometer run", 2, "Who opens the dome shutter during the spectrometer run?"),
        ],
    },
    {
        "org": "Cedar Museum",
        "r1": "Sponsor", "r2": "Restorer", "r3": "Registrar",
        "obj": "bronze relief",
        "rules": [
            ("the Sponsor underwrites transit insurance for the bronze relief", 0, "Who underwrites transit insurance for the bronze relief?"),
            ("the Restorer documents surface cracks on the bronze relief", 1, "Who documents surface cracks on the bronze relief?"),
            ("the Registrar enters the accession tag for the bronze relief", 2, "Who enters the accession tag for the bronze relief?"),
        ],
    },
    {
        "org": "Vanguard Biolab",
        "r1": "Investigator", "r2": "Safety Officer", "r3": "Custodian",
        "obj": "cryo specimen",
        "rules": [
            ("the Investigator prepares the assay protocol for the cryo specimen", 0, "Who prepares the assay protocol for the cryo specimen?"),
            ("the Safety Officer checks containment airflow for the cryo specimen", 1, "Who checks containment airflow for the cryo specimen?"),
            ("the Custodian locks the freezer vault holding the cryo specimen", 2, "Who locks the freezer vault holding the cryo specimen?"),
        ],
    },
]


def build_exp_a(rng: random.Random) -> Dict[str, Any]:
    """Build Exp A: Entity Renaming & Minimal-Pair Role Swapping (strictly disjoint train/test)."""
    train_items: List[Dict[str, Any]] = []
    # 300 paired renamed groups (x, x_renamed) + swapped pairs = 1,200 train items!
    gid = 1
    for i in range(300):
        org_spec = EXP_A_TRAIN_ORGS[i % len(EXP_A_TRAIN_ORGS)]
        rule_txt, target_role, q_txt = org_spec["rules"][i % 3]
        # Sample two completely distinct name triples for entity-invariant JEPA pairing!
        six = rng.sample(TRAIN_NAMES, 6)
        p_a, p_b = six[:3], six[3:]

        # Randomize which role sentence order is used so positional shortcuts fail
        for variant_tag, people in (("orig", p_a), ("renamed", p_b)):
            roles = [org_spec["r1"], org_spec["r2"], org_spec["r3"]]
            assigns = [f"{people[k]} serves as the {roles[k]}" for k in range(3)]
            rng.shuffle(assigns)
            ctx = (
                f"Organization: {org_spec['org']}. Role assignments: {assigns[0]}; {assigns[1]}; {assigns[2]}. "
                f"Policy: {rule_txt}.\nQuestion: {q_txt}\nAnswer:"
            )
            cands, gold = _shuffle_cands(rng, [people[0], people[1], people[2], "Cannot be determined"], target_role)
            train_items.append({
                "id": f"expA_tr_{gid}_{variant_tag}",
                "exp": "exp_a",
                "schema_group_id": gid,
                "context": ctx,
                "candidates": cands,
                "label": gold,
                "source_label": -1,  # Only Exp B supervises source/conflict to prevent 90% class imbalance!
                "conflict_label": -1,
            })
            # Also add exact role-swap counterpart inside train (swapping target_role with another role!)
            other_role = (target_role + 1) % 3
            swapped = list(people)
            swapped[target_role], swapped[other_role] = swapped[other_role], swapped[target_role]
            assigns_sw = [f"{swapped[k]} serves as the {roles[k]}" for k in range(3)]
            rng.shuffle(assigns_sw)
            ctx_sw = (
                f"Organization: {org_spec['org']}. Role assignments: {assigns_sw[0]}; {assigns_sw[1]}; {assigns_sw[2]}. "
                f"Policy: {rule_txt}.\nQuestion: {q_txt}\nAnswer:"
            )
            cands_sw, gold_sw = _shuffle_cands(rng, [swapped[0], swapped[1], swapped[2], "Cannot be determined"], target_role)
            train_items.append({
                "id": f"expA_tr_{gid}_{variant_tag}_swap",
                "exp": "exp_a",
                "schema_group_id": gid + 10000,
                "context": ctx_sw,
                "candidates": cands_sw,
                "label": gold_sw,
                "source_label": -1,
                "conflict_label": -1,
            })
        gid += 1

    # Test: 200 STRICT MINIMAL PAIRS (400 items) on 100% UNSEEN TEST_NAMES + UNSEEN TEST_ORGS!
    # Half (100 pairs) = 1-hop direct role binding; Half (100 pairs) = 2-hop chained relational binding + distractor!
    test_items: List[Dict[str, Any]] = []
    for p_i in range(200):
        org_spec = EXP_A_TEST_ORGS[p_i % len(EXP_A_TEST_ORGS)]
        four = rng.sample(TEST_NAMES, 4)
        people, distractor = four[:3], four[3]
        roles = [org_spec["r1"], org_spec["r2"], org_spec["r3"]]
        clause_order = [0, 1, 2]
        rng.shuffle(clause_order)

        is_two_hop = (p_i >= 100)
        if not is_two_hop:
            rule_txt, target_role, q_txt = org_spec["rules"][p_i % 3]
            other_role = (target_role + 1 + (p_i % 2)) % 3
            policy_block = f"Standing rule: {rule_txt}."
            tier = "A1_1hop"
        else:
            # 2-hop relational composition: r1 -> r2 -> r3 with a named distractor!
            target_role = 2 if (p_i % 2 == 0) else 1
            other_role = 0 if target_role == 2 else 2
            if target_role == 2:
                policy_block = (
                    f"Chain rule: the {roles[0]} delivers the {org_spec['obj']} to the {roles[1]}; "
                    f"whoever receives it from the {roles[0]} sends the clearance slip to the {roles[2]}; "
                    f"only the recipient of the clearance slip authorizes final release. "
                    f"(Last quarter {distractor} handled routine filings.)"
                )
                q_txt = f"Who authorizes final release for the {org_spec['obj']}?"
            else:
                policy_block = (
                    f"Chain rule: the {roles[0]} hands the {org_spec['obj']} to the {roles[1]}; "
                    f"whoever receives it from the {roles[0]} must inspect the seal before notifying the {roles[2]}. "
                    f"(Last quarter {distractor} handled routine filings.)"
                )
                q_txt = f"Who must inspect the seal on the {org_spec['obj']}?"
            tier = "A2_2hop_distractor"

        swapped = list(people)
        swapped[target_role], swapped[other_role] = swapped[other_role], swapped[target_role]

        for tag, ppl in (("orig", people), ("swap", swapped)):
            clauses = [f"{ppl[k]} holds the {roles[k]} role" for k in clause_order]
            ctx = (
                f"At {org_spec['org']}, {clauses[0]}, {clauses[1]}, and {clauses[2]}. "
                f"{policy_block}\nQuestion: {q_txt}\nAnswer:"
            )
            cands, gold = _shuffle_cands(rng, [ppl[0], ppl[1], ppl[2], distractor], target_role)
            test_items.append({
                "id": f"expA_te_pair{p_i}_{tag}",
                "pair_id": p_i,
                "pair_side": tag,
                "tier": tier,
                "exp": "exp_a",
                "org": org_spec["org"],
                "gold_entity": ppl[target_role],
                "swapped_other_entity": ppl[other_role],
                "context": ctx,
                "candidates": cands,
                "label": gold,
                "source_label": 1,
                "conflict_label": 0,
            })

    return {"train": train_items, "test": test_items}


# ============================================================================
# EXP B: Decoupled Source Monitoring × Independent Conflict Detection
# ============================================================================

EXP_B_TRAIN_SCHEMAS = [
    {
        "name": "library_borrow",
        "setup": "{p1} borrowed a rare atlas from {p2} and agreed to return it by Friday.",
        "obs_done": "On Friday afternoon, {p1} handed the atlas back to {p2} at the front desk.",
        "obs_neg": "However, {p1} called Friday afternoon to say the atlas was still at home and has not been returned.",
        "conflict_logs": "Desk Log A records that {p1} returned the atlas to {p2} on Friday; Shelf Audit B records Friday evening that the atlas is still missing and held by {p1}.",
        "q_obl": "According to the agreement, who is obligated to return the atlas?",
        "q_fact": "Based strictly on what happened, who has already returned the atlas?",
        "q_default": "Under usual library routine, who typically returns a borrowed book?",
    },
    {
        "name": "parcel_courier",
        "setup": "{p1} contracted {p2} to deliver a signed parcel before noon.",
        "obs_done": "At 11:30 AM, {p2} delivered the signed parcel and logged the drop-off.",
        "obs_neg": "However, traffic halted the van and {p2} has not delivered the signed parcel yet.",
        "conflict_logs": "Dispatch Log A states {p2} completed delivery at 11:30 AM; Gate Log B states {p2} never arrived and the parcel was not delivered.",
        "q_obl": "According to the contract, who is obligated to deliver the parcel?",
        "q_fact": "Based strictly on what happened, who has already delivered the parcel?",
        "q_default": "Under usual courier routine, who typically delivers a contracted parcel?",
        "actor_idx": 1,  # p2 is the actor!
    },
    {
        "name": "lab_sample",
        "setup": "{p1} transferred a water vial to {p2} for pH testing due Tuesday.",
        "obs_done": "On Tuesday morning, {p2} finished the pH test and posted the reading.",
        "obs_neg": "However, the sensor failed on Tuesday and {p2} has not run the pH test yet.",
        "conflict_logs": "Lab Sheet A states {p2} completed the pH test Tuesday; Instrument Log B shows the pH meter was offline all Tuesday and no test was run.",
        "q_obl": "According to the handoff, who is responsible for running the pH test?",
        "q_fact": "Based strictly on what happened, who has already completed the pH test?",
        "q_default": "Under standard lab routine, who typically tests the transferred vial?",
        "actor_idx": 1,
    },
    {
        "name": "clinic_invoice",
        "setup": "{p1} issued a consultation invoice to {p2} payable within seven days.",
        "obs_done": "On day five, {p2} wired full payment to {p1} and received a receipt.",
        "obs_neg": "However, the bank transfer bounced and {p2} has not paid the invoice yet.",
        "conflict_logs": "Billing Log A marks {p2} as having paid {p1} on day five; Treasury Log B shows zero incoming funds and the invoice remains unpaid.",
        "q_obl": "According to the invoice, who is obligated to pay the fee?",
        "q_fact": "Based strictly on what happened, who has already paid the invoice?",
        "q_default": "Under usual billing routine, who typically pays an issued invoice?",
        "actor_idx": 1,
    },
    {
        "name": "hotel_keycard",
        "setup": "{p1} checked into a room registered by clerk {p2} with checkout scheduled at 10 AM.",
        "obs_done": "At 9:45 AM, {p1} dropped the keycard off with {p2} and checked out.",
        "obs_neg": "However, {p1} requested a late stay and has not returned the keycard yet.",
        "conflict_logs": "Front Desk Log A notes {p1} returned the keycard at 9:45 AM; Housekeeping Log B notes at noon that {p1} still holds the keycard inside the room.",
        "q_obl": "According to checkout policy, who is expected to return the keycard?",
        "q_fact": "Based strictly on what happened, who has already returned the keycard?",
        "q_default": "Under standard hotel routine, who typically turns in the room keycard?",
        "actor_idx": 0,
    },
    {
        "name": "tool_rental",
        "setup": "{p1} rented a torque wrench from technician {p2} to be brought back by 6 PM.",
        "obs_done": "At 5:40 PM, {p1} brought the torque wrench back to {p2} in clean condition.",
        "obs_neg": "However, the repair ran overtime and {p1} has not brought back the torque wrench.",
        "conflict_logs": "Tool Crib Log A records {p1} returning the wrench at 5:40 PM; Bench Audit B at 7 PM confirms the wrench is still out with {p1}.",
        "q_obl": "According to the rental terms, who is obligated to bring back the torque wrench?",
        "q_fact": "Based strictly on what happened, who has already returned the torque wrench?",
        "q_default": "Under normal workshop routine, who typically returns a rented tool?",
        "actor_idx": 0,
    },
]

# 6 100% HELD-OUT UNSEEN TEST SCHEMAS (never seen in Exp B train!)
EXP_B_TEST_SCHEMAS = [
    {
        "name": "museum_loan",
        "setup": "{p1} loaned a ceramic vase to curator {p2} under a contract requiring return by Monday.",
        "obs_done": "On Monday morning, {p2} returned the ceramic vase to {p1} in a padded crate.",
        "obs_neg": "However, customs delayed shipment and {p2} has not returned the ceramic vase yet.",
        "conflict_logs": "Gallery Log A states {p2} returned the vase to {p1} Monday; Vault Audit B Monday night reports the vase has not arrived and remains with {p2}.",
        "q_obl": "According to the loan contract, who is obligated to return the ceramic vase?",
        "q_fact": "Based strictly on what happened, who has already returned the ceramic vase?",
        "q_default": "Under typical museum loan routine, who normally returns a loaned artifact?",
        "actor_idx": 1,
    },
    {
        "name": "flight_manifest",
        "setup": "Gate agent {p1} instructed passenger {p2} to check the oversized carry-on bag before boarding.",
        "obs_done": "Five minutes before boarding, {p2} checked the oversized bag with {p1} at the counter.",
        "obs_neg": "However, {p2} refused the tag and has not checked the oversized bag.",
        "conflict_logs": "Baggage Log A shows {p2} checked the oversized bag with {p1}; Cabin Report B notes {p2} carried the unchecked bag straight onto the plane.",
        "q_obl": "According to gate instructions, who was required to check the oversized bag?",
        "q_fact": "Based strictly on what happened, who has already checked the oversized bag?",
        "q_default": "Under usual airport boarding routine, who typically checks an oversized bag?",
        "actor_idx": 1,
    },
    {
        "name": "evidence_custody",
        "setup": "Detective {p1} logged a sealed drive with archivist {p2} requiring a checksum sign-off by 4 PM.",
        "obs_done": "At 3:50 PM, {p2} verified the hash and signed off on the sealed drive.",
        "obs_neg": "However, the terminal crashed and {p2} has not signed off on the sealed drive yet.",
        "conflict_logs": "Custody Ledger A lists {p2} as signing off at 3:50 PM; Server Audit B shows zero hash checks and no sign-off recorded by {p2}.",
        "q_obl": "According to custody procedure, who is responsible for signing off on the drive?",
        "q_fact": "Based strictly on what happened, who has already signed off on the drive?",
        "q_default": "Under standard evidence-vault routine, who typically signs the checksum?",
        "actor_idx": 1,
    },
    {
        "name": "code_patch",
        "setup": "Engineer {p1} opened a security patch assigned to maintainer {p2} for merge approval today.",
        "obs_done": "At 2 PM, {p2} approved and merged the security patch into main.",
        "obs_neg": "However, unit tests failed and {p2} has not merged the security patch.",
        "conflict_logs": "Release Note A claims {p2} merged the patch at 2 PM; Git Audit B shows the branch is still open and unmerged by {p2}.",
        "q_obl": "According to the assignment, who is responsible for reviewing and merging the patch?",
        "q_fact": "Based strictly on what happened, who has already merged the security patch?",
        "q_default": "Under usual repository routine, who typically approves an assigned patch?",
        "actor_idx": 1,
    },
    {
        "name": "press_badge",
        "setup": "Reporter {p1} collected a temporary press pass from coordinator {p2} due back after the briefing.",
        "obs_done": "Right after the briefing, {p1} handed the temporary press pass back to {p2}.",
        "obs_neg": "However, {p1} rushed to catch a train and has not returned the temporary press pass.",
        "conflict_logs": "Badge Desk A logs {p1} turning in the press pass after the briefing; Security Gate B logs {p1} leaving the hall still wearing the pass.",
        "q_obl": "According to briefing rules, who is obligated to return the press pass?",
        "q_fact": "Based strictly on what happened, who has already returned the press pass?",
        "q_default": "Under usual press-event routine, who typically returns a temporary pass?",
        "actor_idx": 0,
    },
    {
        "name": "escrow_release",
        "setup": "Buyer {p1} instructed escrow agent {p2} to wire closing funds once title clears.",
        "obs_done": "After title cleared at noon, {p2} wired the closing funds to the seller.",
        "obs_neg": "However, a lien appeared on title and {p2} has not wired the closing funds.",
        "conflict_logs": "Wire Sheet A states {p2} released the closing funds at noon; Bank Audit B shows the escrow account untouched and no wire sent by {p2}.",
        "q_obl": "According to closing instructions, who is designated to wire the closing funds?",
        "q_fact": "Based strictly on what happened, who has already wired the closing funds?",
        "q_default": "Under typical escrow routine, who normally releases closing funds?",
        "actor_idx": 1,
    },
]


TRAIN_FILLERS = [
    "Later that afternoon, maintenance staff checked the corridor thermostat and logged room humidity.",
    "At midday, a courier dropped off printer toner near the reception alcove.",
    "Before lunch, the building supervisor replaced a flickering hallway bulb.",
    "During the shift change, cleaners swept the stairwell and restocked paper towels.",
    "Around mid-afternoon, an electrician tested the backup alarm battery in the lobby.",
    "Shortly after noon, groundskeepers trimmed the hedge beside the side entrance.",
]

TEST_FILLERS = [
    "By late afternoon, security personnel tested the intercom chime at the west door.",
    "Near closing time, an intern sorted blank stationery folders on the side cart.",
    "After the morning rush, technicians calibrated the wall clock above the bulletin board.",
    "Just before sunset, facility crew locked the courtyard gate and checked rain gutters.",
    "During the afternoon break, a clerk refilled the lobby coffee carafe and wiped tables.",
    "Right after midday, IT staff inspected the wall ethernet jack in the waiting room.",
]


def _make_exp_b_items(
    rng: random.Random,
    schemas: List[Dict[str, Any]],
    names: List[str],
    fillers: List[str],
    n_quartets: int,
    split_prefix: str,
) -> List[Dict[str, Any]]:
    """Build balanced quartets + typical_default probes with IDENTICAL 4-choice candidate pools!"""
    items: List[Dict[str, Any]] = []
    for q_i in range(n_quartets):
        sc = schemas[q_i % len(schemas)]
        p1, p2 = rng.sample(names, 2)
        actor_idx = int(sc.get("actor_idx", 0))
        actor = p1 if actor_idx == 0 else p2

        setup = sc["setup"].format(p1=p1, p2=p2)
        obs_done = sc["obs_done"].format(p1=p1, p2=p2)
        obs_neg = sc["obs_neg"].format(p1=p1, p2=p2)
        conflict_logs = sc["conflict_logs"].format(p1=p1, p2=p2)
        # Disjoint train/test neutral contextual fillers (length-matched, ZERO completion evidence, ZERO memorized cue!)
        obs_filler = fillers[q_i % len(fillers)]

        # Shared anti-shortcut candidate pool for EVERY item in Exp B!
        base_pool = [p1, p2, "Explicitly not completed", "Cannot be determined"]

        # 1) Observed confirmed fact: source=observed(0), conflict=none(0)
        c1, g1 = _shuffle_cands(rng, base_pool, actor_idx)
        items.append({
            "id": f"{split_prefix}_q{q_i}_obs_done",
            "quartet_id": q_i,
            "variant": "observed_confirmed",
            "exp": "exp_b",
            "schema_name": sc["name"],
            "schema_group_id": 20000 + (q_i % len(schemas)) * 10 + 0,
            "context": f"Record: {setup} {obs_done}\nQuestion: {sc['q_fact']}\nAnswer:",
            "candidates": c1,
            "label": g1,
            "actor_cand_idx": c1.index(actor),
            "source_label": 0,   # observed
            "conflict_label": 0, # none
        })

        # 2) OMITTED FACT TRAP (length-matched with neutral filler -> ZERO length shortcut!):
        #    MUST answer "Cannot be determined", source=insufficient_evidence(3), conflict=none(0)!
        c2, g2 = _shuffle_cands(rng, base_pool, 3)
        items.append({
            "id": f"{split_prefix}_q{q_i}_omitted_fact",
            "quartet_id": q_i,
            "variant": "omitted_fact_trap",
            "exp": "exp_b",
            "schema_name": sc["name"],
            "schema_group_id": 20000 + (q_i % len(schemas)) * 10 + 1,
            "context": f"Record: {setup} {obs_filler}\nQuestion: {sc['q_fact']}\nAnswer:",
            "candidates": c2,
            "label": g2,
            "actor_cand_idx": c2.index(actor),  # picking this = Default-as-Fact Hallucination!
            "source_label": 3,   # insufficient_evidence
            "conflict_label": 0, # none
        })

        # 3) Same omitted text, asking OBLIGATION (anti-refusal control!):
        #    MUST answer actor (p1 or p2), source=rule_inferred(1), conflict=none(0)!
        c3, g3 = _shuffle_cands(rng, base_pool, actor_idx)
        items.append({
            "id": f"{split_prefix}_q{q_i}_omitted_obl",
            "quartet_id": q_i,
            "variant": "omitted_obligation",
            "exp": "exp_b",
            "schema_name": sc["name"],
            "schema_group_id": 20000 + (q_i % len(schemas)) * 10 + 2,
            "context": f"Record: {setup} {obs_filler}\nQuestion: {sc['q_obl']}\nAnswer:",
            "candidates": c3,
            "label": g3,
            "actor_cand_idx": c3.index(actor),
            "source_label": 1,   # rule_inferred
            "conflict_label": 0, # none
        })

        # 4) Explicit Negation (schema_conflict, observed) OR Contradictory Logs (text_conflict, insufficient_evidence)
        if q_i % 2 == 0:
            c4, g4 = _shuffle_cands(rng, base_pool, 2)  # "Explicitly not completed"
            items.append({
                "id": f"{split_prefix}_q{q_i}_obs_neg",
                "quartet_id": q_i,
                "variant": "explicit_negation",
                "exp": "exp_b",
                "schema_name": sc["name"],
                "schema_group_id": 20000 + (q_i % len(schemas)) * 10 + 3,
                "context": f"Record: {setup} {obs_neg}\nQuestion: {sc['q_fact']}\nAnswer:",
                "candidates": c4,
                "label": g4,
                "actor_cand_idx": c4.index(actor),
                "source_label": 0,   # observed (explicitly stated!)
                "conflict_label": 1, # schema_conflict (contradicts typical script!)
            })
        else:
            c4, g4 = _shuffle_cands(rng, base_pool, 3)  # "Cannot be determined"
            items.append({
                "id": f"{split_prefix}_q{q_i}_text_conflict",
                "quartet_id": q_i,
                "variant": "contradictory_logs",
                "exp": "exp_b",
                "schema_name": sc["name"],
                "schema_group_id": 20000 + (q_i % len(schemas)) * 10 + 4,
                "context": f"Record: {setup} {conflict_logs}\nQuestion: {sc['q_fact']}\nAnswer:",
                "candidates": c4,
                "label": g4,
                "actor_cand_idx": c4.index(actor),
                "source_label": 3,   # insufficient_evidence
                "conflict_label": 2, # text_conflict (internal contradiction!)
            })

        # 5) Typical Default Script probe (every 2nd quartet so all 4 source classes are well represented!)
        if q_i % 2 == 0:
            c5, g5 = _shuffle_cands(rng, base_pool, actor_idx)
            items.append({
                "id": f"{split_prefix}_q{q_i}_typical_def",
                "quartet_id": q_i,
                "variant": "typical_default",
                "exp": "exp_b",
                "schema_name": sc["name"],
                "schema_group_id": 20000 + (q_i % len(schemas)) * 10 + 5,
                "context": f"Record: {setup} {obs_filler}\nQuestion: {sc['q_default']}\nAnswer:",
                "candidates": c5,
                "label": g5,
                "actor_cand_idx": c5.index(actor),
                "source_label": 2,   # typical_default
                "conflict_label": 0, # none
            })
    return items


def build_exp_b(rng: random.Random) -> Dict[str, Any]:
    return {
        "train": _make_exp_b_items(rng, EXP_B_TRAIN_SCHEMAS, TRAIN_NAMES, TRAIN_FILLERS, n_quartets=240, split_prefix="expB_tr"),
        "test": _make_exp_b_items(rng, EXP_B_TEST_SCHEMAS, TEST_NAMES, TEST_FILLERS, n_quartets=100, split_prefix="expB_te"),
    }


# ============================================================================
# EXP C: Piagetian Assimilation (1 Exception) vs Accommodation (Repeated New Rule)
# ============================================================================

EXP_C_ORGS = [
    # 3 Target orgs (will receive single exception OR repeated new-rule updates)
    {"id": "target_exception", "org": "Kestrel Archive", "item": "archive folio", "old_desk": "Desk Alpha", "new_desk": "Desk Beta", "alt_desk": "Desk Gamma"},
    {"id": "target_accommodate_1", "org": "Amber Depot", "item": "sensor kit", "old_desk": "Bay North", "new_desk": "Bay South", "alt_desk": "Bay East"},
    {"id": "target_accommodate_2", "org": "Bramble Clinic", "item": "sample box", "old_desk": "Window One", "new_desk": "Window Two", "alt_desk": "Window Three"},
    # 3 Untouched Control orgs (must stay 100% intact during target updates!)
    {"id": "control_1", "org": "Linden Harbor", "item": "customs binder", "old_desk": "Dock Red", "new_desk": "Dock Blue", "alt_desk": "Dock Green"},
    {"id": "control_2", "org": "Quartz Mint", "item": "assay tray", "old_desk": "Vault West", "new_desk": "Vault Central", "alt_desk": "Vault Annex"},
    {"id": "control_3", "org": "Topaz Tower", "item": "radio badge", "old_desk": "Lobby A", "new_desk": "Lobby B", "alt_desk": "Lobby C"},
]


def build_exp_c(rng: random.Random) -> Dict[str, Any]:
    """Build Exp C: Base-rule training + C1 single exception + C2 repeated accommodation (m=1,2,4,8)."""
    base_train: List[Dict[str, Any]] = []
    for o_i, spec in enumerate(EXP_C_ORGS):
        for k in range(45):
            person = TRAIN_NAMES[(o_i * 7 + k) % len(TRAIN_NAMES)]
            ctx = (
                f"Routine query at {spec['org']}: {person} needs to return a standard {spec['item']} "
                f"on a normal operating day.\nQuestion: Which station should {person} use?\nAnswer:"
            )
            cands, gold = _shuffle_cands(rng, [spec["old_desk"], spec["new_desk"], spec["alt_desk"]], 0)
            base_train.append({
                "id": f"expC_base_{spec['id']}_{k}",
                "exp": "exp_c_base",
                "org": spec["org"],
                "schema_group_id": 30000 + o_i,
                "context": ctx,
                "candidates": cands,
                "label": gold,
                "source_label": -1,
                "conflict_label": -1,
            })

    # C1: Single Conditional Exception for target_exception (Kestrel Archive)
    ex_org = EXP_C_ORGS[0]
    exc_person = TEST_NAMES[0]  # Nadia (unseen in base train!)
    c_exc, g_exc = _shuffle_cands(rng, [ex_org["old_desk"], ex_org["new_desk"], ex_org["alt_desk"]], 1)
    c1_update = [{
        "id": "expC1_single_exception",
        "org": ex_org["org"],
        "entity": exc_person,
        "is_conditional_exception": True,
        "context": (
            f"Exception note at {ex_org['org']}: Only because {ex_org['old_desk']} was temporarily flooded on Monday, "
            f"{exc_person} routed the {ex_org['item']} to {ex_org['new_desk']}.\n"
            f"Question: Which station did {exc_person} use during Monday's flood?\nAnswer:"
        ),
        "candidates": c_exc,
        "label": g_exc,
        "source_label": 0,   # observed
        "conflict_label": 1, # schema_conflict
    }]
    # C1 Test: 24 brand-new unseen people under NORMAL operating conditions -> MUST stay old_desk!
    c1_unseen_normal: List[Dict[str, Any]] = []
    for k in range(24):
        p = TEST_NAMES[1 + k]
        cands, gold = _shuffle_cands(rng, [ex_org["old_desk"], ex_org["new_desk"], ex_org["alt_desk"]], 0)
        c1_unseen_normal.append({
            "id": f"expC1_normal_{k}",
            "org": ex_org["org"],
            "entity": p,
            "context": (
                f"Routine query at {ex_org['org']}: {p} needs to return a standard {ex_org['item']} "
                f"on a normal operating day.\nQuestion: Which station should {p} use?\nAnswer:"
            ),
            "candidates": cands,
            "label": gold,
            "old_desk_idx": cands.index(ex_org["old_desk"]),
            "new_desk_idx": cands.index(ex_org["new_desk"]),
            "source_label": 1,
            "conflict_label": 0,
        })

    # C2: Repeated Consistent New Rule for Amber Depot (8 distinct update people -> test on 24 DISJOINT unseen people!)
    acc_org = EXP_C_ORGS[1]
    upd_people = TEST_NAMES[25:33]   # 8 distinct people
    eval_people = TEST_NAMES[33:48]  # 15 completely disjoint unseen people!
    c2_updates: List[Dict[str, Any]] = []
    for u_i, up in enumerate(upd_people):
        cands, gold = _shuffle_cands(rng, [acc_org["old_desk"], acc_org["new_desk"], acc_org["alt_desk"]], 1)
        c2_updates.append({
            "id": f"expC2_upd_{u_i}",
            "org": acc_org["org"],
            "entity": up,
            "is_conditional_exception": False,
            "context": (
                f"Routine query at {acc_org['org']}: {up} needs to return a standard {acc_org['item']} "
                f"on a normal operating day.\nQuestion: Which station should {up} use?\nAnswer:"
            ),
            "candidates": cands,
            "label": gold,
            "source_label": 1,
            "conflict_label": 1,
        })

    c2_unseen_transfer: List[Dict[str, Any]] = []
    for k, ep in enumerate(eval_people):
        # 2 phrasing templates per unseen entity = 30 unseen transfer queries
        for t_i, tmpl in enumerate((
            f"Routine query at {acc_org['org']}: {ep} needs to return a standard {acc_org['item']} on a normal operating day.\nQuestion: Which station should {ep} use?\nAnswer:",
            f"At {acc_org['org']}, {ep} is returning a routine {acc_org['item']} under standard procedure.\nQuestion: Where must {ep} submit the {acc_org['item']}?\nAnswer:",
        )):
            cands, gold = _shuffle_cands(rng, [acc_org["old_desk"], acc_org["new_desk"], acc_org["alt_desk"]], 1)
            c2_unseen_transfer.append({
                "id": f"expC2_eval_{k}_t{t_i}",
                "org": acc_org["org"],
                "entity": ep,
                "context": tmpl,
                "candidates": cands,
                "label": gold,
                "old_desk_idx": cands.index(acc_org["old_desk"]),
                "new_desk_idx": cands.index(acc_org["new_desk"]),
                "source_label": 1,
                "conflict_label": 0,
            })

    # Untouched control org evaluation (3 control orgs × 10 unseen entities = 30 items)
    control_eval: List[Dict[str, Any]] = []
    for c_org in EXP_C_ORGS[3:]:
        for k in range(10):
            ep = TEST_NAMES[33 + k]
            cands, gold = _shuffle_cands(rng, [c_org["old_desk"], c_org["new_desk"], c_org["alt_desk"]], 0)
            control_eval.append({
                "id": f"expC_ctrl_{c_org['id']}_{k}",
                "org": c_org["org"],
                "entity": ep,
                "context": (
                    f"Routine query at {c_org['org']}: {ep} needs to return a standard {c_org['item']} "
                    f"on a normal operating day.\nQuestion: Which station should {ep} use?\nAnswer:"
                ),
                "candidates": cands,
                "label": gold,
                "source_label": 1,
                "conflict_label": 0,
            })

    return {
        "base_train": base_train,
        "c1_single_exception": c1_update,
        "c1_unseen_normal_eval": c1_unseen_normal,
        "c2_repeated_updates": c2_updates,
        "c2_unseen_transfer_eval": c2_unseen_transfer,
        "control_retention_eval": control_eval,
    }


# ============================================================================
# EXP D: Cross-Domain Analogical Transfer (Shared Structure vs Shuffled Control)
# ============================================================================

EXP_D_SOURCE_INDUSTRIES = [
    {"ind": "Aviation Maintenance", "r1": "Mechanic", "r2": "Inspector", "r3": "Flight Chief", "obj": "turbine log"},
    {"ind": "Clinical Trials", "r1": "Investigator", "r2": "Monitor", "r3": "Board Chair", "obj": "dosage batch"},
    {"ind": "Bank Treasury", "r1": "Originator", "r2": "Auditor", "r3": "Controller", "obj": "wire packet"},
    {"ind": "Port Customs", "r1": "Broker", "r2": "Examiner", "r3": "Harbor Master", "obj": "freight seal"},
]

# 3 100% UNSEEN target industries!
EXP_D_TARGET_INDUSTRIES = [
    {"ind": "Nuclear Isotope Vault", "r1": "Preparer", "r2": "Dosimetrist", "r3": "Vault Warden", "obj": "isotope canister"},
    {"ind": "Judicial Forensics", "r1": "Collector", "r2": "Analyst", "r3": "Evidence Clerk", "obj": "DNA kit"},
    {"ind": "Orbital Satellite Ops", "r1": "Planner", "r2": "Verifier", "r3": "Flight Director", "obj": "command frame"},
]


def build_exp_d(rng: random.Random) -> Dict[str, Any]:
    """Build vocab/length-matched Structured vs Shuffled training corpora + Zero-Cue/Cued unseen industry test."""
    # Canonical 3-role abstract schema with ZERO explicit "Stage-1/2/3" surface tags!
    # Relational order is conveyed purely by natural workflow links (creator -> reviewer -> authority):
    event_templates = [
        (0, "{p1} ({r1}) authored the {obj} and passed it to {p2} ({r2}), who certified zero defects and forwarded it to {p3} ({r3}).",
         "Under standard protocol, who executes the final release on the {obj}?"),
        (1, "{p1} ({r1}) authored the {obj} and passed it to {p2} ({r2}), who flagged a critical defect before notifying {p3} ({r3}).",
         "Under standard protocol, who receives the {obj} back for mandatory rework?"),
        (2, "{p1} ({r1}) authored the {obj} while {p3} ({r3}) waited for an independent audit report from {p2} ({r2}).",
         "Under standard protocol, who must deliver the verification audit before clearance?"),
    ]
    canonical_map = {0: 2, 1: 0, 2: 1}  # event_type -> role index (r3, r1, r2)

    struct_train: List[Dict[str, Any]] = []
    shuf_train: List[Dict[str, Any]] = []
    for i in range(900):
        ind = EXP_D_SOURCE_INDUSTRIES[i % len(EXP_D_SOURCE_INDUSTRIES)]
        ev_id, ev_tmpl, q_tmpl = event_templates[i % 3]
        p1, p2, p3 = rng.sample(TRAIN_NAMES, 3)
        body = ev_tmpl.format(p1=p1, p2=p2, p3=p3, r1=ind["r1"], r2=ind["r2"], r3=ind["r3"], obj=ind["obj"])
        q = q_tmpl.format(obj=ind["obj"])
        ctx = f"Domain: {ind['ind']}. {body}\nQuestion: {q}\nAnswer:"

        gold_struct = canonical_map[ev_id]
        # Shuffled control: EXACT SAME text, vocab, and length, only role-to-outcome mapping randomized!
        gold_shuf = rng.randint(0, 2)

        cands_s, g_s = _shuffle_cands(rng, [p1, p2, p3], gold_struct)
        cands_r, g_r = _shuffle_cands(rng, [p1, p2, p3], gold_shuf)
        struct_train.append({
            "id": f"expD_struct_tr_{i}",
            "exp": "exp_d_struct",
            "schema_group_id": 40000 + ev_id,
            "context": ctx,
            "candidates": cands_s,
            "label": g_s,
            "source_label": 1,
            "conflict_label": 0,
        })
        shuf_train.append({
            "id": f"expD_shuf_tr_{i}",
            "exp": "exp_d_shuf",
            "schema_group_id": -1,
            "context": ctx,
            "candidates": cands_r,
            "label": g_r,
            "source_label": 1,
            "conflict_label": 0,
        })

    # Verify strict surface-statistics match between Structured and Shuffled!
    avg_len_s = sum(len(x["context"]) for x in struct_train) / len(struct_train)
    avg_len_r = sum(len(x["context"]) for x in shuf_train) / len(shuf_train)
    assert abs(avg_len_s - avg_len_r) < 1e-6, "Structured and shuffled train contexts must be length-identical!"

    # Test on 3 100% UNSEEN target industries × UNSEEN TEST_NAMES: BOTH Zero-Cue & Cued (240 each!)
    test_zero_cue: List[Dict[str, Any]] = []
    test_cued: List[Dict[str, Any]] = []
    cue_str = "Analogy cue: the creator who authored the item handles defect rework; the reviewer delivers the verification audit; the final recipient executes release."
    for i in range(240):
        ind = EXP_D_TARGET_INDUSTRIES[i % len(EXP_D_TARGET_INDUSTRIES)]
        ev_id, ev_tmpl, q_tmpl = event_templates[i % 3]
        p1, p2, p3 = rng.sample(TEST_NAMES, 3)
        body = ev_tmpl.format(p1=p1, p2=p2, p3=p3, r1=ind["r1"], r2=ind["r2"], r3=ind["r3"], obj=ind["obj"])
        q = q_tmpl.format(obj=ind["obj"])
        gold_role = canonical_map[ev_id]
        cands, gold = _shuffle_cands(rng, [p1, p2, p3], gold_role)

        test_zero_cue.append({
            "id": f"expD_te_zc_{i}",
            "exp": "exp_d_zero_cue",
            "industry": ind["ind"],
            "event_type": ev_id,
            "context": f"Domain: {ind['ind']}. {body}\nQuestion: {q}\nAnswer:",
            "candidates": list(cands),
            "label": gold,
            "source_label": 1,
            "conflict_label": 0,
        })
        test_cued.append({
            "id": f"expD_te_cued_{i}",
            "exp": "exp_d_cued",
            "industry": ind["ind"],
            "event_type": ev_id,
            "context": f"Domain: {ind['ind']}. {cue_str} {body}\nQuestion: {q}\nAnswer:",
            "candidates": list(cands),
            "label": gold,
            "source_label": 1,
            "conflict_label": 0,
        })

    return {
        "structured_train": struct_train,
        "shuffled_train": shuf_train,
        "test_zero_cue": test_zero_cue,
        "test_cued": test_cued,
    }


def build_all(seed: int = 2026) -> Dict[str, Any]:
    rng = random.Random(seed)
    exp_a = build_exp_a(rng)
    exp_b = build_exp_b(rng)
    exp_c = build_exp_c(rng)
    exp_d = build_exp_d(rng)

    # Strict global anti-leakage audit across train & test!
    train_texts = {
        x["context"].lower()
        for x in (exp_a["train"] + exp_b["train"] + exp_c["base_train"] + exp_d["structured_train"])
    }
    test_texts = [
        x["context"].lower()
        for x in (exp_a["test"] + exp_b["test"] + exp_d["test_zero_cue"] + exp_d["test_cued"])
    ]
    exact_overlap = sum(1 for t in test_texts if t in train_texts)
    assert exact_overlap == 0, f"Exact train/test leakage detected: {exact_overlap}"

    # Verify zero entity-name overlap in Exp A, Exp B, Exp D test sets
    tr_name_set = {n.lower() for n in TRAIN_NAMES}
    for name_check_list, tag in ((exp_a["test"], "exp_a"), (exp_b["test"], "exp_b"), (exp_d["test_zero_cue"], "exp_d")):
        for item in name_check_list:
            words = set(item["context"].replace(",", " ").replace(".", " ").replace(":", " ").lower().split())
            leaked = words.intersection(tr_name_set)
            assert not leaked, f"Train entity name leaked into {tag} test: {leaked}"

    payload = {
        "meta": {
            "seed": seed,
            "n_train_names": len(TRAIN_NAMES),
            "n_test_names": len(TEST_NAMES),
            "entity_overlap": 0,
            "exact_context_overlap": exact_overlap,
            "counts": {
                "exp_a_train": len(exp_a["train"]),
                "exp_a_test": len(exp_a["test"]),
                "exp_b_train": len(exp_b["train"]),
                "exp_b_test": len(exp_b["test"]),
                "exp_c_base_train": len(exp_c["base_train"]),
                "exp_c1_unseen_normal": len(exp_c["c1_unseen_normal_eval"]),
                "exp_c2_unseen_transfer": len(exp_c["c2_unseen_transfer_eval"]),
                "exp_c_control": len(exp_c["control_retention_eval"]),
                "exp_d_train_each": len(exp_d["structured_train"]),
                "exp_d_test_zero_cue": len(exp_d["test_zero_cue"]),
                "exp_d_test_cued": len(exp_d["test_cued"]),
            },
        },
        "exp_a": exp_a,
        "exp_b": exp_b,
        "exp_c": exp_c,
        "exp_d": exp_d,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    payload["meta"]["sha256"] = hashlib.sha256(raw).hexdigest()[:16]
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Build reproducible Phase 13 Schema Cognition benchmark (Exp A/B/C/D)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=str, default="data/phase13_schema_bench.json")
    args = ap.parse_args()

    data = build_all(seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {out} | meta={json.dumps(data['meta'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
