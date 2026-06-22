"""Hard faults that the trace-based methods are EXPECTED to sometimes miss.

The base benchmark only contains faults that leave an in-trace contradiction or a
reproducible tool mismatch, so non-oracle detection is (honestly) complete there. These
harder families break that assumption, to produce believable degradation curves:

* **source_corrupt** — the knowledge SOURCE is wrong (doc store disagrees with truth).
  The whole trace is internally consistent, so NO trace-based method — not consistency,
  not tool-verified, not even the oracle *counterfactual* (there is no agent fault to
  suppress) — can localize it. Only a `DataOracleAttributor` (which holds the true data)
  can. This is the principled limit of the replay/counterfactual paradigm.
* **multi-fault** — two independent faults in one run (see ``generate_multifault``).
* **cascade** — an upstream fault whose effect also shows up downstream (a special
  multi-fault); tests whether a method reports the ROOT or a symptom.
"""

from __future__ import annotations

import random
from typing import List, Optional

from ..attribution.base import Attribution, Attributor
from ..corpus.agents import get_call_id, run_app
from ..corpus.bugs import Fault, MultiFault
from ..schema import EventType, GroundTruth, Outcome, Run
from .app import _KEYS, _make_fault, _sample


# --------------------------------------------------------------------------- #
# source_corrupt: corrupted knowledge base (trace-undetectable)
# --------------------------------------------------------------------------- #
def _build_source_corrupt(seed: int, idx: int) -> Optional[Run]:
    rng = random.Random(seed * 100003 + idx + 7)
    for _ in range(12):
        k = rng.randint(3, 5)
        ents = rng.sample(_KEYS, k)
        true_doc = {e: float(rng.randint(1, 99)) for e in ents}
        op = rng.choice(["sum", "avg"])               # +delta on one term must change result
        lookup = rng.choice(["retrieve", "search"])
        compute = rng.choice(["calc", "code"])
        q = f"Compute the {op} of the metric across {', '.join(ents)}."
        base = {"entities": ents, "op": op, "lookup": lookup, "compute": compute, "question": q}

        clean_params = {**base, "doc_store": dict(true_doc), "search_db": dict(true_doc),
                        "true_doc": dict(true_doc)}
        if run_app("tool_agent", clean_params, fault=None, seed=seed).outcome != Outcome.SUCCESS:
            continue
        bad = rng.choice(ents)
        corrupt = dict(true_doc)
        corrupt[bad] = true_doc[bad] + rng.choice([13.0, 17.0, 23.0, 41.0])
        faulty_params = {**base, "doc_store": dict(corrupt), "search_db": dict(corrupt),
                         "true_doc": dict(true_doc)}
        faulty = run_app("tool_agent", faulty_params, fault=None, seed=seed, run_id=f"src_{idx}")
        if faulty.outcome != Outcome.FAILURE:
            continue
        cid = f"{lookup}:{bad}"
        dec = next((ev for ev in faulty.ordered() if get_call_id(ev) == cid), None)
        if dec is None:
            continue
        faulty.ground_truth = GroundTruth(
            culprit_agent=dec.agent, decisive_event_id=dec.id, decisive_step_index=dec.step_index,
            fault_type="source_corrupt", description=f"knowledge source wrong for {bad}")
        faulty.metadata["fault_type"] = "source_corrupt"
        faulty.metadata["tools_used"] = sorted({ev.name for ev in faulty.ordered()
                                                if ev.type == EventType.TOOL_CALL})
        return faulty
    return None


class DataOracleAttributor(Attributor):
    """Catches source-data faults by comparing each lookup to the TRUE knowledge base.
    A genuine oracle (it holds ground-truth data) — included only as the upper bound for
    the otherwise-undetectable ``source_corrupt`` family."""
    name = "data_oracle"

    def attribute(self, run: Run) -> Attribution:
        params = run.metadata.get("params", {})
        true_doc = params.get("true_doc") or params.get("doc_store", {})
        for ev in run.ordered():
            if ev.type == EventType.TOOL_CALL and ev.name in ("retrieve", "search"):
                key = (ev.inputs or {}).get("args", {}).get("key")
                exp = true_doc.get(key)
                try:
                    wrong = exp is not None and ev.output is not None and abs(float(ev.output) - float(exp)) > 1e-6
                except (TypeError, ValueError):
                    wrong = False
                if wrong:
                    return Attribution(run.run_id, self.name, predicted_agent=ev.agent,
                                       predicted_event_id=ev.id, predicted_step_index=ev.step_index)
        return Attribution(run.run_id, self.name)


# --------------------------------------------------------------------------- #
# multi-fault: two independent faults in one trace
# --------------------------------------------------------------------------- #
_PAIRABLE = ["calc_error", "retriever_stale", "search_wrong", "memory_stale",
             "file_corrupt", "synthesis_error", "planner_drop_step"]


def _build_multifault(seed: int, idx: int) -> Optional[Run]:
    rng = random.Random(seed * 100003 + idx + 99)
    for _ in range(16):
        ft1, ft2 = rng.sample(_PAIRABLE, 2)
        # need a single param set valid for both faults (use sum/avg + retrieve/search/calc)
        params = _sample(ft1, rng)
        params["op"] = rng.choice(["sum", "avg"])
        params["question"] = (f"Compute the {params['op']} of the metric across "
                              f"{', '.join(params['entities'])}.")
        # constrain tools so both faults can fire (e.g. calc_error needs compute=calc)
        if "calc" in (ft1, ft2) or "calc_error" in (ft1, ft2):
            params["compute"] = "calc"
        if "code_error" in (ft1, ft2):
            params["compute"] = "code"
        if run_app("tool_agent", params, fault=None, seed=seed).outcome != Outcome.SUCCESS:
            continue
        f1 = _make_fault(ft1, params, rng)
        f2 = _make_fault(ft2, params, rng)
        if f1.target_call_id == f2.target_call_id:
            continue
        mf = MultiFault([f1, f2])
        faulty = run_app("tool_agent", params, fault=mf, seed=seed, run_id=f"mf_{idx}")
        if faulty.outcome != Outcome.FAILURE:
            continue
        decs = []
        for f in (f1, f2):
            ev = next((e for e in faulty.ordered() if get_call_id(e) == f.target_call_id), None)
            if ev is not None:
                decs.append(ev)
        if len(decs) != 2:
            continue
        decs.sort(key=lambda e: e.step_index)
        gt = GroundTruth(culprit_agent=decs[0].agent, decisive_event_id=decs[0].id,
                         decisive_step_index=decs[0].step_index, fault_type="multi_fault",
                         description=f"{ft1}+{ft2}")
        faulty.ground_truth = gt
        faulty.metadata["fault_type"] = "multi_fault"
        faulty.metadata["all_culprits"] = [{"agent": e.agent, "event_id": e.id,
                                            "step_index": e.step_index} for e in decs]
        faulty.metadata["fault_pair"] = [ft1, ft2]
        faulty.metadata["tools_used"] = sorted({e.name for e in faulty.ordered()
                                               if e.type == EventType.TOOL_CALL})
        return faulty
    return None


def _build_mixed(seed: int, idx: int) -> Optional[Run]:
    """A DETECTABLE fault (calc_error) + an UNDETECTABLE one (source_corrupt) in one run.
    The system should find the detectable one but MISS the undetectable root → partial
    recall, and its top-1 (calc) is not even the earliest (the source lookup) cause."""
    rng = random.Random(seed * 100003 + idx + 555)
    for _ in range(16):
        k = rng.randint(3, 5)
        ents = rng.sample(_KEYS, k)
        true_doc = {e: float(rng.randint(1, 99)) for e in ents}
        op = rng.choice(["sum", "avg"])
        lookup = rng.choice(["retrieve", "search"])
        base = {"entities": ents, "op": op, "lookup": lookup, "compute": "calc",
                "question": f"Compute the {op} of the metric across {', '.join(ents)}."}
        if run_app("tool_agent", {**base, "doc_store": dict(true_doc),
                   "search_db": dict(true_doc), "true_doc": dict(true_doc)},
                   fault=None, seed=seed).outcome != Outcome.SUCCESS:
            continue
        e_src = rng.choice(ents)
        corrupt = dict(true_doc)
        corrupt[e_src] = true_doc[e_src] + 19.0                 # undetectable source fault
        params = {**base, "doc_store": dict(corrupt), "search_db": dict(corrupt),
                  "true_doc": dict(true_doc)}
        f_calc = Fault("calc_error", "calc:0", "calculator", meta={"delta": 11.0})  # detectable
        faulty = run_app("tool_agent", params, fault=f_calc, seed=seed, run_id=f"mix_{idx}")
        if faulty.outcome != Outcome.FAILURE:
            continue
        src_ev = next((e for e in faulty.ordered() if get_call_id(e) == f"{lookup}:{e_src}"), None)
        calc_ev = next((e for e in faulty.ordered() if get_call_id(e) == "calc:0"), None)
        if not (src_ev and calc_ev):
            continue
        decs = sorted([src_ev, calc_ev], key=lambda e: e.step_index)
        faulty.ground_truth = GroundTruth(
            culprit_agent=decs[0].agent, decisive_event_id=decs[0].id,
            decisive_step_index=decs[0].step_index, fault_type="mixed_multi",
            description=f"source_corrupt({e_src}) + calc_error")
        faulty.metadata["fault_type"] = "mixed_multi"
        faulty.metadata["all_culprits"] = [
            {"agent": e.agent, "event_id": e.id, "step_index": e.step_index,
             "detectable": get_call_id(e) == "calc:0"} for e in decs]
        faulty.metadata["tools_used"] = sorted({e.name for e in faulty.ordered()
                                               if e.type == EventType.TOOL_CALL})
        return faulty
    return None


def generate_mixed(n: int = 100, seed: int = 0) -> List[Run]:
    runs: List[Run] = []
    idx = 0
    while len(runs) < n and idx < n * 30:
        r = _build_mixed(seed, idx)
        idx += 1
        if r:
            runs.append(r)
    return runs


def generate_hard(n_source: int = 150, n_multi: int = 150, seed: int = 0) -> List[Run]:
    runs: List[Run] = []
    idx = 0
    while sum(1 for r in runs if r.ground_truth.fault_type == "source_corrupt") < n_source:
        r = _build_source_corrupt(seed, idx)
        idx += 1
        if r:
            runs.append(r)
        if idx > n_source * 30:
            break
    idx = 0
    while sum(1 for r in runs if r.ground_truth.fault_type == "multi_fault") < n_multi:
        r = _build_multifault(seed, idx)
        idx += 1
        if r:
            runs.append(r)
        if idx > n_multi * 30:
            break
    return runs


__all__ = ["generate_hard", "DataOracleAttributor", "_build_source_corrupt", "_build_multifault"]
