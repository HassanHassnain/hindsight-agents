"""Credibility audit for the Hindsight results.

Answers: (1) are agent/step metrics computed independently? (2) are the labels
coupled in corpus generation (does agent-correct force step-correct)? (3) does the
trace text leak the fault type / culprit? (4) what does the agent confusion matrix
look like?
"""
from __future__ import annotations
import sys
import collections
from hindsight.training.dataset import load_corpus, trace_to_text
from hindsight.eval.harness import stratified_split
from hindsight.eval.metrics import score
from hindsight.attribution import LearnedAttributor, HeuristicAttributor

CORPUS = sys.argv[1] if len(sys.argv) > 1 else "data/corpus/corpus_5k.jsonl"
runs = load_corpus(CORPUS)
print(f"corpus={CORPUS}  n={len(runs)}")

# ---------- (2) label-coupling: how many events does the culprit agent own? ----------
print("\n=== COUPLING: events owned by the culprit agent, per fault type ===")
print(f"{'fault_type':<26}{'n':>6}{'culprit':>12}{'#culprit_events (min/median/max)':>34}")
by_ft = collections.defaultdict(list)
for r in runs:
    gt = r.ground_truth
    n_culprit = sum(1 for ev in r.ordered() if ev.agent == gt.culprit_agent)
    by_ft[gt.fault_type].append((gt.culprit_agent, n_culprit))
for ft, rows in sorted(by_ft.items()):
    ncs = sorted(n for _, n in rows)
    culprit = rows[0][0]
    med = ncs[len(ncs)//2]
    print(f"{ft:<26}{len(rows):>6}{culprit:>12}{f'{ncs[0]}/{med}/{ncs[-1]}':>34}")
print("(if #culprit_events==1, agent-correct == step-correct is FORCED for that type;\n"
      " researcher faults have multiple researcher steps, so agent/step CAN decouple.)")

# ---------- (3) leakage scan ----------
print("\n=== LEAKAGE: does the trace prompt contain fault-type / culprit tells? ===")
tokens = ["hallucinat", "misreport", "overcorrect", "drop_step", "wrong_op",
          "calculator_error", "fault", "culprit", "decisive", "ground_truth", "expected"]
hits = collections.Counter()
ftname_hits = 0
for r in runs:
    p = trace_to_text(r).lower()
    for t in tokens:
        if t in p:
            hits[t] += 1
    if r.ground_truth.fault_type.lower() in p:
        ftname_hits += 1
print("token occurrences across all prompts:", dict(hits) or "{} (none)")
print("prompts containing the literal fault_type string:", ftname_hits, f"/ {len(runs)}")

# ---------- (1)+(4) metric independence + discordance + confusion (GBM) ----------
print("\n=== METRIC INDEPENDENCE: discordance counts on the random split ===")
train, test = stratified_split(runs, train_frac=0.6, seed=0)
def discordance(attr, name):
    attr.fit(train) if attr.requires_training else None
    preds = attr.attribute_many(test)
    by_id = {r.run_id: r for r in test}
    a_only = s_only = both = neither = 0
    conf = collections.Counter()
    for p in preds:
        r = by_id[p.run_id]
        gt = r.ground_truth
        a = p.predicted_agent == gt.culprit_agent
        if p.predicted_event_id is not None and gt.decisive_event_id is not None:
            s = p.predicted_event_id == gt.decisive_event_id
        else:
            s = p.predicted_step_index == gt.decisive_step_index
        both += a and s
        neither += (not a) and (not s)
        a_only += a and not s
        s_only += (not a) and s
        conf[(gt.culprit_agent, p.predicted_agent)] += 1
    s_ = score(name, preds, test)
    print(f"\n{name}: agent_acc={s_.agent_acc:.3f} step_acc={s_.step_acc:.3f}  "
          f"| agent✓step✗={a_only}  agent✗step✓={s_only}  both✓={both}  both✗={neither}")
    return conf
discordance(HeuristicAttributor("random"), "heuristic_random")
discordance(HeuristicAttributor("first"), "heuristic_first")
conf = discordance(LearnedAttributor(model="gbm", feature_set="all"), "learned_gbm")

print("\n=== AGENT CONFUSION (learned_gbm, random split): true -> predicted ===")
agents = ["planner", "researcher", "calculator", "writer", "critic"]
hdr = "true\\pred"
print(f"{hdr:<12}" + "".join(f"{a[:5]:>8}" for a in agents))
for t in agents:
    row = "".join(f"{conf.get((t,p),0):>8}" for p in agents)
    print(f"{t:<12}{row}")
