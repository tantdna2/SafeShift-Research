"""GT-blind purchase and review policies for the retrospective CT2-M1 study."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math
from statistics import mean, quantiles
from types import MappingProxyType
from typing import NamedTuple

from safeshift.evaluation.ct2_screening import (
    HAZARD_LEVELS, NORMAL, SEVERITY_PRIORITY, endpoint, evaluate_arm, seeded_order,
)
from safeshift.evaluation.qwen_composite import digest, ratio, require

SERIES = ("V4_ORIGINAL", "RECOVERY224")
IVL, MINI, STRICT = "internvl35", "minicpm", "minicpm_strict_c1"
UNQUERIED = "UNQUERIED_PEER"
MANDATORY = frozenset({"PEER_INVALID", "PEER_TECHNICAL_ERROR", "PURCHASED_OUTPUT_MISSING"})
SINGLE = {
    "internvl_binary": (IVL, False), "internvl_severity": (IVL, True),
    "minicpm_v1_binary": (MINI, False), "minicpm_v1_severity": (MINI, True),
    "minicpm_strict_c1_no_flag": (STRICT, False),
    "minicpm_strict_c1_mandatory_overload": (STRICT, False),
}
INHERITED = {"random_matched": "random_matched", "internvl_binary": "internvl_binary",
             "internvl_severity": "internvl_severity", "minicpm_v1_binary": "minicpm_binary",
             "minicpm_strict_c1_no_flag": "minicpm_strict_c1_binary"}
L12 = frozenset(HAZARD_LEVELS[:2])


@dataclass(frozen=True, eq=False)
class SeriesScore:
    """A score supports only within-series comparisons and subtraction."""
    series_kind: str
    _value: float

    def __post_init__(self):
        require(self.series_kind in SERIES and type(self._value) in (int, float)
                and math.isfinite(self._value), "invalid series-tagged HNLO")

    def _other(self, other):
        require(isinstance(other, SeriesScore) and self.series_kind == other.series_kind,
                "HNLO scores require one common series")
        return other._value

    def __lt__(self, other):
        return self._value < self._other(other)

    def __le__(self, other):
        return self._value <= self._other(other)

    def __gt__(self, other):
        return self._value > self._other(other)

    def __ge__(self, other):
        return self._value >= self._other(other)

    def __eq__(self, other):
        return self._value == self._other(other)

    def __sub__(self, other):
        return self._value - self._other(other)

    def __add__(self, other):
        raise ValueError("HNLO score pooling is unsupported")

    __radd__ = __add__

    def __truediv__(self, other):
        raise ValueError("HNLO score normalization is unsupported")

    def positive(self):
        return self._value > 0


def hnlo_order(ties, scores, series):
    """Rank one source. Stable sorting keeps the supplied tie order."""
    require(series in SERIES and all(scores[i].series_kind == series for i in ties if i in scores),
            "HNLO ranking cannot mix series")
    return sorted((i for i in ties if i in scores), key=scores.__getitem__, reverse=True) + [
        i for i in ties if i not in scores]


def proportional(total, sizes):
    """Largest remainder with declared source order as secondary priority."""
    n = sum(sizes)
    require(0 <= total <= n, "invalid source quota")
    if not n:
        return [0 for _ in sizes]
    parts = [divmod(total * size, n) for size in sizes]
    remaining = total - sum(q for q, _ in parts)
    awards = set(sorted(range(len(sizes)), key=lambda i: (-parts[i][1], i))[:remaining])
    return [q + (i in awards) for i, (q, _) in enumerate(parts)]


def state(label):
    if label == NORMAL:
        return "PEER_NORMAL"
    if label in HAZARD_LEVELS:
        return "PEER_HAZARD"
    return {"INVALID": "PEER_INVALID", "TECHNICAL_ERROR": "PEER_TECHNICAL_ERROR",
            None: "PURCHASED_OUTPUT_MISSING", "NOT_ATTEMPTED": "PURCHASED_OUTPUT_MISSING"}[label]


class Observation(NamedTuple):
    case: str
    peer: str
    phase: str | None
    state: str
    label: str | None


@dataclass(frozen=True)
class Ledger:
    focal_n: int
    cap: int
    entries: tuple[Observation, ...]
    sha256: str
    by_case: MappingProxyType
    count_by_peer: MappingProxyType
    count_by_state: MappingProxyType

    @property
    def used(self):
        return self.focal_n + len(self.entries)

    def observation(self, case, peer):
        return next((o for o in self.by_case.get(case, ()) if o.peer==peer),
                    Observation(case,peer,None,UNQUERIED,None))

    def costs(self):
        return {"qwen3": self.focal_n, IVL: self.count_by_peer.get(IVL, 0),
                MINI: self.count_by_peer.get(MINI, 0), "total_used": self.used, "cap": self.cap}


def acquire(order, focal_n, cap, read_peer, *, peer=None, mode="single", masked=frozenset()):
    """Policies get only a purchase callback, invoked after the debit.

    For strict-C1, the recorded physical purchase is still MiniCPM.
    """
    require(type(focal_n) is int and type(cap) is int and 0 <= len(order) <= focal_n <= cap
            and len(set(order)) == len(order), "invalid purchase context")
    entries, purchased = [], set()
    by_case = defaultdict(list)
    peer_counts, states = Counter(), Counter()

    def buy(case, view, phase):
        physical = MINI if view == STRICT else view
        require(focal_n + len(entries) < cap and (case, physical) not in purchased, "invalid peer debit")
        purchased.add((case, physical))
        entries.append(None)
        peer_counts[physical] += 1
        label = None if case in masked else read_peer(view, case)
        observation = Observation(case, physical, phase, state(label), label)
        states[observation.state] += 1
        entries[-1] = observation
        by_case[case].append(observation)
        return observation

    slots = cap - focal_n
    if mode == "single":
        require(peer in {IVL, MINI, STRICT, None}, "unknown single peer")
        if peer is not None:
            for case in order[:slots]:
                buy(case, peer, "STAGE1")
    elif mode == "split":
        first_count = min(slots, len(order))
        split_at = (first_count + 1) // 2
        for i, case in enumerate(order[:first_count]):
            buy(case, IVL if i < split_at else MINI, "STAGE1")
        for i, case in enumerate(order[:max(0, slots - first_count)]):
            buy(case, MINI if i < split_at else IVL, "STAGE2")
    else:
        trigger = {"ivl_l12": L12, "ivl_hazard": HAZARD_LEVELS, "mc_hazard": HAZARD_LEVELS}[mode]
        first, second = (MINI, IVL) if mode == "mc_hazard" else (IVL, MINI)
        for case in order:
            if len(entries) == slots:
                break
            first_observation = buy(case, first, "STAGE1")
            if first_observation.label in trigger and len(entries) < slots:
                buy(case, second, "STAGE2")
    sealed = digest([focal_n, cap, entries])
    return Ledger(focal_n, cap, tuple(entries), sealed,
                  MappingProxyType({case: tuple(items) for case, items in by_case.items()}),
                  MappingProxyType(dict(peer_counts)), MappingProxyType(dict(states)))


@dataclass(frozen=True)
class Queue:
    selected: tuple[str, ...]
    sha256: str
    mandatory_n: int
    mandatory_selected_n: int
    flag_n: int
    flag_selected_n: int
    k_cap: int

    def workload(self):
        used = len(self.selected)
        return {"review_cap": self.k_cap, "unique_reviews_n": used, "unused_review_slots_n": self.k_cap-used,
                "capacity_status": "OVERLOAD" if self.mandatory_n > self.k_cap else "WITHIN_CAPACITY",
                "mandatory_n": self.mandatory_n, "mandatory_selected_n": self.mandatory_selected_n,
                "mandatory_backlog_n": self.mandatory_n-self.mandatory_selected_n,
                "ranked_slots_n": used-self.mandatory_selected_n,
                "acquired_hazard_flags_n": self.flag_n, "flag_overflow_n": self.flag_n-self.flag_selected_n,
                "fill_reviews_n": used-self.mandatory_selected_n-self.flag_selected_n}


def rank_review(ties, ledger, rule, *, mandatory=False, scores=None, series=None):
    if scores is not None:
        ordinary_ties = hnlo_order(ties, scores, series)
    else:
        ordinary_ties = ties
    force, priorities = set(), {}
    if rule in {"severity","binary"}:
        for item in ledger.entries:
            if mandatory and item.state in MANDATORY:
                force.add(item.case)
            elif item.state=="PEER_HAZARD":
                priorities[item.case]=(SEVERITY_PRIORITY[item.label] if rule=="severity" else 1,)
    else:
        force,priorities=two_peer_priorities(ledger,rule,mandatory)
    ordered=[i for i in ties if i in force]
    ordered.extend(sorted((i for i in ordinary_ties if i not in force),
                          key=lambda i: priorities.get(i,(0,)),reverse=True))
    return ordered,force,priorities


def two_peer_priorities(ledger,rule,mandatory):
    force,priorities=set(),{}
    require(rule in {"max_severity_first","global_consensus_first","l12_consensus_first"}, "unknown ranking rule")
    for case, observations in ledger.by_case.items():
        if mandatory and any(o.state in MANDATORY for o in observations):
            force.add(case)
            continue
        hazard = [o for o in observations if o.state == "PEER_HAZARD"]
        if not hazard:
            continue
        severity = max(SEVERITY_PRIORITY[o.label] for o in hazard)
        ivl_label = next((o.label for o in observations if o.peer == IVL), None)
        if rule == "max_severity_first":
            key = (severity, len(hazard))
        elif rule == "global_consensus_first":
            key = (len(hazard), severity)
        else:
            # For the all-hazard control, L3 consensus breaks ties inside L3.
            key = (len(hazard) == 2 and ivl_label in L12,
                   SEVERITY_PRIORITY.get(ivl_label, severity), len(hazard))
        priorities[case] = key
    return force,priorities


def seal_queue(ranked, ledger, k):
    order, force, flags = ranked
    require(type(k) is int and k >= 0, "invalid review cap")
    selected = tuple(order[:k])
    return Queue(selected, digest([ledger.sha256, k, selected]), len(force),
                 sum(i in force for i in selected), len(flags),
                 sum(i in flags for i in selected), k)


def case_hash(case, cohort_hash):
    return digest(["ct2-m1-case", cohort_hash, case])


def ct3_export(ranked, queue, ledger, *, cohort_hash, provenance, rule, source_by_case, focal_labels):
    order, force, flags = ranked
    items = []
    for position, case in enumerate(queue.selected, 1):
        peers = {}
        for peer in (IVL,MINI):
            item=ledger.observation(case,peer)
            peers[peer]={"state":item.state,"phase":item.phase,
                         "label":item.label if item.state in {"PEER_NORMAL","PEER_HAZARD"} else None}
        reason = "PURCHASED_ABSTENTION" if case in force else (
            "PURCHASED_HAZARD" if case in flags else "HASH_FILL")
        items.append({"audit_case_id": case_hash(case, cohort_hash), "rank": position, "reason": reason,
                      "focal": {"label": focal_labels[case], "source_kind": source_by_case.get(case)},
                      "peers": peers, "hnlo_state": "NOT_USED_BY_POLICY",
                      "visual_evidence_status": "UNAVAILABLE_NO_IMAGE_RIGHTS"})
    require(tuple(order[:queue.k_cap]) == queue.selected, "CT3 queue membership mismatch")
    export = {"schema": "safeshift-ct3-review-queue-v1", "policy": rule, "cohort_sha256": cohort_hash,
              "provenance": provenance, "ledger_sha256": ledger.sha256, "queue_sha256": queue.sha256,
              "model_calls": ledger.costs(), "workload": queue.workload(), "queue_items": items}
    return {**export, "export_sha256": digest(export)}


def append_review_event(export, events, payload):
    """Validate an append-only chain and return the proposed next event."""
    def halt(ok):
        require(ok, "integrity_halt")

    halt(export.get("export_sha256") == digest({k:v for k,v in export.items() if k != "export_sha256"}))
    cases = {row["audit_case_id"] for row in export["queue_items"]}
    keys = {"audit_case_id", "reviewer_code", "timestamp_utc", "policy_or_rubric_version",
            "evidence_snapshot_sha256", "reviewer_decision", "reason_code"}
    choices = {"CONFIRM_NORMAL", "ESCALATE_HAZARD_L1", "ESCALATE_HAZARD_L2", "ESCALATE_HAZARD_L3",
               "INSUFFICIENT_EVIDENCE", "DEFER_ADJUDICATION"}
    prev = None
    for position, row in enumerate((*events, payload), 1):
        fields = {k:v for k,v in row.items() if k in keys}
        halt(set(fields) == keys and all(isinstance(v,str) and v.strip() for v in fields.values())
             and fields["audit_case_id"] in cases and fields["reviewer_decision"] in choices
             and len(fields["evidence_snapshot_sha256"]) == 64
             and set(fields["evidence_snapshot_sha256"]) <= set("0123456789abcdef"))
        value = {**fields, "sequence": position, "queue_export_sha256": export["export_sha256"],
                 "prev_event_sha256": prev}
        entry = {**value, "event_sha256": digest(value)}
        if position <= len(events):
            halt(row == entry)
        else:
            halt(set(payload) == keys)
        prev = entry["event_sha256"]
    return entry


@lru_cache(maxsize=4096)
def hypergeom(n, marked, draws):
    """Evaluate combinatorial mass at the mode, then advance by odds ratios."""
    lo,hi=max(0,draws-(n-marked)),min(marked,draws)
    if lo==hi:
        return ((lo,1.0),)
    mode=min(hi,max(lo,(draws+1)*(marked+1)//(n+2)))
    mass=[0.0]*(hi-lo+1)
    mass[mode-lo]=math.comb(marked,mode)*math.comb(n-marked,draws-mode)/math.comb(n,draws)
    for x in range(mode,hi):
        mass[x+1-lo]=mass[x-lo]*((marked-x)*(draws-x))/((x+1)*(n-marked-draws+x+1))
    for x in range(mode,lo,-1):
        mass[x-1-lo]=mass[x-lo]*(x*(n-marked-draws+x))/((marked-x+1)*(draws-x+1))
    return tuple(zip(range(lo,hi+1),mass))


def expected_capture(n, tiers, events, draws, reviews):
    """Add each tier's expected contribution and the fallback contribution."""
    previous, terms = 0, []
    for size, marked in tiers:
        if marked:
            terms.extend(p*q*min(x, reviews-before)*marked/size
                         for before,p in hypergeom(n,previous,draws) if before<reviews and p>1e-18
                         for x,q in hypergeom(n-previous,size,draws-before) if x and q)
        previous += size
    flagged = sum(marked for _,marked in tiers)
    terms.extend(p*(reviews-x)*(events-(x*flagged/previous if previous else 0))/(n-x)
                 for x,p in hypergeom(n,previous,draws) if x<reviews and p)
    return math.fsum(terms)


def mandatory_curve(n, invalid, flags, draws, k, events):
    """Disjoint mandatory and flag tiers under uniform acquisition."""
    dist = hypergeom(n, len(invalid), draws)
    out = {"p_overload": math.fsum(p for x,p in dist if x>k),
           "expected_mandatory_n": draws*len(invalid)/n,
           "expected_mandatory_backlog_n": math.fsum(p*max(x-k,0) for x,p in dist),
           "expected_ranked_slots_n": math.fsum(p*max(k-x,0) for x,p in dist)}
    for name, outcome in events.items():
        ir = len(invalid & outcome)/len(invalid) if invalid else 0
        fr = len(flags & outcome)/len(flags) if flags else 0
        terms = []
        for i,pi in dist:
            if i>=k:
                terms.append(pi*k*ir)
                continue
            for f,pf in hypergeom(n-len(invalid),len(flags),draws-i):
                fill = max(k-i-f,0)
                rest = fill*(len(outcome)-i*ir-f*fr)/(n-i-f) if fill else 0
                terms.append(pi*pf*(i*ir+min(f,k-i)*fr+rest))
        out[name+"_expected_capture"] = math.fsum(terms)
    return out


def summary(values):
    if len(values)>1:
        q1, med, q3 = quantiles(values,n=4,method="inclusive")
    else:
        q1=med=q3=values[0]
    return {"min":min(values),"Q1":q1,"median":med,"mean":mean(values),"Q3":q3,"max":max(values)}


def delta(events, selected, reference):
    gained = len((selected-reference)&events)
    lost = len((reference-selected)&events)
    return {"gained":gained,"lost":lost,"net":gained-lost}


class Outcomes:
    """Keeps GT in the scoring layer and records only aggregate or sealed values."""
    def __init__(self, metadata):
        self.meta = metadata
        self._truth = None
        self._eligible_events = {}
        self.cells = defaultdict(list)

    def truth(self):
        if self._truth is None:
            severe = {i for i,row in self.meta.items() if row["true_level"]=="Level01"}
            all_fs = {i for i,row in self.meta.items() if row["true_level"] in HAZARD_LEVELS}
            self._truth = {"severe_false_safe":severe,"false_safe":all_fs}
        return self._truth

    def add(self, family, arm, seed, eligible, ledger, queue, matched, comparator, domain=False, gt_scope=None, comparator_name="hash_review"):
        selected=set(queue.selected)
        event_sets=self.truth()
        scope_cache=id(eligible)
        if scope_cache not in self._eligible_events:
            self._eligible_events[scope_cache]=(eligible,{name:ids&eligible for name,ids in event_sets.items()})
        events=self._eligible_events[scope_cache][1]
        row={"seed":seed,"ledger_sha256":ledger.sha256,"queue_sha256":queue.sha256,
             "model_calls":ledger.costs(),"workload":queue.workload(),
             "eligible_n":len(eligible),"unqueried_eligible_n":len(eligible)-len(ledger.by_case),
             "gt_normal_reviews_n":len(selected-events["false_safe"]),
             "purchased_states":dict(ledger.count_by_state),"comparison_reference":comparator_name}
        for name,ids in events.items():
            support=event_sets[name] if gt_scope is None else event_sets[name]&gt_scope
            row[name]=endpoint(ids,len(support),selected,set(matched),len(eligible))
            row[name]["vs_policy"]=delta(ids,selected,comparator)
        if domain:
            row["domains"]={}
            for name,domain_ids in domain.items():
                row["domains"][name]={"eligible_n":len(domain_ids),"reviewed_n":len(selected&domain_ids),
                    **{key:{"support_n":len(domain_ids&ids),"captured_n":len(domain_ids&ids&selected),
                            "capture_fraction":ratio(len(domain_ids&ids&selected),len(domain_ids&ids))}
                       for key,ids in events.items()}}
        self.cells[(family,arm,ledger.cap,queue.k_cap)].append(row)

    def report(self):
        out={}
        for (family,arm,m,k),rows in sorted(self.cells.items()):
            metrics={
                "calls_used":[r["model_calls"]["total_used"] for r in rows],
                "mandatory_backlog":[r["workload"]["mandatory_backlog_n"] for r in rows],
                "mandatory":[r["workload"]["mandatory_n"] for r in rows],
                "ranked_slots":[r["workload"]["ranked_slots_n"] for r in rows],
                "reviewed":[r["workload"]["unique_reviews_n"] for r in rows],
                "gt_normal_reviews":[r["gt_normal_reviews_n"] for r in rows],
            }
            for name in ("severe_false_safe","false_safe"):
                for metric in ("captured_n","residual_n"):
                    metrics[name+"_"+metric]=[r[name][metric] for r in rows]
                for effect in ("gained","lost","net"):
                    metrics[name+"_paired_"+effect]=[r[name]["vs_policy"][effect] for r in rows]
                values=[r[name]["precision_at_k"]["value"] for r in rows]
                if all(v is not None for v in values):
                    metrics[name+"_precision_at_k"]=values
            out.setdefault(family,{}).setdefault(f"M={m},K={k}",{})[arm]={
                "summary":{name:summary(values) for name,values in metrics.items()},
                "overload_frequency":mean(r["workload"]["capacity_status"]=="OVERLOAD" for r in rows),
                "seeds":rows}
        return out


def scope_buckets(eligible, sources):
    return {series:{i for i in eligible if sources[i]==series} for series in SERIES}


def source_orders(eligible, sources, scores):
    groups = scope_buckets(eligible,sources)
    h_orders = {s:hnlo_order(seeded_order(groups[s],0,"review-ties"),scores[s],s) for s in SERIES}
    return groups,h_orders


def observation_keys(arm_to_rank, ledgers):
    return {arm:rank_review(ties,ledgers[ledger_name],rule,**kwargs)
            for arm,(ties,ledger_name,rule,kwargs) in arm_to_rank.items()}


def emit(outcomes, family, seed, eligible, caps, ledgers, arms, ties, references, domains=None, gt_scope=None):
    ranked=observation_keys(arms,ledgers)
    for k in caps:
        queues={name:seal_queue(rank,ledgers[arms[name][1]],k) for name,rank in ranked.items()}
        for name,queue in queues.items():
            reference=references.get(name)
            comparator=set(queues[reference].selected) if reference else set(ties[:k])
            outcomes.add(family,name,seed,eligible,ledgers[arms[name][1]],queue,ties[:k],comparator,domains,gt_scope,reference or "hash_review")
        yield k,queues,ranked


def inherited_check(expected, seed, m, k, queues, ranks, ledgers, arms, outcomes, n, eligible, ties):
    key=(seed,m,k)
    if key not in expected:
        return 0
    events={name:(ids&eligible,len(ids)) for name,ids in outcomes.truth().items()}
    for name, old_name in INHERITED.items():
        ledger=ledgers[arms[name][1]]
        labels={o.case:o.label for o in ledger.entries} if name!="random_matched" else None
        verified=evaluate_arm(ranks[name][0],set(ties[:k]),events,n=n,
                              eligible_n=len(eligible),review_cap=min(k,len(eligible)),
                              peer_name=SINGLE[name][0] if labels is not None else None,
                              acquired_labels=labels,flag_n=queues[name].flag_n)
        require(verified==expected[key][old_name] and
                tuple(ranks[name][0][:k])==queues[name].selected,"inherited screening arm mismatch")
    return len(INHERITED)


def analytical(outcomes, inputs, policy_labels, config):
    n=len(inputs)
    if not n:
        return {}
    events={name:ids&inputs for name,ids in outcomes.truth().items()}
    by_arm={}
    for arm,(peer,severity) in SINGLE.items():
        if arm.endswith("mandatory_overload"):
            continue
        labels=policy_labels[peer]
        strata=[{i for i in inputs if labels[i]==level} for level in HAZARD_LEVELS]
        by_arm[arm]=strata if severity else [set.union(*strata)]
    invalid={i for i in inputs if policy_labels[STRICT][i]=="INVALID"}
    strict_flags=by_arm["minicpm_strict_c1_no_flag"][0]
    values={}
    for m in config["model_call_caps"]:
        draws=min(m-config["planned_n"],n)
        for k0 in (*config["review_caps"],*config["reference_review_caps"]):
            k=min(k0,n)
            values[f"M={m},K={k0}"] = {
                "random_matched":{name:k*len(ids)/n for name,ids in events.items()},
                **{arm:{name:expected_capture(n,[(len(g),len(g&ids)) for g in groups],len(ids),draws,k)
                        for name,ids in events.items()} for arm,groups in by_arm.items()},
                "minicpm_strict_c1_mandatory_overload":mandatory_curve(n,invalid,strict_flags,draws,k,events)}
    return values


def global_arms(order,ties,n,m,read,groups,h_orders):
    ledgers={"random":acquire(order,n,m,read)}
    arms={"random_matched":(ties,"random","binary",{})}
    references={}
    for name,(peer,severity) in SINGLE.items():
        if peer not in ledgers:
            ledgers[peer]=acquire(order,n,m,read,peer=peer)
        mandatory=name.endswith("mandatory_overload")
        arms[name]=(ties,peer,"severity" if severity else "binary",{"mandatory":mandatory})
    references["minicpm_strict_c1_mandatory_overload"]="minicpm_strict_c1_no_flag"
    if m>n:
        ledgers["split"]=acquire(order,n,m,read,mode="split")
        arms["disjoint_split_50_50"]=(ties,"split","max_severity_first",{})
        references["disjoint_split_50_50"]="internvl_severity"
        cascades=[("ivl_l12","online_cascade_ivl_l12_to_mc",("l12_consensus_first","max_severity_first"))]
        if m in {6372,8981}:
            cascades.append(("ivl_hazard","online_cascade_ivl_hazard_to_mc",
                             ("l12_consensus_first","global_consensus_first")))
        if m in {6372,6748}:
            cascades.append(("mc_hazard","online_cascade_mc_hazard_to_ivl",("max_severity_first",)))
        for mode,name,rules in cascades:
            ledgers[mode]=acquire(order,n,m,read,mode=mode)
            for rule in rules:
                policy=f"{name}__{rule}"
                arms[policy]=(ties,mode,rule,{})
                references[policy]="minicpm_v1_binary" if mode=="mc_hazard" else "internvl_severity"
                if rule in {"max_severity_first","global_consensus_first"} and "l12_consensus_first" in rules:
                    references[policy]=f"{name}__l12_consensus_first"
    if groups and m<=n+len(order):
        buys=proportional(m-n,[len(groups[s]) for s in SERIES])
        hash_order=[i for s,b in zip(SERIES,buys) for i in [j for j in order if j in groups[s]][:b]]
        h_order=[i for s,b in zip(SERIES,buys) for i in h_orders[s][:b]]
        for key,acq in (("quota_hash",hash_order),("quota_hnlo",h_order)):
            ledgers[key]=acquire(acq,n,m,read,peer=IVL)
        guided="stratified_source_quota_hnlo_acq_internvl_severity"
        control="quota_matched_hash_acq_internvl_severity"
        arms[guided]=(ties,"quota_hnlo","severity",{})
        arms[control]=(ties,"quota_hash","severity",{})
        references[guided]=control
    return ledgers,arms,references


def local_factorial(outcomes,seed,n,group,orders,caps,budgets,read,series,scores):
    order,ties,h_order=orders
    h_ties=hnlo_order(ties,scores,series)
    for b in budgets:
        m=n+b
        ledgers={"hnlo_only":acquire(order,n,m,read)}
        arms={}
        references={}
        if b==0:
            arms["hnlo_only"]=(h_ties,"hnlo_only","binary",{})
        for peer,label in ((IVL,"internvl_severity"),(MINI,"minicpm_v1_severity")):
            for pick,acq in (("random_acq",order),("hnlo_acq",h_order)):
                ledger_name=f"{label}__{pick}"
                ledgers[ledger_name]=acquire(acq,n,m,read,peer=peer)
                for tie,tie_order in (("hash_tie",ties),("hnlo_tie",h_ties)):
                    arm=f"{ledger_name}__{tie}"
                    arms[arm]=(tie_order,ledger_name,"severity",{})
                    if tie=="hnlo_tie":
                        references[arm]=f"{ledger_name}__hash_tie"
                    elif pick=="hnlo_acq":
                        references[arm]=f"{label}__random_acq__hash_tie"
        for _ in emit(outcomes,series,seed,group,caps,ledgers,arms,ties,references,gt_scope=scores.keys()):
            pass


def matched_cascades(outcomes, seed, eligible, order, ties, n, source_ledgers, read, caps):
    """Compare high-cap cascades to an output-independent allocation at their realized cost."""
    for mode in ("ivl_l12","ivl_hazard","mc_hazard"):
        if mode not in source_ledgers:
            continue
        ledger=source_ledgers[mode]
        if not (n+len(order)<ledger.used<ledger.cap):
            continue
        cap=ledger.used
        comparison=acquire(order,n,cap,read,mode="split")
        rule="max_severity_first" if mode=="mc_hazard" else "l12_consensus_first"
        ranks=(rank_review(ties,ledger,rule),rank_review(ties,comparison,"max_severity_first"))
        name=f"{mode}_configured_cap_{ledger.cap}"
        for k in caps:
            candidate=seal_queue(ranks[0],ledger,k)
            control=seal_queue(ranks[1],comparison,k)
            outcomes.add("matched_realized_calls",name,seed,eligible,ledger,candidate,ties[:k],set(control.selected),comparator_name=name+"__split_control")
            outcomes.add("matched_realized_calls",name+"__split_control",seed,eligible,comparison,control,
                         ties[:k],set(ties[:k]))


def stress(outcomes,seed,n,eligible,order,ties,read,cap,k):
    for percent in (5,20):
        count=math.ceil(len(eligible)*percent/100)
        masked=frozenset(seeded_order(order,seed,f"purchased-missing-{percent}")[:count])
        ledger=acquire(order,n,cap,read,peer=STRICT,masked=masked)
        arms={branch:(ties,"stress","binary",{"mandatory":branch=="mandatory_overload"})
              for branch in ("no_flag","mandatory_overload")}
        for _ in emit(outcomes,f"missing_{percent}pct",seed,eligible,[k],{"stress":ledger},arms,ties,
                      {"mandatory_overload":"no_flag"}):
            pass


def taxonomy(outcomes,eligible,labels,source_scores,alternatives,cohort_hash):
    events=outcomes.truth()
    fs,severe=events["false_safe"],events["severe_false_safe"]
    iv,mini,strict=labels[IVL],labels[MINI],labels[STRICT]
    v4=source_scores.get(SERIES[0],{})
    buckets={
        "both_peers_no_hazard":{i for i in eligible if iv[i]==NORMAL and mini[i]==NORMAL},
        "ivl_level01":{i for i in eligible if iv[i]=="Level01"},
        "ivl_level03":{i for i in eligible if iv[i]=="Level03"},
        "minicpm_c1_invalid":{i for i in eligible if strict[i]=="INVALID"},
        "v4_positive_hnlo_focal_normal":{i for i in eligible if i in v4 and v4[i].positive()},
    }
    result={}
    for name,ids in buckets.items():
        result[name]={"n":len(ids),"false_safe_n":len(ids&fs),"severe_n":len(ids&severe),
                      "gt_normal_n":len(ids-fs),
                      "queue_membership_n":{key:len(ids&selected) for key,selected in alternatives.items()},
                      "case_hashes":sorted(case_hash(i,cohort_hash) for i in ids)
                      if name=="v4_positive_hnlo_focal_normal" else []}
    result["displacements_vs_internvl_severity"]={}
    for key,selected in alternatives.items():
        reference=alternatives[key.split(":")[0]+":internvl_severity"]
        changed=selected^reference
        result["displacements_vs_internvl_severity"][key]={
            "severe":delta(severe,selected,reference),"all_false_safe":delta(fs,selected,reference),
            "gt_normal":delta(eligible-fs,selected,reference),
            "unchanged_reviewed_n":len(selected&reference),
            "changed_false_safe_cases":sorted(case_hash(i,cohort_hash) for i in changed&fs)}
    return result


def evaluate(config, metadata, focal, policy_labels, sources, scores, screening, provenance):
    """Run the declared cells and return aggregate evidence plus the GT-free queue."""
    n=len(focal)
    require(n==config["planned_n"] and metadata.keys()==focal.keys(),"wrong planned cohort")
    eligible={i for i,label in focal.items() if label==NORMAL}
    require(len(eligible)==config["eligible_n"],"wrong focal eligibility")
    caps=config["model_call_caps"]
    k_core=config["review_caps"]
    k_ref=config["reference_review_caps"]
    anchor=config["anchor"]
    outcomes=Outcomes(metadata)
    by_domain=defaultdict(set)
    by_image=defaultdict(list)
    for case,row in metadata.items():
        if case in eligible:
            by_domain[row["domain"]].add(case)
        by_image[row["image_sha256"]].append(case)
    representatives={seeded_order(group,0,"dedup-representative")[0] for group in by_image.values()}
    dedup_eligible=eligible&representatives
    guides,hnlo=source_orders(eligible,sources,scores) if scores else ({},{})
    expected={(r["seed"],r["model_call_cap"],r["review_cap"]):r["arms"] for r in screening["cells"]}
    parity=0
    cohort_hash=digest([[i,metadata[i]["split"],metadata[i]["image_sha256"],metadata[i]["true_level"],
                         metadata[i]["domain"]] for i in metadata])
    require(not screening.get("cohort_identity_sha256") or cohort_hash==screening["cohort_identity_sha256"],
            "screening cohort mismatch")
    def read(peer,case):
        return policy_labels[peer].get(case)

    case_scope=digest([[i,metadata[i]["split"],metadata[i]["image_sha256"]] for i in metadata])
    anchor_export, e4_inputs, full_cascade_analytic = None, {}, {}
    for seed in config["seeds"]:
        order=seeded_order(eligible,seed,"peer-acquisition")
        ties=seeded_order(eligible,seed,"review-ties")
        for m in caps:
            ledgers,arms,refs=global_arms(order,ties,n,m,read,guides,hnlo)
            k_values=[*k_core,*k_ref] if m in screening["model_call_caps"] else k_core
            for k,queues,ranks in emit(outcomes,"full_cohort",seed,eligible,k_values,ledgers,arms,ties,refs,
                                       by_domain if m==anchor["model_call_cap"] else None):
                parity+=inherited_check(expected,seed,m,k,queues,ranks,ledgers,arms,outcomes,n,eligible,ties)
                if seed==anchor["seed"] and m in (6748,8981):
                    for arm,(tie,ledger_name,rule,_) in arms.items():
                        if not arm.startswith("online_cascade") or len(ledgers[ledger_name].by_case)!=len(eligible):
                            continue
                        groups=defaultdict(set)
                        for case,value in ranks[arm][2].items():
                            groups[value].add(case)
                        ordered=[group for _,group in sorted(groups.items(),reverse=True)]
                        full_cascade_analytic.setdefault(f"M={m},K={k}",{})[arm]={
                            event:expected_capture(len(eligible),[(len(g),len(g&ids)) for g in ordered],
                                                   len(ids&eligible),len(eligible),min(k,len(eligible)))
                            for event,ids in outcomes.truth().items()}
                if seed==anchor["seed"] and m==anchor["model_call_cap"]:
                    if k==anchor["review_cap"]:
                        key="internvl_severity"
                        anchor_export=ct3_export(ranks[key],queues[key],ledgers[arms[key][1]],
                            cohort_hash=case_scope,provenance=provenance,rule=key,
                            source_by_case=sources,focal_labels=focal)
                    if k in (min(k_core),anchor["review_cap"]):
                        e4_inputs.update({f"K={k}:{arm}":set(q.selected) for arm,q in queues.items()})
            if m>n+len(eligible):
                matched_cascades(outcomes,seed,eligible,order,ties,n,ledgers,read,k_core)
        stress(outcomes,seed,n,eligible,order,ties,read,anchor["model_call_cap"],anchor["review_cap"])
        if len(representatives)<n:
            nd=len(representatives)
            dd_order=[i for i in order if i in dedup_eligible]
            dd_ties=[i for i in ties if i in dedup_eligible]
            dd=acquire(dd_order,nd,nd+len(dedup_eligible),read,peer=IVL)
            dd_caps=sorted({*k_core,*(k*nd//n for k in k_core)})
            for _ in emit(outcomes,"exact_sha_dedup",seed,dedup_eligible,dd_caps,{"dd":dd},
                          {"internvl_severity":(dd_ties,"dd","severity",{})},dd_ties,{}):
                pass
        for si,series in enumerate(SERIES if guides else ()):
            group=guides[series]
            local_orders=([i for i in order if i in group],[i for i in ties if i in group],hnlo[series])
            budgets=sorted({proportional(min(m-n,len(eligible)),[len(guides[s]) for s in SERIES])[si]
                            for m in caps})
            local_factorial(outcomes,seed,config["series"][series]["planned_n"],group,local_orders,
                            config["source_review_caps"][series],budgets,read,series,scores[series])
    require(parity==len(expected)*len(INHERITED),"incomplete screening parity")
    require(anchor_export is not None,"missing anchored queue")
    evidence={"schema":config["schema"],"result_status":config["result_status"],
              "upstream_result_status":config["upstream_result_status"],"decisions":config["decisions"],
              "new_inference":0,"images_opened":0,"test_accessed":False,"provenance":provenance,
              "planned_n":n,"eligible_n":len(eligible),"cohort_identity_sha256":cohort_hash,
              "endpoint_support":{name:len(ids&eligible) for name,ids in outcomes.truth().items()},
              "screening_parity":{"exact_arm_cells":parity,"seed_budget_cells":len(expected)},
              "e1_e2_e3":outcomes.report(),"analytical":analytical(outcomes,eligible,policy_labels,config),
              "analytical_full_coverage_cascades":full_cascade_analytic,
              "e3_dedup":{"duplicate_groups":sum(len(g)>1 for g in by_image.values()),
                          "cross_series_pairs":sum(len(g)==2 and len({sources.get(i) for i in g})>1
                                                   for g in by_image.values()),
                          "planned_n":len(representatives),"eligible_n":len(dedup_eligible)},
              "e4":taxonomy(outcomes,eligible,policy_labels,scores,e4_inputs,case_scope),
              "e5":{"seeds":config["seeds"],"queue_export_sha256":anchor_export["export_sha256"],
                    "analytical_model":"Independent uniform acquisition and review order on fixed TRAIN.",
                    "reference_default":"Hash review queue. Named comparisons hold their declared ledger or actual cost."}}
    return evidence,anchor_export


def validate_raw_decision(trace, decision, probe, claimed, gate, label):
    """Recompute HNLO at the exact witnessed decision step from native reductions."""
    from safeshift.fulltrain import qwen_semantics as p21

    candidates, prefix, step = gate["candidate_ids"], gate["prefix_ids"], gate["step"]
    require(decision["token_ids"] == trace["candidate_token_ids"] == probe["candidate_token_ids"] == candidates
            and decision["step"] == step == len(prefix) and decision["prefix_ids"] == prefix
            and trace["forced_assistant_prefix_ids"] == [], "raw decision coordinates")
    parsed=p21.parse_classification(trace["decoded_text"])
    require(parsed.success and not parsed.format_wrapper_detected and parsed.value.safety_level == label
            and decision["generated_label"] == label and not decision["format_wrapper_detected"]
            and decision["parser_version"] == p21.PARSER_VERSION,"raw strict P2.1 parity")
    eos=trace["generation_config"]["eos_token_id"]
    ids=trace["continuation_ids"]
    trimmed=ids[:-1] if ids[-1] in eos else ids
    token=candidates[(*HAZARD_LEVELS,NORMAL).index(label)]
    require(decision["eos_token_ids"]==eos and trimmed==decision["response_ids"]==
            prefix+[token]+decision["suffix_ids"],"raw continuation alignment")
    for name,candidate in zip((*HAZARD_LEVELS,NORMAL),candidates,strict=True):
        text=trace["decoded_text"].replace('"'+label+'"','"'+name+'"')
        require({"text":text,"token_ids":candidates,"prefix_ids":prefix,"step":step,
                 "suffix_ids":decision["suffix_ids"],"response_ids":prefix+[candidate]+decision["suffix_ids"],
                 "parser_version":p21.PARSER_VERSION,"format_wrapper_detected":False,"generated_label":name}
                in probe["checks"],"saved tokenizer probe does not witness decision")
    details=p21.score_decision(trace,decision)
    row=trace["steps"][step]
    require(row["raw"]==row["processed"] and row["raw"]["argmax_id"]==row["generated_token"]==token,
            "decision raw/processed/global argmax parity")
    require(details["four_label_probability_mass"]>=gate["mass_min"],"raw four-label mass below gate")
    z=details["raw_label_logits"]
    winner=z[candidates.index(token)]
    require(winner>max(value for j,value in enumerate(z) if candidates[j]!=token),"raw decision argmax tie")
    mx=max(z[:3])
    obtained=mx+math.log(math.fsum(math.exp(x-mx) for x in z[:3]))-z[3]
    require(all(math.isfinite(v) and abs(obtained-v)<=gate["abs_tolerance"] for v in claimed),
            "raw HNLO numeric parity")
    return {"score":obtained,"mass":details["four_label_probability_mass"],"logits":z}


def verified_series_scores(release, independent, sol, config):
    """Admit every score only when both pinned audits cover the exact composite release."""
    gate=config["raw_gate"]
    require(independent["provenance"]["audited_artifacts"]["sol_hnlo_audit_json"]["sha256"]==
            config["sol_raw_audit"]["sha256"] and sol["release_manifest_expected_sha256"]==
            config["composite_manifest_sha256"] and sol["status"]=="PASS" and
            independent["verdict"]["sol_raw_hnlo_verifier_audit"]=="PASS_INDEPENDENTLY_VERIFIED" and
            independent["verdict"]["sol_vs_neon_empirical_parity"]=="EXACT_PARITY_PASS",
            "cross-audit receipt trust mismatch")
    stats=independent["independent_raw_qwen3_audit"]["independent_full_raw_verification"]
    sources,scores={}, {series:{} for series in SERIES}
    admitted={}
    for series in SERIES:
        expected=config["series"][series]
        n,e=expected["planned_n"],expected["eligible_n"]
        audit=stats[series]
        prefix=sol["series"][series]
        require(audit["success_n"]==n and audit["eligible_n"]==e and
                all(audit[k]==n for k in ("step7_bare_prefix_match_n","candidate_ids_match_n",
                       "raw_equals_processed_at_step7_n","global_vocab_argmax_matches_generated_n",
                       "z_label_is_strict_max_among_4_n")) and audit["nonfinite_total"]==0 and
                gate["mass_min"]<=audit["min_four_label_prob_mass"]<=1+gate["abs_tolerance"] and
                all(0<=audit[k]<=gate["abs_tolerance"] for k in
                    ("max_abs_diff_csv","max_abs_diff_result","max_abs_diff_composite")) and
                prefix["candidate_token_ids"]==gate["candidate_ids"] and
                prefix["raw_and_processed_nonfinite_total_on_checked_steps"]==0 and
                prefix["prefix_step_distribution"]==[{"decision_step":gate["step"],"prefix_ids":gate["prefix_ids"],
                    "markdown_fenced":False,"success_n":n,"eligible_n":e}] and
                all(prefix["gate_counts"][name]=={"success_n":n,"eligible_n":e} for name in
                    ("ALL_VALID_STRICT_P21","BARE_PREFIX_STEP7_ONLY")),"within-series raw gate receipt")
        admitted[series]={"success_n":n,"eligible_n":e,"min_four_label_prob_mass":audit["min_four_label_prob_mass"],
                          "max_abs_diff":max(audit[k] for k in
                               ("max_abs_diff_csv","max_abs_diff_result","max_abs_diff_composite")),
                          "bare_prefix_sensitivity_parity":True}
    for row in release["samples"]:
        case=row["sample_id"]
        series=release["sources"][row["source_id"]]["kind"]
        require(case not in sources and row["status"]=="SUCCESS" and row["split"]=="TRAIN",
                "invalid score cohort identity")
        sources[case]=series
        scores[series][case]=SeriesScore(series,row["hnlo_score"])
    for series in SERIES:
        require(len(scores[series])==admitted[series]["success_n"] and sum(
            row["generated_label"]==NORMAL and row["sample_id"] in scores[series] for row in release["samples"])
            ==admitted[series]["eligible_n"],"raw audit cohort mismatch")
    return sources,scores,admitted
