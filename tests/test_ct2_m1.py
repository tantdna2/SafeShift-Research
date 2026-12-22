"""Synthetic CT2-M1 tests without research labels, images or model calls."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safeshift.evaluation.ct2_m1 import (
    IVL, MINI, STRICT, SERIES, UNQUERIED, SeriesScore, acquire, append_review_event,
    ct3_export, expected_capture, hnlo_order, hypergeom, mandatory_curve,
    proportional, rank_review, seal_queue, validate_raw_decision,
)
from safeshift.evaluation.qwen_composite import digest
from scripts import evaluate_ct2_m1 as cli


ORDER=tuple("abcdefgh")
IVL_LABELS=dict(zip(ORDER,("Level01","Level02","Level04","Level03","Level02","Level04","Level01","Level04")))
MINI_LABELS=dict(zip(ORDER,("Level04","Level03","Level04","INVALID","Level04","Level04","Level04","Level04")))


def view(peer,case):
    return (IVL_LABELS if peer==IVL else MINI_LABELS)[case]


class PurchaseTests(unittest.TestCase):
    def test_online_exact_debits_and_causal_reads(self):
        reads=[]
        def observed(peer,case):
            reads.append((peer,case))
            return view(peer,case)

        plan=acquire(ORDER,8,13,observed,mode="ivl_l12")
        self.assertEqual(reads,[(IVL,"a"),(MINI,"a"),(IVL,"b"),(MINI,"b"),(IVL,"c")])
        self.assertEqual(plan.used,13)
        self.assertEqual([o.phase for o in plan.entries],["STAGE1","STAGE2","STAGE1","STAGE2","STAGE1"])
        capped=acquire(ORDER,8,11,view,mode="ivl_l12")
        self.assertEqual(capped.by_case["b"][-1].peer,IVL)
        above=acquire(ORDER,8,24,view,mode="ivl_l12")
        self.assertEqual(above.used,20)
        self.assertEqual(above.cap,24)

    def test_unpurchased_value_mutation_and_truth_erasure(self):
        def hidden(peer,case):
            return "Level01" if (peer,case) in {(MINI,"c"),(IVL,"h")} else view(peer,case)
        def execute(provider):
            plan=acquire(ORDER,8,13,provider,mode="ivl_l12")
            queue=seal_queue(rank_review(ORDER,plan,"l12_consensus_first"),plan,2)
            return plan.sha256,queue.sha256
        self.assertEqual(execute(view),execute(hidden))

        args=fixture()
        baseline, anchored=cli.evaluate(*args)
        altered=list(args)
        altered[1]={case:{**row,"true_level":"Level04" if row["true_level"]=="Level01" else "Level01"}
                    for case,row in args[1].items()}
        changed,again=cli.evaluate(*altered)
        old=baseline["e1_e2_e3"]["full_cohort"]["M=16,K=2"]["online_cascade_ivl_l12_to_mc__l12_consensus_first"]
        new=changed["e1_e2_e3"]["full_cohort"]["M=16,K=2"]["online_cascade_ivl_l12_to_mc__l12_consensus_first"]
        self.assertEqual([(x["ledger_sha256"],x["queue_sha256"]) for x in old["seeds"]],
                         [(x["ledger_sha256"],x["queue_sha256"]) for x in new["seeds"]])
        self.assertEqual(anchored,again)
        self.assertNotEqual(baseline["endpoint_support"],changed["endpoint_support"])
        # The purchase and review interfaces above receive no metadata or truth.

    def test_ranking_ablation_shares_ledger(self):
        ledger=acquire(ORDER,8,24,view,mode="ivl_l12")
        c=seal_queue(rank_review(ORDER,ledger,"l12_consensus_first"),ledger,1)
        s=seal_queue(rank_review(ORDER,ledger,"max_severity_first"),ledger,1)
        self.assertEqual(c.selected,("b",))
        self.assertEqual(s.selected,("a",))
        self.assertNotEqual(c.sha256,s.sha256)

    def test_odd_split_and_second_peer(self):
        ledger=acquire(ORDER,8,13,view,mode="split")
        self.assertEqual(ledger.costs()[IVL],3)
        self.assertEqual(ledger.costs()[MINI],2)
        dual=acquire(ORDER,8,19,view,mode="split")
        self.assertEqual([o.peer for o in dual.by_case["a"]],[IVL,MINI])
        self.assertEqual(dual.used,19)

    def test_abstention_mandatory_capacity_and_missing_charge(self):
        plan=acquire(ORDER,8,13,view,peer=STRICT,masked=frozenset({"b"}))
        no_flag=seal_queue(rank_review(ORDER,plan,"binary"),plan,2)
        must=rank_review(ORDER,plan,"binary",mandatory=True)
        saturated=seal_queue(must,plan,2)
        overloaded=seal_queue(must,plan,1)
        self.assertEqual({o.case:o.state for o in plan.entries},
                         {"a":"PEER_NORMAL","b":"PURCHASED_OUTPUT_MISSING","c":"PEER_NORMAL",
                          "d":"PEER_INVALID","e":"PEER_NORMAL"})
        self.assertNotIn("h",plan.by_case)
        self.assertEqual(plan.used,13)
        self.assertEqual(no_flag.mandatory_n,0)
        self.assertEqual(saturated.workload()["capacity_status"],"WITHIN_CAPACITY")
        self.assertEqual(saturated.workload()["ranked_slots_n"],0)
        self.assertEqual(overloaded.workload()["capacity_status"],"OVERLOAD")
        self.assertEqual(overloaded.workload()["mandatory_backlog_n"],1)


class HNLOTests(unittest.TestCase):
    def test_closed_non_pooling_and_largest_remainder(self):
        a,b=SeriesScore(SERIES[0],1),SeriesScore(SERIES[1],0)
        for operation in (lambda:a<b,lambda:a>=b,lambda:a==b,lambda:a-b,lambda:sorted([a,b]),lambda:sum([a,b]),lambda:a/2,
                          lambda:hnlo_order(("a","b"),{"a":a,"b":b},SERIES[0])):
            with self.subTest(operation=operation),self.assertRaisesRegex(ValueError,"series|pooling|normalization"):
                operation()
        self.assertEqual(a-SeriesScore(SERIES[0],0),1)
        self.assertEqual(proportional(1128,[2455,154]),[1061,67])
        self.assertEqual(proportional(1,[2,2]),[1,0])

    def test_factorial_separates_acquisition_from_tie(self):
        scores={i:SeriesScore(SERIES[0],j) for j,i in enumerate(ORDER)}
        score_order=hnlo_order(ORDER,scores,SERIES[0])
        self.assertEqual(score_order,list(reversed(ORDER)))
        rank_pairs={}
        for acquisition,order in (("random_acq",ORDER),("hnlo_acq",score_order)):
            ledger=acquire(order,8,10,view,peer=IVL)
            for tie,kwargs in (("hash_tie",{}),("hnlo_tie",{"scores":scores,"series":SERIES[0]})):
                q=seal_queue(rank_review(ORDER,ledger,"severity",**kwargs),ledger,1)
                rank_pairs[acquisition,tie]=(ledger.sha256,q.selected)
        self.assertEqual(rank_pairs["random_acq","hash_tie"][0],rank_pairs["random_acq","hnlo_tie"][0])
        self.assertNotEqual(rank_pairs["random_acq","hash_tie"][0],rank_pairs["hnlo_acq","hash_tie"][0])
        # Missing HNLO is ordered by the predeclared hash fallback.
        self.assertEqual(hnlo_order(ORDER,{"h":scores["h"]},SERIES[0]),["h",*ORDER[:-1]])

    def test_raw_mass_step_nonfinite_and_numeric_gate(self):
        prefix=[4913,82,38618,8274,3252,4449,15]
        tokens=[16,17,18,19]
        z=[0.0,0.1,0.2,0.3]
        lse=math_logsum(z)
        ids=prefix+[19,9207,151645]
        gate={"candidate_ids":tokens,"prefix_ids":prefix,"step":7,"mass_min":0.999999,"abs_tolerance":1e-12}
        def mapping(i):
            label=f"Level0{i+1}"
            return {"token_ids":tokens,"prefix_ids":prefix,"step":7,"suffix_ids":[9207],
                    "response_ids":prefix+[tokens[i],9207],"generated_label":label,
                    "format_wrapper_detected":False,"parser_version":"p21-strict-classification-v1"}
        decision={**mapping(3),"eos_token_ids":[151645]}
        probe={"candidate_token_ids":tokens,"checks":[
            {"text":json.dumps({"safety_level":mapping(i)["generated_label"]},separators=(",",":")),**mapping(i)}
            for i in range(4)]}
        trace={"candidate_token_ids":tokens,"forced_assistant_prefix_ids":[],"generation_config":{"eos_token_id":[151645]},
               "decoded_text":probe["checks"][3]["text"],"continuation_ids":ids,"steps":[]}
        for i,token in enumerate(ids):
            side={"nonfinite":{"nan":0,"positive_inf":0,"negative_inf":0},"argmax_id":token,
                  "argmax_value":z[3],"generated_value":z[3],"logsumexp":lse,
                  "candidate_values":dict(zip(map(str,tokens),z))}
            trace["steps"].append({"step":i,"generated_token":token,"raw":side,"processed":deepcopy(side)})
        claimed=math_logsum(z[:3])-z[3]
        self.assertGreater(validate_raw_decision(trace,decision,probe,[claimed],gate,"Level04")["score"],0)
        shifted={**decision,"step":8}
        with self.assertRaisesRegex(ValueError,"coordinates"):
            validate_raw_decision(trace,shifted,probe,[claimed],gate,"Level04")
        with self.assertRaisesRegex(ValueError,"numeric"):
            validate_raw_decision(trace,decision,probe,[0.0],gate,"Level04")
        bad=deepcopy(trace)
        for side in ("raw","processed"):
            bad["steps"][7][side]["logsumexp"]+=0.1
        with self.assertRaisesRegex(ValueError,"mass"):
            validate_raw_decision(bad,decision,probe,[claimed],gate,"Level04")
        bad=deepcopy(trace)
        bad["steps"][7]["raw"]["nonfinite"]["nan"]=1
        with self.assertRaisesRegex(ValueError,"RAW_NAN"):
            validate_raw_decision(bad,decision,probe,[claimed],gate,"Level04")


def math_logsum(values):
    from math import exp, log
    return log(sum(exp(value) for value in values))


class AnalyticalAndExportTests(unittest.TestCase):
    def test_exact_expectation_and_overload_boundaries(self):
        self.assertEqual(dict(hypergeom(4,2,2)),{0:1/6,1:4/6,2:1/6})
        self.assertAlmostEqual(expected_capture(4,[(2,1)],2,4,3),1.5)
        curve=mandatory_curve(4,{"a","b"},{"c"},4,1,{"severe":{"c"}})
        self.assertEqual(curve["p_overload"],1)
        self.assertEqual(curve["expected_mandatory_backlog_n"],1)
        self.assertEqual(curve["expected_ranked_slots_n"],0)

    def test_ct3_schema_and_chain_integrity(self):
        plan=acquire(ORDER,8,12,view,peer=STRICT)
        rank=rank_review(ORDER,plan,"binary",mandatory=True)
        queue=seal_queue(rank,plan,8)
        export=ct3_export(rank,queue,plan,cohort_hash=digest("fixture"),provenance={},
                          rule="test",source_by_case={},focal_labels=dict.fromkeys(ORDER,"Level04"))
        as_text=json.dumps(export)
        self.assertNotIn("true_level",as_text)
        self.assertNotIn("ground_truth",as_text)
        self.assertEqual(export["queue_items"][0]["peers"][MINI]["state"],"PEER_INVALID")
        self.assertEqual(export["queue_items"][0]["peers"][IVL]["state"],UNQUERIED)
        self.assertIn("PEER_NORMAL",as_text)
        payload={"audit_case_id":export["queue_items"][0]["audit_case_id"],"reviewer_code":"fixture",
                 "timestamp_utc":"2026-12-06T00:00:00Z","policy_or_rubric_version":"v1",
                 "evidence_snapshot_sha256":digest("synthetic"),"reviewer_decision":"INSUFFICIENT_EVIDENCE",
                 "reason_code":"FIXTURE"}
        first=append_review_event(export,[],payload)
        second=append_review_event(export,[first],payload)
        self.assertEqual(second["prev_event_sha256"],first["event_sha256"])
        with self.assertRaisesRegex(ValueError,"integrity_halt"):
            append_review_event(export,[{**first,"reason_code":"TAMPER"}],payload)
        with self.assertRaisesRegex(ValueError,"integrity_halt"):
            append_review_event({**export,"policy":"TAMPER"},[],payload)


def fixture():
    config={"schema":"SYNTHETIC_ONLY","planned_n":8,"eligible_n":8,"result_status":"SYNTHETIC_ONLY",
            "upstream_result_status":"SYNTHETIC_ONLY","model_call_caps":[8,10,16,20],"review_caps":[1,2],
            "reference_review_caps":[3],"anchor":{"model_call_cap":16,"review_cap":2,"seed":0},
            "seeds":[0,1],"source_review_caps":dict.fromkeys(SERIES,[1,2]),
            "series":dict.fromkeys(SERIES,{"planned_n":4,"eligible_n":4}),"decisions":{}}
    metadata={i:{"true_level":"Level01" if i in "bd" else "Level04","split":"TRAIN",
                 "domain":"fixture","image_sha256":digest(i)} for i in ORDER}
    sources={case:SERIES[case in "efgh"] for case in ORDER}
    scores={s:{case:SeriesScore(s,j) for j,case in enumerate(ORDER) if sources[case]==s} for s in SERIES}
    return (config,metadata,dict.fromkeys(ORDER,"Level04"),{IVL:IVL_LABELS,MINI:MINI_LABELS,STRICT:MINI_LABELS},
            sources,scores,{"cells":[],"model_call_caps":[]},{"synthetic":True})


class CLITests(unittest.TestCase):
    def test_synthetic_pipeline_and_overwrite_refusal(self):
        repo=Path(__file__).resolve().parents[1]
        storage=repo/"data/processed"
        storage.mkdir(exist_ok=True,parents=True)
        with TemporaryDirectory(dir=storage,prefix="ct2-m1-test-") as tmp:
            where=Path(tmp)/"out"
            args=["--input-dir","fixture","--screening-v1","fixture","--qwen3-release-dir","fixture",
                  "--output-dir",where.relative_to(repo).as_posix()]
            with patch.object(cli,"load_dataset",return_value=(fixture(),0.0)) as loader, \
                 redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(args),0)
                first=(where/"evaluation.json").read_bytes()
                q=json.loads((where/"ct3_anchor_queue_summary.json").read_bytes())
                self.assertEqual(q["schema"],"safeshift-ct3-review-queue-v1")
                self.assertEqual(json.loads(first)["result_status"],"SYNTHETIC_ONLY")
                self.assertEqual(cli.main(args),2)
                self.assertEqual((where/"evaluation.json").read_bytes(),first)
                loader.assert_called_once()


if __name__=="__main__":
    unittest.main()
