#!/usr/bin/env python3
"""Question and sequence sets of the Dynamics-Aware Rotation round (docs/2026-12-21/START_HERE.md, section 3.1).
CPU only; no model is run. Correctness of any run is never read: only traces*.jsonl (no grading fields) are opened,
and the rows of the 48 reserved confirmation prompts are dropped while the files are parsed.

Never used = not in any group of the earlier rounds for either model (the groups of scripts/mx_sets.py, the three
sets of configs/mx_v/sets.json with the ids it skipped, and the P1(b) filler questions of both models), and its
normalized question text equal to no question of those groups, of MATH-500 or of AIME-120.

Order = ascending hex digest of sha256("dar-20261221-{model}-{pool_idx}"), model = m1 or m2.

M1  development   the 32 development sequences of configs/v_rounding/freeze.json: construction = the 4 self-test
                  rows + the first 12 of the other 28 in hash order; selection = the other 16
    blind_test    the first 24 never-used questions in hash order whose BF16 pool trace has >= 2,048 output tokens
    free_generation_dev   the first 32 of the remaining never-used questions in hash order (any trace length)
M2  own pool traces (runs/round2/pool/m2_bf16). Never-used questions are split into a long stratum (BF16 trace
    > 8,192 output tokens) and a short one, each in hash order. Every set wants half of its questions from each.
    Long stratum, in this order: free_generation_dev 16, construction 8, selection 8, blind_test 12 (as far as it
    reaches). Short stratum: free_generation_dev takes the first questions in hash order up to its size, except that
    a question with >= 2,048 output tokens is passed over once taking it would leave fewer such questions than
    construction, selection and blind_test still need; then construction, selection, blind_test take, in this order,
    the remaining questions with >= 2,048 output tokens in hash order. A set still short is filled from long
    questions left over (construction, selection, blind_test, free_generation_dev).
    attribution8 = the first 8 construction + selection sequences in hash order that reach 8,192 tokens.

Sequence = prompt token ids (the stored prompt string, tokenized as scripts/rq_common.py run_generation does, length
checked against n_prompt_tokens) + output token ids as stored in the trace, cut at 8,192 tokens.

Writes configs/dar/sets.json and data/dar/*.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mx_sets import normalize  # noqa: E402

TAG = "dar-20261221"
LENGTH, MIN_OUTPUT, LONG = 8192, 2048, 8192
POOL = "data/calib_pool_seed0_512.jsonl"
TRACES = {"m1": "runs/e3/m1_pool_bf16", "m2": "runs/round2/pool/m2_bf16"}
TEACHER_FORCED = ("construction", "selection", "blind_test")
FREE = "free_generation_dev"
M2_SIZES = {"construction": 16, "selection": 16, "blind_test": 24, FREE: 32}
M1_SIZES = {"blind_test": 24, FREE: 32}


def digest(model: str, idx: int) -> str:
    return hashlib.sha256(f"{TAG}-{model}-{idx}".encode()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_traces(exp_root: Path, directory: str, skip: set[int]) -> dict[int, dict]:
    """traces*.jsonl of a pool run (no grading fields in these files). Rows of `skip` are not kept."""
    rows = {}
    for path in sorted((exp_root / directory).glob("traces*.jsonl")):
        for line in open(path):
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["idx"]) in skip:
                continue
            assert len(row["output_ids"]) == row["n_tokens"]
            rows[int(row["idx"])] = {key: row[key] for key in ("unique_id", "problem", "prompt", "n_prompt_tokens", "n_tokens", "output_ids")}
    return rows


def earlier_groups(exp_root: Path) -> dict[str, list[int]]:
    """Every group of pool questions used before. The first block repeats scripts/mx_sets.py and is checked against
    the groups it recorded in configs/mx_v/sets.json."""
    freeze = json.loads((exp_root / "configs/v_rounding/freeze.json").read_text())
    groups = {f"v_rounding/{name}": [int(i) for i in spec["pool_idx"]] for name, spec in freeze["sets"].items()}
    for model in ("m1", "m2"):
        inputs = json.loads((exp_root / f"data/round2/{model}_inputs.json").read_text())
        groups[f"round2/{model}_p1a"] = [int(i) for i in inputs["p1a_pool_idx"]]
        groups[f"round2/{model}_p1b"] = [int(i) for i in inputs["p1b_targets"]]
    for name in ("m1_c1_tokens_n32_l8192", "m1_c2_tokens_n32_l8192"):
        groups[f"calibration/{name}"] = [int(i) for i in json.loads((exp_root / f"data/{name}.manifest.json").read_text())["problems"]]
    groups["round2/capped_pool"] = [int(json.loads(line)["idx"]) for line in open(exp_root / "data/round2_m1_pool_capped.jsonl")]
    round4 = json.loads((exp_root / "configs/round4/freeze.json").read_text())
    groups["round4/reserved"] = [int(i) for i in round4["reserved_confirmation"]["pool_idx"]]
    groups["round4/selection"] = [int(i) for i in round4["selection"]["primary"]["pool_idx"]]
    mx = json.loads((exp_root / "configs/mx_v/sets.json").read_text())
    recorded = {name: sorted(int(i) for i in ids) for name, ids in mx["excluded_groups"].items()}
    assert recorded == {name: sorted(ids) for name, ids in groups.items()}, "groups differ from configs/mx_v/sets.json"
    for name, spec in mx["sets"].items():
        groups[f"mx_v/{name}"] = [int(i) for i in spec["ids"]]
        if spec.get("skipped_for_prefix_rule"):
            groups[f"mx_v/{name}_skipped_for_prefix_rule"] = [int(row["pool_idx"]) for row in spec["skipped_for_prefix_rule"]]
    for model in ("m1", "m2"):   # questions whose prompt and BF16 trace were the earlier turns of the P1(b) sequences
        rows = [json.loads(line) for line in open(exp_root / f"data/round2/{model}_p1b.jsonl") if line.strip()]
        assert sorted({int(row["pool_idx"]) for row in rows}) == sorted(groups[f"round2/{model}_p1b"])
        groups[f"round2/{model}_p1b_fillers"] = sorted({int(i) for row in rows for i in row["fillers"]})
        rows = [json.loads(line)["pool_idx"] for line in open(exp_root / f"data/round2/{model}_p1a.jsonl") if line.strip()]
        assert sorted(int(i) for i in rows) == sorted(groups[f"round2/{model}_p1a"])
    return groups


def allocate_m2(long: list[int], short: list[int], n_tokens: dict[int, int]) -> tuple[dict[str, list[int]], dict]:
    """The stratified split described in the module docstring. `long` and `short` are in hash order."""
    half = {name: size // 2 for name, size in M2_SIZES.items()}
    sets, queue = {}, list(long)
    for name in (FREE, *TEACHER_FORCED):
        sets[name], queue = queue[:half[name]], queue[half[name]:]
    from_long = {name: len(ids) for name, ids in sets.items()}
    need = {name: M2_SIZES[name] - len(sets[name]) for name in M2_SIZES}
    usable = [idx for idx in short if n_tokens[idx] >= MIN_OUTPUT]
    slack = len(usable) - sum(need[name] for name in TEACHER_FORCED)
    taken, passed_over = [], []
    for idx in short:
        if len(taken) == need[FREE]:
            break
        if n_tokens[idx] >= MIN_OUTPUT:
            if slack <= 0:
                passed_over.append(idx)
                continue
            slack -= 1
        taken.append(idx)
    sets[FREE] = sets[FREE] + taken
    rest = [idx for idx in usable if idx not in set(taken)]
    for name in TEACHER_FORCED:
        sets[name], rest = sets[name] + rest[:need[name]], rest[need[name]:]
    for name in (*TEACHER_FORCED, FREE):
        gap = M2_SIZES[name] - len(sets[name])
        sets[name], queue = sets[name] + queue[:gap], queue[gap:]
    return sets, {"from_long_stratum_first_pass": from_long, "passed_over_for_priority": passed_over,
                  "long_left_over": len(queue), "short_usable_left_over": len(rest)}


def length_stats(values: list[int]) -> dict | None:
    if not values:
        return None
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="configs/dar/sets.json")
    parser.add_argument("--data", default="data/dar")
    parser.add_argument("--keep-fillers", action="store_true",
                        help="do not exclude the P1(b) filler questions (default: they are excluded for both models)")
    cli = parser.parse_args()
    exp_root = HERE.parent
    import torch
    import rq_common as rq
    from transformers import AutoTokenizer

    pool = {int(row["idx"]): row for row in map(json.loads, open(exp_root / POOL))}
    freeze = json.loads((exp_root / "configs/v_rounding/freeze.json").read_text())
    development = freeze["sets"]["development"]
    groups = earlier_groups(exp_root)
    reserved = set(groups["v_rounding/reserved_confirmation"]) | set(groups["round4/reserved"])
    assert len(reserved) == 48
    fillers = [name for name in groups if name.endswith("_fillers")]
    applied = {name: ids for name, ids in groups.items() if not (cli.keep_fillers and name in fillers)}
    used = set().union(*applied.values())
    math500 = {normalize(row["problem"]) for row in rq.load_math500()}
    aime = {normalize(json.loads(line)["problem"]) for line in open(exp_root / "data/aime120.jsonl") if line.strip()}
    used_text = {normalize(pool[idx]["problem"]) for idx in used}
    by_text = {}
    for idx in sorted(pool):
        by_text.setdefault(normalize(pool[idx]["problem"]), []).append(idx)

    def never_used(excluded: set[int]) -> tuple[list[int], list[int]]:
        texts = {normalize(pool[idx]["problem"]) for idx in excluded}
        fresh, text_hits = [], []
        for idx in sorted(pool):
            if idx in excluded:
                continue
            text = normalize(pool[idx]["problem"])
            if text in math500 or text in aime or text in texts or by_text[text][0] != idx:
                text_hits.append(idx)
            else:
                fresh.append(idx)
        return fresh, text_hits

    fresh, skipped_text = never_used(used)
    other_rule = never_used(set().union(*(ids for name, ids in groups.items() if cli.keep_fillers or name not in fillers)))[0]

    data_dir = exp_root / cli.data
    data_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "written": time.strftime("%F %T"), "date": "2026-12-21", "command": " ".join(sys.argv),
        "instructions": "docs/2026-12-21/START_HERE.md, section 3.1",
        "hash_rule": f"sha256 of the string '{TAG}-{{model}}-{{pool_idx}}' (model = m1 or m2), ascending by hex digest",
        "pool": f"{POOL} (512 MATH train problems, seed 0; the same pool for both models)",
        "sequence_rule": f"prompt token ids + output token ids as stored in the BF16 pool trace, cut at {LENGTH} tokens; measure_start = prompt tokens; "
                         "the prompt string of the trace is tokenized with add_special_tokens=False as at generation and its length is checked against n_prompt_tokens",
        "text_sha256": "sha256 of the UTF-8 problem string as stored in the pool file",
        "min_output_tokens_teacher_forced": MIN_OUTPUT, "long_stratum": f"BF16 trace with more than {LONG} output tokens",
        "correctness": "not read: only traces*.jsonl (no grading fields) are opened",
        "exclusion": {
            "rule": "a pool question is never used if its index is in no group below and its normalized text (lower case, letters and digits only) equals "
                    "no question of those groups, of MATH-500 or of AIME-120, nor an earlier pool question; the same exclusion for both models",
            "groups": {name: {"count": len(ids), "applied": name in applied, "pool_idx": sorted(ids)} for name, ids in groups.items()},
            "p1b_fillers": "questions whose prompt and BF16 trace were concatenated as earlier turns before the P1(b) targets (context only, nothing was measured on them); "
                           + ("kept as never used in this run (--keep-fillers)" if cli.keep_fillers else "excluded here for both models; the earlier rounds did not count them as used"),
            "excluded_pool_questions": len(used), "excluded_for_text": skipped_text, "excluded_for_text_count": len(skipped_text),
            "benchmark_texts": {"math500": len(math500), "aime120": len(aime)},
            "never_used": len(fresh), "never_used_under_the_other_filler_rule": len(other_rule),
            "reserved_confirmation": {"count": len(reserved), "pool_idx": sorted(reserved), "status": "sealed; their trace rows are dropped while parsing"}},
        "models": {}, "shortfall": {}, "files": {},
    }

    def write_rows(name: str, rows: list[dict]) -> None:
        path = data_dir / name
        with open(path, "w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        out["files"][f"{cli.data}/{name}"] = {"rows": len(rows), "sha256": sha256_file(path)}

    def describe(model: str, name: str, ids: list[int], traces: dict, labels: list[str], rows: list[dict] | None, extra: dict | None = None) -> dict:
        lengths = [traces[idx]["n_tokens"] for idx in ids]
        spec = {"count": len(ids), "pool_idx": ids, "ids": labels, "unique_id": [pool[idx]["unique_id"] for idx in ids],
                "text_sha256": [sha256_text(pool[idx]["problem"]) for idx in ids],
                "hash": [digest(model, idx) for idx in ids], "bf16_trace_output_tokens": lengths,
                "output_tokens": length_stats(lengths), "traces_longer_than_8192": sum(length > LONG for length in lengths),
                "traces_with_at_least_2048": sum(length >= MIN_OUTPUT for length in lengths)}
        if rows is not None:
            spec["sequence_tokens"] = [len(row["ids"]) for row in rows]
            spec["sequence_length"] = length_stats(spec["sequence_tokens"])
            spec["sequences_reaching_8192"] = sum(len(row["ids"]) == LENGTH for row in rows)
            spec["file"] = f"{cli.data}/{model}_{name}.jsonl"
        return spec | (extra or {})

    def free_rows(ids: list[int]) -> list[dict]:
        return [dict(pool[idx]) for idx in ids]   # the pool file's own rows: idx, unique_id, problem, answer, subject, level

    tokenizers, all_sets = {}, {}
    for model in ("m1", "m2"):
        tokenizer = tokenizers[model] = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[model]["id"]))
        traces = load_traces(exp_root, TRACES[model], reserved)
        assert set(traces) == set(pool) - reserved
        assert all(traces[idx]["unique_id"] == pool[idx]["unique_id"] and traces[idx]["problem"] == pool[idx]["problem"] for idx in traces)
        order = sorted(fresh, key=lambda idx: digest(model, idx))

        def sequence(idx: int, label: str) -> dict:
            trace = traces[idx]
            head = tokenizer(trace["prompt"], add_special_tokens=False)["input_ids"]
            assert len(head) == trace["n_prompt_tokens"], (model, idx)
            ids = [int(token) for token in (head + trace["output_ids"])[:LENGTH]]
            return {"id": label, "pool_idx": idx, "ids": ids, "measure_start": len(head), "n_output_tokens_in_trace": trace["n_tokens"]}

        sets, record, shortfall = {}, {}, {}
        if model == "m1":
            tokens = torch.load(exp_root / development["tokens"], map_location="cpu", weights_only=True)
            dev = [int(idx) for idx in development["pool_idx"]]
            assert tuple(tokens.shape) == (len(dev), LENGTH) and list(development["small_sample_rows"]) == [0, 1, 2, 3]
            row_of = {idx: row for row, idx in enumerate(dev)}
            selftest = dev[:4]
            others = sorted(dev[4:], key=lambda idx: digest(model, idx))
            sets["construction"], sets["selection"] = selftest + others[:12], others[12:]
            rebuilt = 0
            for name in ("construction", "selection"):
                rows = []
                for idx in sets[name]:
                    ids = [int(token) for token in tokens[row_of[idx]].tolist()]
                    rebuilt += ids == sequence(idx, "")["ids"]
                    rows.append({"id": f"dev{idx}", "pool_idx": idx, "ids": ids, "measure_start": traces[idx]["n_prompt_tokens"],
                                 "n_output_tokens_in_trace": traces[idx]["n_tokens"]})
                write_rows(f"{model}_{name}.jsonl", rows)
                record[name] = describe(model, name, sets[name], traces, [row["id"] for row in rows], rows,
                                        {"rows_of_token_file": [row_of[idx] for idx in sets[name]]})
            record["development"] = {
                "tokens": development["tokens"], "pool_idx": dev, "count": len(dev),
                "split": "the 4 self-test rows (rows 0-3) on the construction side; the other 28 in hash order: the first 12 to construction, the last 16 to selection",
                "selftest": {"rows": [0, 1, 2, 3], "pool_idx": selftest, "ids": [f"dev{idx}" for idx in selftest]},
                "rows_equal_to_prompt_plus_trace": rebuilt,
                "measure_start": "n_prompt_tokens of the pool trace, as scripts/vr_local.py load_sequences"}
            usable = [idx for idx in order if traces[idx]["n_tokens"] >= MIN_OUTPUT]
            sets["blind_test"] = usable[:M1_SIZES["blind_test"]]
            sets[FREE] = [idx for idx in order if idx not in set(sets["blind_test"])][:M1_SIZES[FREE]]
            record["never_used"] = {"count": len(order), "with_at_least_2048_output_tokens": len(usable),
                                    "longer_than_8192": sum(traces[idx]["n_tokens"] > LONG for idx in order),
                                    "note": "the M1 pool run stopped at 8,192 new tokens and every question that reached the limit is in round2/capped_pool, "
                                            "so no never-used M1 trace reaches 8,192 output tokens"}
            sizes = M1_SIZES
        else:
            n_tokens = {idx: traces[idx]["n_tokens"] for idx in order}
            long = [idx for idx in order if n_tokens[idx] > LONG]
            short = [idx for idx in order if n_tokens[idx] <= LONG]
            sets, detail = allocate_m2(long, short, n_tokens)
            sets = {name: sorted(ids, key=lambda idx: digest(model, idx)) for name, ids in sets.items()}
            record["never_used"] = {"count": len(order), "long_stratum": len(long), "short_stratum": len(short),
                                    "short_with_at_least_2048_output_tokens": sum(n_tokens[idx] >= MIN_OUTPUT for idx in short)}
            record["stratification"] = {
                "rule": "see the module docstring of scripts/dar_sets.py: long stratum to free_generation_dev, construction, selection, blind_test (half of each set, "
                        "as far as it reaches); short stratum to free_generation_dev first (hash order, any length, without starving the others), then construction, "
                        "selection, blind_test from the questions with >= 2,048 output tokens; every set listed in hash order",
                "wanted_from_long_stratum": {name: size // 2 for name, size in M2_SIZES.items()},
                "achieved_longer_than_8192": {name: sum(n_tokens[idx] > LONG for idx in ids) for name, ids in sets.items()}, **detail}
            sizes = M2_SIZES

        labels = {"construction": "con", "selection": "sel", "blind_test": "blind"}
        for name in TEACHER_FORCED:
            if name in record:
                continue
            rows = [sequence(idx, f"{model}_{labels[name]}{idx}") for idx in sets[name]]
            write_rows(f"{model}_{name}.jsonl", rows)
            record[name] = describe(model, name, sets[name], traces, [row["id"] for row in rows], rows)
        write_rows(f"{model}_{FREE}.jsonl", free_rows(sets[FREE]))
        record[FREE] = describe(model, FREE, sets[FREE], traces, [f"{model}_free{idx}" for idx in sets[FREE]], None,
                                {"file": f"{cli.data}/{model}_{FREE}.jsonl", "bf16_trace_output_tokens_note": "information only; these questions are generated from scratch"})
        for name, size in sizes.items():
            if len(sets[name]) < size:
                shortfall[name] = {"wanted": size, "filled": len(sets[name])}
        if model == "m2":
            for name, wanted in record["stratification"]["wanted_from_long_stratum"].items():
                got = record["stratification"]["achieved_longer_than_8192"][name]
                if got < wanted:
                    shortfall[f"{name}_longer_than_8192"] = {"wanted": wanted, "filled": got}
            merged = sorted(sets["construction"] + sets["selection"], key=lambda idx: digest(model, idx))
            full = [idx for idx in merged if traces[idx]["n_prompt_tokens"] + traces[idx]["n_tokens"] >= LENGTH][:8]
            record["attribution8"] = {"rule": "the first 8 construction + selection sequences in hash order that reach 8,192 tokens", "count": len(full), "pool_idx": full,
                                      "ids": [f"{model}_{labels['construction' if idx in sets['construction'] else 'selection']}{idx}" for idx in full],
                                      "set": ["construction" if idx in sets["construction"] else "selection" for idx in full]}
            if len(full) < 8:
                shortfall["attribution8"] = {"wanted": 8, "filled": len(full)}
        out["models"][model] = {"model_id": rq.MODELS[model]["id"], "traces": f"{TRACES[model]} (BF16, seed 0, output_ids as generated)", **record}
        out["shortfall"][model] = shortfall
        all_sets[model] = sets
        del traces

    shared = {f"{a}/{b}": sorted(set(all_sets["m1"][a]) & set(all_sets["m2"][b])) for a in all_sets["m1"] for b in all_sets["m2"]}
    out["across_models"] = {"note": "both models draw from the same never-used questions with model-specific hash orders, so a question may be in one set of each model; "
                                    "disjointness holds within a model", "shared_questions": {key: ids for key, ids in shared.items() if ids},
                            "shared_counts": {key: len(ids) for key, ids in shared.items() if ids}}
    out["generation_input"] = {
        "files": {model: f"{cli.data}/{model}_{FREE}.jsonl" for model in ("m1", "m2")},
        "layout": "the rows of the pool file (idx = pool index, unique_id, problem, answer, subject, level), in hash order",
        "use": "scripts/gen_eval.py --backend <bf16|prismquant|flatquant> --model <m1|m2> --data <file> --out <run dir> --max-new-tokens <N> "
               "[--checkpoint <tag>] [--seed <s>] [--shard i/n]; then scripts/grade.py <run dir>/traces*.jsonl --expected 32",
        "note": "gen_eval.py reads any JSONL of {idx, problem, answer} through --data (--subset-file is for math500 only); the sampling seed of a row is (seed, idx), "
                "so idx stays the pool index; the path is opened relative to the working directory"}

    # --- self-check on the written files -----------------------------------------------------------------------
    checks, new_ids = {}, {}
    excluded_text = used_text | math500 | aime
    for model in ("m1", "m2"):
        spec = out["models"][model]
        members = {}
        for name in (*TEACHER_FORCED, FREE):
            rows = [json.loads(line) for line in open(exp_root / spec[name]["file"])]
            key = "idx" if name == FREE else "pool_idx"
            members[name] = [int(row[key]) for row in rows]
            assert members[name] == spec[name]["pool_idx"] == all_sets[model][name] and len(set(members[name])) == len(rows)
            if name != FREE:
                for row in rows:
                    assert all(type(token) is int for token in row["ids"]) and len(row["ids"]) <= LENGTH
                    assert len(row["ids"]) - row["measure_start"] >= MIN_OUTPUT and row["n_output_tokens_in_trace"] >= MIN_OUTPUT
                    assert len(row["ids"]) == min(LENGTH, row["measure_start"] + row["n_output_tokens_in_trace"])
            else:
                assert all(row == pool[row["idx"]] for row in rows)
        names = list(members)
        overlap = {f"{a}&{b}": len(set(members[a]) & set(members[b])) for i, a in enumerate(names) for b in names[i + 1:]}
        new = [name for name in names if not (model == "m1" and name in ("construction", "selection"))]
        picked = set().union(*(members[name] for name in new))
        new_ids[model] = picked
        checks[model] = {
            "sets_pairwise_disjoint": not any(overlap.values()), "pairwise_overlap": overlap,
            "new_sets": new,
            "new_ids_in_an_excluded_group": {name: len(picked & set(ids)) for name, ids in applied.items() if picked & set(ids)},
            "new_ids_in_any_excluded_group": len(picked & used),
            "new_texts_equal_to_an_excluded_pool_question": sum(normalize(pool[idx]["problem"]) in used_text for idx in picked),
            "new_texts_equal_to_math500": sum(normalize(pool[idx]["problem"]) in math500 for idx in picked),
            "new_texts_equal_to_aime120": sum(normalize(pool[idx]["problem"]) in aime for idx in picked),
            "new_texts_distinct": len({normalize(pool[idx]["problem"]) for idx in picked}) == len(picked),
            "reserved_ids_in_any_set": len(set().union(*members.values()) & reserved),
            "teacher_forced_sequences_checked": sum(len(members[name]) for name in TEACHER_FORCED),
        }
        if model == "m1":
            dev = set(development["pool_idx"])
            checks[model]["development_is_construction_plus_selection"] = set(members["construction"]) | set(members["selection"]) == dev
            checks[model]["selftest_in_construction"] = set(spec["development"]["selftest"]["pool_idx"]) <= set(members["construction"])
            checks[model]["development_rows_equal_to_prompt_plus_trace"] = spec["development"]["rows_equal_to_prompt_plus_trace"] == len(dev)
            checks[model]["development_texts_equal_to_a_benchmark"] = sum(normalize(pool[idx]["problem"]) in (math500 | aime) for idx in dev)
        else:
            checks[model]["attribution8_inside_construction_and_selection"] = set(spec["attribution8"]["pool_idx"]) <= set(members["construction"]) | set(members["selection"])
        checks[model]["passed"] = bool(
            checks[model]["sets_pairwise_disjoint"] and checks[model]["new_ids_in_any_excluded_group"] == 0 and checks[model]["new_texts_distinct"]
            and checks[model]["new_texts_equal_to_an_excluded_pool_question"] == 0 and checks[model]["new_texts_equal_to_math500"] == 0
            and checks[model]["new_texts_equal_to_aime120"] == 0 and checks[model]["reserved_ids_in_any_set"] == 0
            and all(value for key, value in checks[model].items() if key.startswith(("development_is", "selftest_in", "development_rows", "attribution8_inside")))
            and checks[model].get("development_texts_equal_to_a_benchmark", 0) == 0)
    assert not any(normalize(pool[idx]["problem"]) in excluded_text for ids in new_ids.values() for idx in ids)
    checks["reserved_trace_rows_kept_in_memory"] = 0
    checks["groups_equal_to_configs_mx_v_sets_json"] = True
    checks["passed"] = bool(checks["m1"]["passed"] and checks["m2"]["passed"])
    out["self_check"] = checks

    (exp_root / cli.out).parent.mkdir(parents=True, exist_ok=True)
    (exp_root / cli.out).write_text(json.dumps(out, indent=1))
    for model in ("m1", "m2"):
        spec = out["models"][model]
        print(model, "never used", spec["never_used"])
        for name in (*TEACHER_FORCED, FREE):
            print(" ", name, "n", spec[name]["count"], "output tokens", spec[name]["output_tokens"], "longer than 8192:", spec[name]["traces_longer_than_8192"],
                  "reaching 8192:", spec[name].get("sequences_reaching_8192"), "ids", spec[name]["pool_idx"][:6], "...")
        if model == "m2":
            print("  attribution8", spec["attribution8"]["ids"])
        print("  shortfall", out["shortfall"][model], "self-check", checks[model]["passed"])
    print("excluded", len(used), "for text", len(skipped_text), "never used", len(fresh), "under the other filler rule", len(other_rule))
    print("shared across models", out["across_models"]["shared_counts"])
    if not checks["passed"]:
        raise SystemExit("self-check failed: see " + cli.out)


if __name__ == "__main__":
    main()
