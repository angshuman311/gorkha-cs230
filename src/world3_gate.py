"""Checks that the campaign code reads no hidden truth."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LOGS = ROOT / "logs" / "gate3"
BUILD = ROOT / "results" / "world3" / "build"
SHA_BEFORE = BUILD / "sha_before.json"
DIGESTS = BUILD / "digests"
W2_GATE_TXT = ROOT / "logs" / "gate" / "gate.txt"
MEASURED_FILES = (ROOT / "results" / "world3" / "measured_update.json", BUILD / "measured_update.json")
BANNED = ("world2_sim", "world2_full", "world2_surprise", "world2_handin", "world2_train")
CHECK_LINE = re.compile(r"^(PASS|FAIL)\s+(\S.*)$")
THREADS = ["--threads", "6"]


def table() -> list:
    """The tests. name, kind, file, arguments, and the build stage that owns the file.

    kind "file" is a test file of src. The other kinds are checks of this file."""
    return [
        {"name": "setup", "kind": "file", "file": "world3_test_setup.py", "args": [], "stage": 1},
        {"name": "roads", "kind": "file", "file": "world3_test_roads.py", "args": [], "stage": 2},
        {"name": "belief", "kind": "file", "file": "world3_test_belief.py", "args": [], "stage": 2},
        {"name": "data", "kind": "file", "file": "world3_test_data.py", "args": [], "stage": 3},
        {"name": "model", "kind": "file", "file": "world3_test_model.py", "args": [], "stage": 3},
        {"name": "heli", "kind": "file", "file": "world3_test_heli.py", "args": [], "stage": 4},
        {"name": "cancel", "kind": "file", "file": "world3_test_cancel.py", "args": [], "stage": 4},
        {"name": "sim", "kind": "file", "file": "world3_test_sim.py", "args": THREADS, "stage": 5},
        {"name": "leak", "kind": "file", "file": "world3_test_leak.py", "args": THREADS, "stage": 5},
        {"name": "score", "kind": "file", "file": "world3_test_score.py", "args": THREADS, "stage": 6},
        {"name": "planner", "kind": "file", "file": "world3_test_planner.py", "args": THREADS + ["--real"], "stage": 7},
        {"name": "loop", "kind": "file", "file": "world3_test_loop.py", "args": THREADS + ["--real"], "stage": 7},
        {"name": "integration", "kind": "file", "file": "world3_test_integration.py",
         "args": THREADS + ["--campaigns", "4"], "stage": "5 and 7"},
        {"name": "train", "kind": "file", "file": "world3_test_train.py", "args": [], "stage": 8},
        {"name": "extra", "kind": "file", "file": "world3_test_gate.py", "args": THREADS, "stage": 9},
        {"name": "eval_stats", "kind": "file", "file": "world3_eval.py", "args": ["--selftest"], "stage": 9},
        {"name": "imports", "kind": "imports", "stage": 9},
        {"name": "sha", "kind": "sha", "stage": 0},
        {"name": "digest", "kind": "digest", "stage": 9},
        {"name": "measured", "kind": "measured", "stage": 8},
        {"name": "w2gate", "kind": "w2gate", "stage": 9},
    ]


# Rule id, short text, and the named checks of each test. A check is a regular expression that must match the
# start of one check line or more. An empty list means: the test file as a whole.
RULES = [
    ("C1", "280 hours, hard deadlines at hours 130, 260 and 280", {
        "setup": [r"T1 the clock is 280 hours", r"T1 the deadlines are 130, 260 and 280"],
        "score": [r"A4 C1 a survey end at hour 130 counts", r"H3 C1 the clock and the deadlines"],
        "loop": [r"L4 no survey ends after hour 280"],
        "sim": [r"I 11 teams\. clock", r"I 5 teams\. clock"]}),
    ("C2", "11 or 5 teams start in Kathmandu at hour 0", {
        "setup": [r"T1 the team counts are 11 and 5", r"T8 a campaign with 11 teams starts",
                  r"T8 a campaign with 5 teams starts"],
        "sim": [r"G6 C2\. 11 teams", r"G7 C2\. 5 teams"]}),
    ("C3", "a team works to hour 280 and does not return", {
        "sim": [r"C7 C3\. no leg has a target that is not a ward"],
        "extra": [r"X1 C3", r"X2 C3", r"X3 "]}),
    ("C4", "a decision at each survey end and at each missed block", {
        "loop": [r"L5 each decision has the cause", r"L5b ", r"L6 the loop asks the policy"],
        "sim": [r"C6 C4\.", r"H5 C4\."],
        "integration": [r"B6 each decision has the cause"]}),
    ("S1", "a survey inspects a sample of the buildings", {
        "data": [r"D1 a result is a sample share, not the ward truth"]}),
    ("S2", "the sample is 20 buildings, no sample size choice", {
        "data": [r"D1 the sample size of the area is min\(20, houses\)"],
        "setup": [r"T4 the sample is 20 for each ward"],
        "planner": [r"D11 the survey hours of rule S4 are a planner input, and the action has no sample size"]}),
    ("S3", "20 minutes for each building, the planner knows each survey time", {
        "setup": [r"T3 the building time is 20 minutes"],
        "planner": [r"D11 the survey hours of rule S4 are a planner input"]}),
    ("S4", "survey time 20/3 hours plus 0.8 sqrt(km2)", {
        "setup": [r"T3 the survey hours of 945 wards equal"],
        "sim": [r"I0 S4\.", r"H4 each survey takes the survey hours of rule S4"]}),
    ("S5", "damage share and unsafe share of the sample, without replacement", {
        "data": [r"D1 each damage share of the campaigns is k / m", r"D1 each unsafe share of the campaigns is k / m",
                 r"D3 the draw is without replacement", r"D3 mean and variance of 2000 draws, large ward",
                 r"D4 the damage sample and the unsafe sample are two separate draws"]}),
    ("S6", "a result counts the moment the survey ends, no office, no hand-in, no mark", {
        "loop": [r"L2 a result is known at its end hour", r"L18 the loop module and the campaign have no hand-in"],
        "score": [r"A5 S6", r"A13 S6"],
        "sim": [r"G2 no hand-in state, no office method, no car field", r"I 11 teams\. S6\.", r"I 5 teams\. S6\."],
        "data": [r"D5 a call with handed_at stops"]}),
    ("S7", "the map model tnp_full_v3n.pt gets the share and the sample size", {
        "model": [r"M1 the loaded file is data/processed/tnp_full_v3n\.pt", r"M1 the precision of a surveyed ward",
                  r"M2 the fast belief equals NoiseBelief"],
        "loop": [r"L1 the loop calls the map model with the sample shares y_obs, 11 teams",
                 r"L1 the loop calls the map model with the sample shares y_obs, 5 teams"]}),
    ("T1", "landslides block sections of roads and trails, one draw for each campaign", {
        "roads": [r"R1 section count", r"R2 destroyed count", r"R3 equal bits in two processes"]}),
    ("T2", "blocked is the destroyed state, no team crosses a blocked section", {
        "roads": [r"R4 blocked equals the destroyed row", r"R4b limited and serious are open"],
        "belief": [r"B3 routes"],
        "sim": [r"C4 T2\.", r"H3 no route with a believed block, no crossed true block"]}),
    ("T3", "drive on roads, walk on trails, the car is not an object", {
        "roads": [r"R4c section hours are the base hours"],
        "belief": [r"B4 no block equals the table with no damage"],
        "sim": [r"G2 no hand-in state, no office method, no car field"]}),
    ("T4", "the fastest way that the planner knows", {
        "belief": [r"B1 row equals a plain search"],
        "sim": [r"B1 the trip is booked with the believed hours", r"A2 each survey ends at the quoted hour"]}),
    ("T5", "a report on every section, 60 to 80 percent, the planner does not get the value", {
        "roads": [r"R6 accuracy of 200 campaigns", r"R6c campaign_bits returns two bit arrays",
                  r"R8d no accuracy argument"],
        "belief": [r"B8 no accuracy in the class"],
        "leak": [r"L2 at hour 0 no public field", r"L2b ", r"L2c ", r"L3 no function of the campaign module"]}),
    ("T6", "a team sees the true state of a section when it gets there", {
        "sim": [r"B2 T6\.", r"B3 T6\.", r"C5 T6\."]}),
    ("T7", "a missed block gives a new decision, an open reported block gives none", {
        "sim": [r"B4 T7\.", r"B5 A2\.", r"B6 T7\.", r"C2 T8\.", r"E3 the team decides at the block with event 2"]}),
    ("T8", "a section that the report wrongly calls blocked is never found out", {
        "sim": [r"C2 T8\."],
        "belief": [r"B5d a report bit stays with no observation"]}),
    ("T9", "a cut-off ward needs a flight, a ward with no way has no survey", {
        "sim": [r"C1 T9\.", r"C3 T9\."],
        "heli": [r"T8 a ward with no ground way has no ground option", r"T8 a ward with no way has no option"],
        "score": [r"D6 T9"]}),
    ("H1", "one helicopter, landing rows only, 50 flight hours", {
        "setup": [r"T5 one helicopter", r"T5 50 flight hours"],
        "heli": [r"T3 one helicopter in each job", r"T3 the budget is 50 hours",
                 r"T3 the spent hours never exceed the budget", r"T3 each job lands at a landing row"]}),
    ("H2", "one team for each flight, no shared flights", {
        "heli": [r"T4 each job has one team", r"T4 no join is permitted"],
        "sim": [r"G8 the step refuses the transport 2"],
        "planner": [r"C9 the join column of the quote is never permitted"]}),
    ("H3", "ground or flight with the ward, the world shows the trip time of each", {
        "planner": [r"C7 the quote has a finite ground hour and a finite flight hour", r"C8 the step takes the transport"]}),
    ("H4", "one queue, served in order", {
        "heli": [r"T5 job n starts at or after the end of job n - 1", r"T5 job n starts at the landing row of job n - 1"]}),
    ("H5", "the first one at the pick-up waits for the other", {
        "heli": [r"T6 the boarding hour is the later of the two arrivals", r"T6 the helicopter waits for a late team",
                 r"T6 the team waits for a late helicopter"]}),
    ("H6", "the cancel rule", {
        "cancel": [r"T1 cancel before the start", r"T2 cancel on the leg", r"T2 cancel with the helicopter at the pick-up row",
                   r"T4 the budget left is not below 0", r"T5 a new booking of the cancelled team",
                   r"T6 the later job that the budget no longer pays"],
        "sim": [r"D1 H6\.", r"D2 H6\.", r"D3 H6\.", r"D6 H6\.", r"E6 H6\."]}),
    ("H7", "no fuel rule, no hold, faster flights only, Kathmandu airport, 0.5 hours for each landing", {
        "heli": [r"T7 no job goes through a fuel row", r"T7 the hold of each team is 0", r"T7 each landing adds 0\.5 hours",
                 r"T7 the first job starts at Kathmandu airport", r"T7 a flight that is not faster"]}),
    ("U1", "the unsafe share is hidden, estimate at hour 0, sample after a survey", {
        "data": [r"D5 the unsafe estimate of hour 0 is s_known", r"D5 a known ward shows y_obs and s_obs",
                 r"D7 no array of the view is a hidden array"],
        "leak": [r"L2 at hour 0 no public field"],
        "planner": [r"D9 no policy input changes when the hidden values change"]}),
    ("U2", "one phone report at most, overstated by about 0.2, only the planner reads it", {
        "data": [r"D6 one report for each ward at most", r"D6 the mean overstatement is 0\.2"],
        "model": [r"M4 belief takes the sample shares and the known wards only"],
        "score": [r"E1 the score does not change when y_obs at wards with no survey, s_obs and the phone reports change"]}),
    ("U3", "the phone report of a ward counts until its survey ends", {
        "data": [r"D6 a ward shows its report until its survey ends"],
        "loop": [r"L3 the view has no phone report of a ward after its survey ended"]}),
    ("P1", "four score terms", {
        "score": [r"A1 P1", r"A2 P1", r"D2 P1"],
        "integration": [r"B2 the score of world3_score runs on the finished campaigns"]}),
    ("P2", "low income households count twice", {
        "score": [r"A6 P2"]}),
    ("P3", "the mean map error is the exact mean over time (brute force integral)", {
        "score": [r"D1 P3 the mean term equals the brute force integral", r"D3 P3", r"D4 P3"],
        "loop": [r"L8 the score reuses the estimates of the loop"]}),
    ("P4", "a surveyed ward counts with the error of its estimate", {
        "score": [r"C1 P4", r"C2 P4", r"C3 P4", r"C4 P4"],
        "planner": [r"D8 a surveyed ward keeps a model std above 0"]}),
    ("P5", "any survey clears the ward in the unsafe term", {
        "score": [r"A7 P5", r"A8 P5"]}),
]

LINES = [
    ("G1", "the rewards sum to S0 minus S", {
        "score": [r"F1 reward\.", r"F3 reward\."],
        "loop": [r"L9 the rewards of the decisions sum to S0 minus S"],
        "integration": [r"B4 the rewards of the decisions sum to S0 minus S"],
        "train": [r"B2 rewards of the decisions sum to S0 minus S", r"C4 reward sum of the training rollouts"]}),
    ("G2", "zero corrections equal the tuned rule", {
        "planner": [r"D1 zero corrections equal the tuned rule", r"D2 the six campaigns of each set of constants are equal"],
        "integration": [r"B1 the untrained planner equals the rule, decision for decision"],
        "train": [r"C3 the validation at update 0 equals the tuned rule for 11 and for 5 teams"]}),
    ("G3", "the gate of the second world still passes", {"w2gate": []}),
    ("G4", "no file from before the build changed (sha256 list)", {"sha": []}),
    ("G5", "the file of the measured update exists", {"measured": []}),
    ("G6", "no import of the five modules that load the v2 world", {
        "imports": [],
        "setup": [r"T10 none of the five world 2 modules is imported"],
        "sim": [r"K1 none of the five modules"],
        "integration": [r"C6 world2_loop, world2_planner and the five modules of fix 2 are not loaded"]}),
    ("G7", "the code digest equals each stored digest", {"digest": []}),
    ("F9", "no surprise or hand-in branch of the second world runs (orders fix 9)", {
        "integration": [r"C1 the tracer sees the reused functions", r"C2 no hand-in, office, car or mode line",
                        r"C3 no office, mode or hand-in function"],
        "planner": [r"D12 no surprise or hand-in branch ran"],
        "score": [r"H1 fix 9"]}),
    ("F10", "a surveyed ward adds 0 to each value input and to the rule value (orders fix 10)", {
        "planner": [r"D7 a ward with a claim or a survey adds 0"]}),
    ("L1", "the decisions do not change when the true map changes (leak tests)", {
        "integration": [r"D1 the untrained planner makes the same decisions when the true map is noise",
                        r"D2 the rule makes the same decisions when the true map is noise",
                        r"D3 a planner with random corrections makes the same decisions", r"D4 other sample shares"],
        "loop": [r"L11 a hook that replaces env\.y by noise", r"L12 another truth with the same samples"],
        "data": [r"D7 a change of each hidden value outside the view gives the same view"],
        "model": [r"M4 another truth with the same samples"],
        "leak": [r"L1 two campaigns with the same report and a different truth", r"L4 ", r"L5 "],
        "train": [r"B4 a campaign object with a map of noise gives the same store",
                  r"A8 a share has no report accuracy"]}),
    ("E1", "the statistics and the test guard of the evaluation script", {"eval_stats": []}),
]


# ----------------------------------------------------------------------------------------------------------------------
# Digests


def _digest(files: list) -> str:
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(ROOT).as_posix().encode("utf-8") + b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def _settings() -> list:
    return sorted((ROOT / "methods").glob("*.yaml")) + sorted((ROOT / "worlds").glob("*.yaml"))


def code_files() -> list:
    files = [p for p in sorted(SRC.glob("*.py")) if "_test_" not in p.name and not p.name.startswith("world2_tmp_")]
    return files + _settings()


def code_digest() -> str:
    """The digest of the code that a rollout uses. A copy of world2_roll.code_digest (no import of that file).

    Each file src/*.py that is not a test file and not a scratch file world2_tmp_*, methods/*.yaml and
    worlds/*.yaml, with the line ends of Linux."""
    return _digest(code_files())


def code_file_digests() -> dict:
    """The digest of each file of code_digest(), so that the gate can name a file that differs."""
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]
            for p in code_files()}


def closure(start: Path) -> list:
    """The files of src that a test file can load: the file itself and each file src/<name>.py whose name is a
    word in the text of a file of the closure. A name in a comment or in a string counts too, so the list can
    be too long and is never too short for a plain import."""
    stems = {p.stem: p for p in SRC.glob("*.py")}
    words = re.compile(r"\b(" + "|".join(sorted(map(re.escape, stems), key=len, reverse=True)) + r")\b")
    seen, todo = {start.stem}, [start]
    while todo:
        text = todo.pop().read_text(encoding="utf-8", errors="replace")
        for name in set(words.findall(text)) - seen:
            seen.add(name)
            todo.append(stems[name])
    return sorted(stems[name] for name in seen if name in stems)


def run_files(test_file: Path = None) -> dict:
    """The digest of each file that can change the result of a test: the closure of the test file and each
    settings file. With no test file: each file src/*.py."""
    files = closure(test_file) if test_file is not None else sorted(SRC.glob("*.py"))
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]
            for p in files + _settings()}


def write_digest(name: str) -> Path:
    DIGESTS.mkdir(parents=True, exist_ok=True)
    path = DIGESTS / f"{name}.json"
    data = {"name": name, "host": platform.node(), "folder": ROOT.as_posix(), "code_digest": code_digest(),
            "written_utc": _utc(), "files": code_file_digests()}
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# ----------------------------------------------------------------------------------------------------------------------
# One test


def _result(name: str) -> dict:
    return {"name": name, "state": "ABSENT", "seconds": 0.0, "checks": [], "tail": "", "note": ""}


def _checks_of(text: str) -> list:
    return [m.groups() for m in (CHECK_LINE.match(line) for line in text.splitlines()) if m]


def state_of(code, text: str, need_result: bool = True) -> str:
    """The state of a test from its exit code and its output."""
    checks = _checks_of(text)
    failed = [c for s, c in checks if s == "FAIL"]
    if code != 0:
        return f"FAIL (exit code {code})"
    if failed:
        return f"FAIL ({len(failed)} failed checks with the exit code 0)"
    if need_result and not any(line.startswith("RESULT ALL PASS") for line in text.splitlines()):
        return "FAIL (no line RESULT ALL PASS)"
    return "PASS"


def run_file(t: dict, timeout: float) -> dict:
    out = _result(t["name"])
    path = SRC / t["file"]
    if not path.exists():
        out["note"] = f"src/{t['file']} is absent"
        return out
    log = LOGS / f"{t['name']}.log"
    t0 = time.time()
    try:
        with open(log, "w", encoding="utf-8") as f:
            code = subprocess.run([sys.executable, str(path)] + list(t["args"]), cwd=str(ROOT), stdout=f,
                                  stderr=subprocess.STDOUT, timeout=timeout).returncode
        text = log.read_text(encoding="utf-8", errors="replace")
        out["state"] = state_of(code, text)
    except subprocess.TimeoutExpired:
        text = log.read_text(encoding="utf-8", errors="replace")
        out["state"] = f"FAIL (no end in {timeout:.0f} s)"
    out["seconds"] = time.time() - t0
    out["checks"] = _checks_of(text)
    out["tail"] = "\n".join(text.splitlines()[-3:])
    return out


def _internal(name: str, lines: list, t0: float, note: str = "") -> dict:
    """The result of a check of this file. `lines` holds (ok, text)."""
    out = _result(name)
    text = "\n".join(f"{'PASS' if ok else 'FAIL'}  {line}" for ok, line in lines)
    (LOGS / f"{name}.log").write_text(text + "\n", encoding="utf-8")
    out["checks"] = _checks_of(text)
    out["state"] = "PASS" if lines and all(ok for ok, _ in lines) else "FAIL (" + "; ".join(
        line for ok, line in lines if not ok)[:300] + ")" if lines else "FAIL (no check ran)"
    out["seconds"] = time.time() - t0
    out["note"] = note
    return out


def build_modules() -> list:
    """The modules of the third world that the import test loads: each file src/world3_*.py that the build added
    (not in the hash list of stage 0) and that is not a test or a scratch file, plus world3_tnp_noise."""
    before = set(json.loads(SHA_BEFORE.read_text(encoding="utf-8"))["files"]) if SHA_BEFORE.exists() else set()
    names = ["world3_tnp_noise"]
    for p in sorted(SRC.glob("world3_*.py")):
        if "_test_" in p.name or "_tmp_" in p.name or f"src/{p.name}" in before:
            continue
        names.append(p.stem)
    return names


IMPORT_CODE = """
import sys, json
sys.path.insert(0, {src!r})
sys.argv = ["gate_import"]
import world3_setup as W3
W3.thread_env(["x", "--threads", "2"])
P, multi, world = W3.start(threads=2)
import importlib
m = importlib.import_module({name!r})
deep = getattr(m, "deep_imports", None)
if callable(deep):
    deep()
print("GATE_IMPORT " + json.dumps([n for n in {banned!r} if n in sys.modules]))
"""
IMPORT_STATEMENT = re.compile(r"^\s*(?:import|from)\s+(" + "|".join(BANNED) + r")\b", re.M)
IMPORT_CALL = re.compile(r"(?:import_module|__import__)\(\s*['\"](" + "|".join(BANNED) + r")['\"]")


def run_imports(t: dict, timeout: float) -> dict:
    """Gate line G6. A source search in each file src/world3_*.py, and one process for each build module."""
    t0 = time.time()
    lines = []
    hits = []
    files = sorted(SRC.glob("world3_*.py"))
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        hits += [f"{p.name}: {m}" for m in IMPORT_STATEMENT.findall(text) + IMPORT_CALL.findall(text)]
    lines.append((not hits, f"source search. {len(files)} files src/world3_*.py have no import statement of the "
                            f"five modules. found {hits}"))

    def one(name: str):
        code = IMPORT_CODE.format(src=str(SRC), name=name, banned=BANNED)
        try:
            r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True,
                               timeout=min(timeout, 900.0))
        except subprocess.TimeoutExpired:
            return name, False, "no end in 900 s"
        got = [line for line in r.stdout.splitlines() if line.startswith("GATE_IMPORT ")]
        if r.returncode != 0 or not got:
            return name, False, f"exit code {r.returncode}. {(r.stderr or r.stdout).strip().splitlines()[-1:]}"
        found = json.loads(got[-1][len("GATE_IMPORT "):])
        return name, not found, f"found {found}"

    names = build_modules()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, ok, text in pool.map(one, names):
            lines.append((ok, f"import process. {name} after the start of world3_setup loads none of the five modules. {text}"))
    return _internal(t["name"], lines, t0, f"{len(names)} modules")


def run_sha(t: dict, timeout: float) -> dict:
    """Gate line G4. src/world3_build_sha.py compare."""
    out = _result(t["name"])
    path = SRC / "world3_build_sha.py"
    if not path.exists() or not SHA_BEFORE.exists():
        out["note"] = "src/world3_build_sha.py or results/world3/build/sha_before.json is absent"
        return out
    t0 = time.time()
    r = subprocess.run([sys.executable, str(path), "compare"], cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    (LOGS / f"{t['name']}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    good = r.returncode == 0 and "PASS. Each existing file is unchanged." in r.stdout
    out["state"] = "PASS" if good else f"FAIL (exit code {r.returncode})"
    out["seconds"] = time.time() - t0
    out["tail"] = "\n".join(r.stdout.splitlines()[-3:])
    out["note"] = " ".join(line for line in r.stdout.splitlines() if line.startswith(("Files in", "Changed")))
    return out


def run_digest_check(t: dict, timeout: float) -> dict:
    """Gate line G7. The code digest of this folder against each stored digest of another machine."""
    t0 = time.time()
    mine = code_digest()
    files = sorted(DIGESTS.glob("*.json")) if DIGESTS.exists() else []
    lines = [(bool(files), f"stored digests. {len(files)} files in {DIGESTS.relative_to(ROOT).as_posix()} "
                           "(write one on each machine with 'python src/world3_gate.py digest --write NAME')")]
    own = code_file_digests()
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        other = d.get("files") or {}
        diff = sorted(k for k in set(own) | set(other) if own.get(k) != other.get(k)) if other else []
        names = [f"{k} ({'only there' if k not in own else 'only here' if k not in other else 'differs'})" for k in diff]
        lines.append((d.get("code_digest") == mine,
                      f"digest of {d.get('name')} ({d.get('host')}, {d.get('written_utc')} UTC) "
                      f"{str(d.get('code_digest'))[:16]} against {mine[:16]} of this folder"
                      + (f". {len(diff)} files differ: {', '.join(names[:10])}" if diff else "")))
    return _internal(t["name"], lines, t0, f"code digest {mine}")


def run_measured(t: dict, timeout: float) -> dict:
    """Gate line G5. The file of the measured update of build stage 8."""
    out = _result(t["name"])
    for p in MEASURED_FILES:
        if p.exists():
            out["state"] = "PASS"
            out["note"] = f"{p.relative_to(ROOT).as_posix()} exists ({p.stat().st_size} bytes). The gate does not read its values"
            return out
    out["state"] = "MANUAL (no file " + " or ".join(p.relative_to(ROOT).as_posix() for p in MEASURED_FILES) + ")"
    return out


def run_w2gate(t: dict, timeout: float, mode: str = "run") -> dict:
    """Gate line G3. The gate of the second world in this folder."""
    out = _result(t["name"])
    if mode == "skip":
        out["state"] = "NOT RUN"
        return out
    t0 = time.time()
    if mode == "run":
        with open(LOGS / f"{t['name']}.log", "w", encoding="utf-8") as f:
            try:
                code = subprocess.run([sys.executable, str(SRC / "world2_gate.py"), "--jobs", "4"], cwd=str(ROOT),
                                      stdout=f, stderr=subprocess.STDOUT, timeout=4 * 3600.0).returncode
            except subprocess.TimeoutExpired:
                code = "no end in 4 hours"
    else:
        code = "read"
    out["seconds"] = time.time() - t0
    if not W2_GATE_TXT.exists():
        out["state"] = f"FAIL (no file {W2_GATE_TXT.relative_to(ROOT).as_posix()}, {code})"
        return out
    text = W2_GATE_TXT.read_text(encoding="utf-8", errors="replace")
    last = [line for line in text.splitlines() if line.startswith("GATE ")]
    rules = [line for line in text.splitlines() if line.startswith("OWNER RULE ")]
    bad = [line for line in rules if ". PASS" not in line]
    tests = [line for line in text.splitlines() if line.startswith("TEST ")]
    bad_tests = [line.split()[1] for line in tests if " PASS " not in line]
    stamp = datetime.datetime.fromtimestamp(W2_GATE_TXT.stat().st_mtime, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
    good = bool(last) and last[-1].startswith("GATE PASS") and (mode == "read" or code == 0)
    out["state"] = "PASS" if good else f"FAIL ({len(bad)} of {len(rules)} owner rules of the second world are not PASS)"
    out["note"] = (f"logs/gate/gate.txt of {stamp} UTC ({mode}). {len(rules) - len(bad)} of {len(rules)} owner rules PASS, "
                   f"{len(tests) - len(bad_tests)} of {len(tests)} tests PASS" + (f". Not PASS. {bad_tests}" if bad_tests else ""))
    out["tail"] = "\n".join(bad[:6])
    return out


def run_one(t: dict, timeout: float, w2: str) -> dict:
    LOGS.mkdir(parents=True, exist_ok=True)
    kind = t["kind"]
    path = SRC / t["file"] if kind == "file" and (SRC / t["file"]).exists() else None
    before = run_files(path) if path is not None else {}   # the code of the test at its start
    if kind == "file":
        r = run_file(t, timeout)
    elif kind == "w2gate":
        r = run_w2gate(t, timeout, w2)
    else:
        r = {"imports": run_imports, "sha": run_sha, "digest": run_digest_check, "measured": run_measured}[kind](t, timeout)
    r["run_files"] = before
    r["file"] = t.get("file", "")
    r["ran_utc"] = _utc()
    r["host"] = platform.node()
    (LOGS / f"{t['name']}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    return r


# Results that depend on the state of the folder now. --reuse never takes a stored result for them.
ALWAYS = ("sha", "digest", "measured", "w2gate", "imports", "eval_stats")


def stored(name: str, now: dict):
    """The stored result of a test, or None. `now` is run_files() of the present folder.

    A file that was in the folder at the start of the test and that changed or left gives the state STALE. A
    file that is new after the test does not change the result of the test, so the note only counts it."""
    path = LOGS / f"{name}.json"
    if not path.exists():
        return None
    r = json.loads(path.read_text(encoding="utf-8"))
    if r.get("state") == "ABSENT" and r.get("file") and (SRC / r["file"]).exists():
        return None                                        # the test file came after the stored run
    r["checks"] = [tuple(c) for c in r.get("checks", [])]
    r["reused"] = True
    old = r.get("run_files") or {}
    changed = sorted(k for k in old if now.get(k) != old[k])
    if r.get("file") and (SRC / r["file"]).exists():
        changed += sorted(k for k in run_files(SRC / r["file"]) if k not in old)      # a new file in the closure
    if changed or not old:
        r["state"] = (f"STALE ({len(changed)} files of the test changed after the run of {r.get('ran_utc')} UTC: "
                      f"{', '.join(changed[:6])}. Before: {r.get('state')})")
    return r


# ----------------------------------------------------------------------------------------------------------------------
# The state of a rule


def rule_state(cover: dict, res: dict) -> tuple:
    """The state of one rule id or gate line. Returns (state, list of reasons)."""
    why, not_run = [], []
    for test, patterns in cover.items():
        r = res.get(test)
        if r is None or r["state"] == "NOT RUN":
            not_run.append(test)
            continue
        if r["state"] != "PASS":
            why.append(f"{test}: {r['state']}")
            continue
        for pat in patterns:
            rx = re.compile(pat)
            got = [s for s, text in r["checks"] if rx.match(text)]
            if not got:
                why.append(f"{test}: no check line starts with /{pat}/")
            elif any(s != "PASS" for s in got):
                why.append(f"{test}: check /{pat}/ FAIL")
    if why:
        return "FAIL", why
    if not_run:
        return "NOT RUN", [f"{t} did not run" for t in not_run]
    return "PASS", []


def selftest() -> int:
    """Prove that the gate can fail. No test file runs."""
    good = "PASS  A1 P1 hand computation. gap 0\nPASS  A2 P1 S is the sum\nPASS  D2 P1 the plain formulas\nRESULT ALL PASS"
    cover = {"score": [r"A1 P1", r"A2 P1", r"D2 P1"]}

    def res(text, code=0):
        r = _result("score")
        r["state"], r["checks"] = state_of(code, text), _checks_of(text)
        return {"score": r}

    cases = [
        ("a clean test gives PASS", rule_state(cover, res(good))[0] == "PASS"),
        ("a failed named check gives FAIL", rule_state(cover, res(good.replace("PASS  A2", "FAIL  A2"), 1))[0] == "FAIL"),
        ("a failed check with the exit code 0 gives FAIL", rule_state(cover, res(good.replace("PASS  A2", "FAIL  A2")))[0] == "FAIL"),
        ("a failed check of another rule in the same test gives FAIL",
         rule_state(cover, res(good + "\nFAIL  Z9 other", 1))[0] == "FAIL"),
        ("a named check that the output does not have gives FAIL",
         rule_state(cover, res(good.replace("PASS  D2 P1 the plain formulas\n", "")))[0] == "FAIL"),
        ("an exit code that is not 0 gives FAIL", rule_state(cover, res(good, 3))[0] == "FAIL"),
        ("no line RESULT ALL PASS gives FAIL", rule_state(cover, res(good.replace("RESULT ALL PASS", "")))[0] == "FAIL"),
        ("an absent test file gives FAIL", rule_state(cover, {"score": _result("score")})[0] == "FAIL"),
        ("a test that did not run gives NOT RUN", rule_state(cover, {})[0] == "NOT RUN"),
        ("a stale stored result gives FAIL",
         rule_state(cover, {"score": dict(res(good)["score"], state="STALE (the code changed)")})[0] == "FAIL"),
        ("the table has 35 rule ids", len(RULES) == 35 and len({r[0] for r in RULES}) == 35),
        ("each test name of the rule table is a test of the gate",
         all(k in {t["name"] for t in table()} for _, _, cover_ in RULES + LINES for k in cover_)),
        ("each pattern of the rule table is a regular expression",
         all(re.compile(p) is not None for _, _, cover_ in RULES + LINES for ps in cover_.values() for p in ps)),
        ("the rule ids are those of docs/world3_rules.md", _ids_of_rules_file() == [r[0] for r in RULES]),
    ]
    for name, ok in cases:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    bad = [name for name, ok in cases if not ok]
    print("RESULT ALL PASS" if not bad else f"RESULT FAIL {bad}")
    return 0 if not bad else 1


def _ids_of_rules_file() -> list:
    """The rule ids of docs/world3_rules.md, in the order of the file."""
    path = ROOT / "docs" / "world3_rules.md"
    if not path.exists():
        return []
    return re.findall(r"^- ([CSTHUP]\d)\. ", path.read_text(encoding="utf-8"), flags=re.M)


# ----------------------------------------------------------------------------------------------------------------------
# Output


def summary(tests: list, res: dict, seconds: float, args) -> tuple:
    """The text of the gate and the markdown file. Returns (text, markdown, count of lines that are not PASS)."""
    lines, md = [], []
    for t in tests:
        r = res.get(t["name"])
        state = "NOT RUN" if r is None else r["state"]
        secs = "" if r is None else "%.0f s" % r["seconds"]
        n = "" if r is None or not r["checks"] else f"{sum(s == 'PASS' for s, _ in r['checks'])} of {len(r['checks'])} checks"
        old = " (stored result)" if r is not None and r.get("reused") else ""
        note = "" if r is None or not r.get("note") else f"   {r['note']}"
        lines.append(f"TEST {t['name']:12s} {state:8s} {secs:>6s}  {n}{old}{note}   [stage {t['stage']}]")
    lines.append("")
    states = {}
    for group, word in ((RULES, "RULE"), (LINES, "GATE LINE")):
        for rid, text, cover in group:
            state, why = rule_state(cover, res)
            states[rid] = state
            lines.append(f"{word} {rid} {state}   {text}. Tests. {', '.join(cover)}" + (f"   ({'; '.join(why)})" if why else ""))
        lines.append("")
    rule_pass = sum(states[r[0]] == "PASS" for r in RULES)
    line_pass = sum(states[r[0]] == "PASS" for r in LINES)
    bad = len(RULES) + len(LINES) - rule_pass - line_pass
    lines.append(f"rule ids PASS {rule_pass} of {len(RULES)}")
    lines.append(f"gate lines PASS {line_pass} of {len(LINES)}")
    lines.append(f"seconds {seconds:.0f}")
    verdict = ("GATE PASS. Each rule id and each gate line has a test that passed" if bad == 0 else
               f"GATE NOT PASSED. {bad} of {len(RULES) + len(LINES)} lines are not PASS. The training must not start")
    lines.append(verdict)

    md.append("# Third world. Rules gate")
    md.append("")
    md.append(f"Written by `src/world3_gate.py` on {_utc()} UTC. Host `{platform.node()}`, folder `{ROOT.as_posix()}`, "
              f"Python {platform.python_version()}.")
    md.append("")
    md.append("Command. `" + " ".join(["python", "src/world3_gate.py"] + list(args.argv)) + "`")
    md.append("")
    md.append(f"Code digest of the folder (form of the rollout pods). `{code_digest()}`")
    md.append("")
    md.append(f"**{verdict}.**")
    md.append("")
    md.append(f"- Rule ids of `docs/world3_rules.md` that pass. {rule_pass} of {len(RULES)}.")
    md.append(f"- Gate lines of the plan and of the orders that pass. {line_pass} of {len(LINES)}.")
    md.append("")
    md.append("A rule id passes only if each of its test files ran with the exit code 0 and the line RESULT ALL PASS, "
              "and each named check of the rule is a PASS line in the output.")
    md.append("")
    for group, title in ((RULES, "## Rule ids"), (LINES, "## Gate lines that are not rule ids")):
        md.append(title)
        md.append("")
        for rid, text, cover in group:
            state, why = rule_state(cover, res)
            n = sum(len(v) for v in cover.values())
            md.append(f"- **{rid} {state}.** {text[0].upper() + text[1:]}. Tests `{'`, `'.join(cover)}`, {n} named checks."
                      + (f" Reason. {'; '.join(why)}." if why else ""))
        md.append("")
    md.append("## Tests")
    md.append("")
    for t in tests:
        r = res.get(t["name"])
        what = f"`src/{t['file']} {' '.join(t['args'])}`".replace(" `", "`") if t["kind"] == "file" else "a check of the gate file"
        if r is None:
            md.append(f"- `{t['name']}` NOT RUN. {what}, stage {t['stage']}.")
            continue
        n = f" {sum(s == 'PASS' for s, _ in r['checks'])} of {len(r['checks'])} checks pass." if r["checks"] else ""
        old = f" Stored result of {r.get('ran_utc')} UTC." if r.get("reused") else ""
        note = f" {r['note']}." if r.get("note") else ""
        md.append(f"- `{t['name']}` {r['state']}. {what}, stage {t['stage']}, {r['seconds']:.0f} s.{n}{old}{note}")
    md.append("")
    md.append("## Files")
    md.append("")
    md.append("- The output of each test is in `logs/gate3/<name>.log`. The summary is in `logs/gate3/gate.txt`.")
    md.append("- `python src/world3_gate.py --list` shows the named checks of each rule id.")
    md.append("")
    return "\n".join(lines), "\n".join(md), bad


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "digest":
        ap = argparse.ArgumentParser(prog="world3_gate.py digest")
        ap.add_argument("--write", default="")
        a = ap.parse_args(argv[1:])
        print(f"code digest {code_digest()}")
        if a.write:
            print(f"written {write_digest(a.write)}")
        return 0
    ap = argparse.ArgumentParser(description="Rules gate of the third world")
    ap.add_argument("--only", default="")
    ap.add_argument("--reuse", action="store_true", help="take the stored result of each test that does not run")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=5400.0, help="seconds for one test")
    ap.add_argument("--w2", choices=("run", "read", "skip"), default="run")
    ap.add_argument("--md", default=str(BUILD / "gate.md"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    args.argv = argv
    if args.selftest:
        return selftest()
    tests = table()
    names = [t["name"] for t in tests]
    only = [w for w in args.only.split(",") if w]
    for w in only:
        if w not in names and w != "none":
            raise SystemExit(f"STOP. {w!r} is not a test of the gate. Tests. {', '.join(names)}")
    if args.list:
        for t in tests:
            if t["kind"] == "file":
                there = "" if (SRC / t["file"]).exists() else "   (the file is absent)"
                print(f"{t['name']:12s} python src/{t['file']} {' '.join(t['args'])}   [stage {t['stage']}]{there}")
            else:
                print(f"{t['name']:12s} a check of src/world3_gate.py   [stage {t['stage']}]")
        for rid, text, cover in RULES + LINES:
            print(f"{rid}. {text}")
            for test, pats in cover.items():
                print(f"    {test}: " + ("the test as a whole" if not pats else " | ".join(pats)))
        return 0
    todo = [t for t in tests if not only or t["name"] in only or (args.reuse and t["name"] in ALWAYS)]
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"world3_gate. {len(todo)} tests, {args.jobs} at a time, logs in {LOGS}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        res = {r["name"]: r for r in pool.map(lambda t: run_one(t, args.timeout, args.w2), todo)}
    if args.reuse:
        now = run_files()
        for t in tests:
            if t["name"] not in res:
                r = stored(t["name"], now)
                if r is not None:
                    res[t["name"]] = r
    text, md, bad = summary(tests, res, time.time() - t0, args)
    print(text, flush=True)
    (LOGS / "gate.txt").write_text(text + "\n", encoding="utf-8")
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md + "\n", encoding="utf-8")
        print(f"written {args.md}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
