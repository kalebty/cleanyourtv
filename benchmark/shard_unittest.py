"""Compare unittest discovery, then run isolated shards from the project root.

Use --discover-only for a lightweight inventory without running any cases.
As with unittest discover, importing test modules can execute module-level code.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


def leaves(suite):
    for case in suite:
        if isinstance(case, unittest.TestSuite):
            yield from leaves(case)
        else:
            yield case


def discover(pattern):
    loader = unittest.TestLoader()
    suite = loader.discover("tests", pattern=pattern)
    if loader.errors:
        raise RuntimeError("\n".join(loader.errors))
    ids, skips = [], []
    for case in leaves(suite):
        ident = case.id()
        ids.append(ident)
        method = getattr(case, getattr(case, "_testMethodName", ""), None)
        if (getattr(case, "__unittest_skip__", False)
                or getattr(method, "__unittest_skip__", False)):
            skips.append(ident)
    return suite, {"ids": ids, "marked_skips": skips}


class Result(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.started = []

    def startTest(self, test):
        self.started.append(test.id())
        super().startTest(test)


def run_suite(suite):
    # A SkipTest in a fixture records one skip but never calls startTest
    # for the affected methods. Ordinary decorator skips do call startTest.
    planned = Counter()
    guards = {}
    for test in leaves(suite):
        ident = test.id()
        planned[ident] += 1
        cls = type(test)
        guards[ident] = (f"setUpClass ({cls.__module__}.{cls.__qualname__})",
                         f"setUpModule ({cls.__module__})")
    result = unittest.TextTestRunner(resultclass=Result).run(suite)
    skipped = {t.id() for t, _ in result.skipped}
    started = Counter(result.started)
    missing = planned - started
    unexplained = [i for i in missing if skipped.isdisjoint(guards[i])]
    extra = started - planned
    if unexplained or extra:
        print("unexplained unstarted IDs", unexplained[:5], "extra starts",
              list(extra)[:5], file=sys.stderr)
    return dict(started_ids=result.started, skipped_ids=[t.id() for t, _ in result.skipped],
                ok=result.wasSuccessful() and not (unexplained or extra),
                started=result.testsRun, skip_events=len(result.skipped),
                unstarted=sum(missing.values()), failures=len(result.failures),
                errors=len(result.errors), unexpected_successes=len(result.unexpectedSuccesses),
                fixture_skips=sorted({g for i in missing for g in guards[i] if g in skipped}))


def worker(path):
    # A separate file keeps test output (even another runner's summary)
    # out of the protocol. Never infer a successful run from stdout.
    sys.path.insert(0, os.getcwd())
    request = json.loads(path.read_text())
    reports = {}
    for pattern in request["patterns"]:
        suite, inventory = discover(pattern)
        if "expected" in request:
            if inventory != request["expected"]:
                raise RuntimeError(f"discovery changed before running {pattern}")
            reports[pattern] = run_suite(suite)
        else:
            reports[pattern] = inventory
    path.with_suffix(".json").write_text(json.dumps(reports))


def invoke(python, patterns, expected=None):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        home = root / "home"
        home.mkdir()
        request = root / "request"
        data = {"patterns": patterns}
        if expected is not None:
            data["expected"] = expected
        request.write_text(json.dumps(data))
        env = dict(os.environ, HOME=str(home), TMPDIR=tmp, TMP=tmp, TEMP=tmp,
                   PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
        proc = subprocess.run(
            [python, "-B", Path(__file__).absolute(), "--worker", request],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
            env=env, timeout=400)
        output = (proc.stdout + proc.stderr)[-2400:]
        report = request.with_suffix(".json")
        if proc.returncode or not report.is_file():
            raise RuntimeError(f"worker exit {proc.returncode}, no usable report\n{output}")
        reports = json.loads(report.read_text())
        if set(reports) != set(patterns):
            raise RuntimeError("incomplete worker report")
        if expected is not None and not reports[patterns[0]]["ok"]:
            print(f"FAIL {patterns[0]}\n{output}", file=sys.stderr)
        return reports


def preflight(python, *, fresh):
    # unittest's default is test*.py, including packages. A single pattern
    # finds *all* files of that name, even across different subpackages.
    patterns = sorted({p.name for p in Path("tests").rglob("test*.py") if p.is_file()})
    if not patterns:
        raise RuntimeError("no test*.py files under tests/")
    full = invoke(python, ["test*.py"])["test*.py"]
    if not full["ids"]:
        raise RuntimeError("full discovery found zero cases")
    if fresh:
        # Discovery-only compares the actual isolated imports, one at a time.
        shards = {name: invoke(python, [name])[name] for name in patterns}
    else:
        # Avoid paying for each interpreter twice on a real run. Check the
        # plan in bulk, then recheck it per worker before running any case.
        shards = invoke(python, patterns)
    for key in ("ids", "marked_skips"):
        want = Counter(full[key])
        got = Counter(i for shard in shards.values() for i in shard[key])
        missing, extra = want - got, got - want
        print(f"{key} full={len(full[key])} sharded={sum(got.values())} "
              f"unique={len(want)} repeated_ids={sum(n > 1 for n in want.values())} "
              f"missing={sum(missing.values())} extra={sum(extra.values())}")
        if missing or extra:
            raise RuntimeError(f"{key} mismatch, missing {missing.most_common(5)}, "
                               f"extra {extra.most_common(5)}")
    digest = hashlib.sha256("".join(i + "\n" for i in sorted(full["ids"])).encode())
    print(f"patterns={len(patterns)} sorted_ids_sha256={digest.hexdigest()}", flush=True)
    return shards


def record(path, reports):
    if not path:
        return
    reports = list(reports)
    inventory = {key: sorted(i for r in reports for i in r[key])
                 for key in ("started_ids", "skipped_ids")}
    if not inventory["started_ids"] or any(not r["ok"] or r["unstarted"] for r in reports):
        raise RuntimeError("empty, unsuccessful or incomplete run")
    data = json.dumps(inventory, sort_keys=True).encode()
    print("started", len(inventory["started_ids"]), "skipped", len(inventory["skipped_ids"]),
          "actual_ids_sha256", hashlib.sha256(data).hexdigest())
    with Path(path).open("xb") as output:
        output.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discover-only", action="store_true", help="compare IDs without running tests")
    parser.add_argument("--jobs", type=int, default=8, help="concurrent test processes (default 8)")
    venv = Path("tools/venv/bin/python")
    parser.add_argument("--python", default=str(venv.absolute()) if venv.is_file() else sys.executable,
                        help="interpreter for both inventories and execution (defaults to tools venv if present)")
    parser.add_argument("--record", type=Path, help="record exact started and skipped IDs")
    parser.add_argument("--serial", action="store_true", help="time standard full discovery")
    args = parser.parse_args()
    if args.serial:
        sys.path.insert(0, os.getcwd())
        suite, _ = discover("test*.py")
        report = run_suite(suite)
        record(args.record, [report])
        return int(not report["ok"])
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    print("python", args.python, flush=True)
    shards = preflight(args.python, fresh=args.discover_only)
    if args.discover_only:
        return 0

    def one(pattern):
        start = time.monotonic()
        try:
            report = invoke(args.python, [pattern], shards[pattern])[pattern]
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"FAIL {pattern} {exc}", file=sys.stderr)
            report = {"ok": False}
        return time.monotonic() - start, pattern, report

    start = time.monotonic()
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(one, shards))
    for duration, pattern, report in sorted(results, reverse=True)[:8]:
        print(f"{duration:.1f}s {pattern} started={report.get('started', '?')}")
    for _, pattern, report in results:
        if report.get("unstarted"):
            print(pattern, "unstarted", report["unstarted"], *report["fixture_skips"])
    totals = Counter()
    for _, _, report in results:
        totals.update({k: v for k, v in report.items() if type(v) is int})
    failed = sum(not r["ok"] for _, _, r in results)
    print(f"wall={time.monotonic() - start:.1f}s sum={sum(d for d, _, _ in results):.1f}s "
          f"failed_shards={failed}", *(f"{k}={v}" for k, v in totals.items()))
    if not failed:
        record(args.record, (r for _, _, r in results))
    return int(bool(failed))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]))
    else:
        try:
            sys.exit(main())
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            sys.exit(f"FAIL discovery: {exc}")
