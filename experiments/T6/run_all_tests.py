"""Run the complete T6 unittest suite and save a machine-readable result."""
from __future__ import annotations
import json
import unittest
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
loader = unittest.TestLoader()
suite = loader.discover(str(ROOT / "tests" / "T6"))
stream = StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)

summary = {
    "stage": "T6.6 Unit Test Consolidation",
    "tests_run": result.testsRun,
    "failures": len(result.failures),
    "errors": len(result.errors),
    "skipped": len(result.skipped),
    "expected_failures": len(result.expectedFailures),
    "unexpected_successes": len(result.unexpectedSuccesses),
    "successful": result.wasSuccessful(),
    "details": stream.getvalue(),
}
out = ROOT / "outputs" / "T6" / "metrics" / "t6_6_unit_test_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
if not result.wasSuccessful():
    raise SystemExit(1)
