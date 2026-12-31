"""Tests for the run CLI: stage order, stop at the first failure, dry run."""
import pytest

from boreas_cosmos_diffusion import run

EXPECTED_RUN_KEYS = [
    "shared/stage1/s1000",
    "snow/sim-adj/s1000",
    "snow/sim/s1000",
    "snow/sim-adj-real5/s1000",
    "snow/sim-adj-real10/s1000",
]
TRAIN_MODULE = "boreas_cosmos_diffusion.train"
SELECT_MODULE = "boreas_cosmos_diffusion.select_checkpoint"


@pytest.fixture(autouse=True)
def no_training_data(monkeypatch):
    """The stage-2 row check needs built datasets; tests/test_training_data_contract.py covers it."""
    monkeypatch.setattr(run, "check_stage2_rows", lambda run_specs: [])


def recorder(started, failing_call_number=None):
    """Injected runner that records (module, run key) and fails on the given 1-based call."""
    def run_one(argv):
        assert argv[1] == "-m" and argv[3] == "--run-key"
        started.append((argv[2], argv[4]))
        return 1 if len(started) == failing_call_number else 0

    return run_one


def test_each_run_trains_then_selects_before_the_next_run():
    started = []
    assert run.main(["--runs", "*"], runner=recorder(started)) == 0
    assert started == [(module, run_key) for run_key in EXPECTED_RUN_KEYS for module in (TRAIN_MODULE, SELECT_MODULE)]


def test_first_failure_stops_everything():
    started = []
    assert run.main(["--runs", "*"], runner=recorder(started, failing_call_number=2)) == 1
    assert started == [(TRAIN_MODULE, "shared/stage1/s1000"), (SELECT_MODULE, "shared/stage1/s1000")]


def test_dry_run_prints_the_commands_in_order_and_runs_nothing(capsys):
    started = []
    assert run.main(["--runs", "*", "--dry-run"], runner=recorder(started)) == 0
    assert started == []
    printed = capsys.readouterr().out.splitlines()
    assert [line.split("\t")[0] for line in printed] == [run_key for run_key in EXPECTED_RUN_KEYS for _ in range(2)]
    assert TRAIN_MODULE in printed[0] and SELECT_MODULE in printed[1]


def test_unknown_stage_is_refused():
    with pytest.raises(SystemExit):
        run.main(["--runs", "*", "--stages", "materialize"], runner=recorder([]))
