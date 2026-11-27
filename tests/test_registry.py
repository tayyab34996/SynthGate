from pathlib import Path

from synthgate.registry import (
    ComparisonResult,
    compare_candidate,
    promote_candidate,
    rollback_model,
    run_promotion_demo,
)
from synthgate.release import list_releases


def _evaluation(stability: float, scenario_error: float, copy_rate: float) -> dict[str, object]:
    return {
        "stability": {"stability_score": stability},
        "scenario_target_error": scenario_error,
        "similarity_risk_indicators": {"training_exact_copy_rate": copy_rate},
    }


def test_candidate_is_approved_when_metrics_do_not_regress() -> None:
    approved = _evaluation(0.70, 0.01, 0.01)
    candidate = _evaluation(0.69, 0.01, 0.01)

    result = compare_candidate(candidate, approved)

    assert result.passed
    assert "meets" in result.reason


def test_candidate_is_blocked_when_stability_regresses() -> None:
    approved = _evaluation(0.70, 0.01, 0.01)
    candidate = _evaluation(0.60, 0.01, 0.01)

    result = compare_candidate(candidate, approved)

    assert not result.passed
    assert "stability" in result.reason


def test_candidate_is_blocked_when_scenario_error_increases() -> None:
    approved = _evaluation(0.70, 0.01, 0.01)
    candidate = _evaluation(0.70, 0.05, 0.01)

    result = compare_candidate(candidate, approved)

    assert not result.passed
    assert "scenario" in result.reason


def test_candidate_is_blocked_when_exact_copy_risk_increases() -> None:
    approved = _evaluation(0.70, 0.01, 0.01)
    candidate = _evaluation(0.70, 0.01, 0.05)

    result = compare_candidate(candidate, approved)

    assert not result.passed
    assert "exact-copy" in result.reason


class FakeClient:
    def __init__(self) -> None:
        self.aliases: dict[str, str] = {}

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
        self.aliases[f"{name}:{alias}"] = version


def test_promotion_updates_approved_alias_after_passed_comparison() -> None:
    client = FakeClient()
    comparison = ComparisonResult(True, "Candidate meets thresholds.", 0.70, 0.70)

    result = promote_candidate(client, "SynthGate-CTGAN", "2", comparison)

    assert result["decision"] == "PROMOTED"
    assert client.aliases["SynthGate-CTGAN:approved"] == "2"


def test_promotion_blocks_failed_comparison() -> None:
    client = FakeClient()
    comparison = ComparisonResult(False, "Candidate stability regressed.", 0.60, 0.70)

    try:
        promote_candidate(client, "SynthGate-CTGAN", "2", comparison)
        raise AssertionError("Failed comparison should block promotion")
    except RuntimeError as error:
        assert "stability" in str(error)


def test_rollback_repoints_approved_alias() -> None:
    client = FakeClient()

    result = rollback_model(client, "SynthGate-CTGAN", "1")

    assert result["decision"] == "ROLLED_BACK"
    assert client.aliases["SynthGate-CTGAN:approved"] == "1"


def test_promotion_demo_blocks_degraded_and_rolls_back() -> None:
    demo = run_promotion_demo()

    assert demo["blocked_degraded_candidate"]["decision"] == "BLOCKED"
    assert demo["promoted_candidate"]["decision"] == "PROMOTED"
    assert demo["rollback"]["decision"] == "ROLLED_BACK"


def test_list_releases_returns_newest_first(tmp_path: Path) -> None:
    older = tmp_path / "20260101T000000_0000-ctgan-normal_operations"
    newer = tmp_path / "20260102T000000_0000-ctgan-normal_operations"
    older.mkdir()
    newer.mkdir()
    (older / "manifest.json").write_text('{"release_id": "older"}', encoding="utf-8")
    (newer / "manifest.json").write_text('{"release_id": "newer"}', encoding="utf-8")

    manifests = list_releases(tmp_path)

    assert [item["release_id"] for item in manifests] == ["newer", "older"]
