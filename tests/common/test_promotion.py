from common.promotion import ModelInfo, decide


def model(version, **metrics):
    return ModelInfo(str(version), metrics)


def test_better_staging_is_promoted_automatically():
    d = decide(model(5, test_macro_f1=0.40), model(4, test_macro_f1=0.39), 0)

    assert d.auto
    assert "test_macro_f1" in d.reason


def test_gain_must_be_above_the_margin():
    # 0.004 better is not enough: production stays
    d = decide(model(5, test_macro_f1=0.394), model(4, test_macro_f1=0.39), 0)

    assert not d.auto


def test_worse_staging_keeps_production():
    assert not decide(model(5, macro_f1=0.30), model(4, macro_f1=0.36), 0).auto


def test_active_alert_blocks_automatic_promotion():
    d = decide(model(5, test_macro_f1=0.50), model(4, test_macro_f1=0.30), 2)

    assert not d.auto
    assert "2 active alert" in d.reason


def test_without_alertmanager_alerts_are_skipped_and_said_so():
    d = decide(model(5, test_macro_f1=0.50), model(4, test_macro_f1=0.30), None)

    assert d.auto
    assert "alerts not checked" in d.reason


def test_test_metric_is_preferred_when_both_runs_have_it():
    # Better on validation, worse on test: the test set decides
    staging = model(5, test_macro_f1=0.30, macro_f1=0.50)
    production = model(4, test_macro_f1=0.40, macro_f1=0.30)

    d = decide(staging, production, 0)

    assert not d.auto
    assert "test_macro_f1" in d.reason


def test_falls_back_to_macro_f1_until_runs_log_test_metrics():
    d = decide(model(5, macro_f1=0.40), model(4, macro_f1=0.30), 0)

    assert d.auto
    assert d.reason.startswith("macro_f1")


def test_no_common_metric_keeps_production():
    assert not decide(model(5, test_macro_f1=0.5), model(4, macro_f1=0.3), 0).auto


def test_same_model_version_is_promoted_automatically():
    # Only the API code or the image changed; the contract tests were the check
    d = decide(model(4, macro_f1=0.36), model(4, macro_f1=0.36), 0)

    assert d.auto
    assert "same model" in d.reason


def test_first_model_is_promoted_automatically():
    assert decide(model(1, macro_f1=0.36), None, None).auto


class FakeClient:
    """Registry with version 4 in production and 5 under staging."""

    def __init__(self):
        self.versions = {"4": ("run-4", 0.36), "5": ("run-5", 0.40)}
        self.aliases = {"production": "4", "staging": "5"}

    def _mv(self, version):
        run_id, _ = self.versions[version]
        return type("MV", (), {"version": version, "run_id": run_id})

    def get_model_version(self, name, version):
        return self._mv(version)

    def get_model_version_by_alias(self, name, alias):
        return self._mv(self.aliases[alias])

    def get_run(self, run_id):
        f1 = {r: m for r, m in self.versions.values()}[run_id]
        return type("Run", (), {"data": type("D", (), {"metrics": {"macro_f1": f1}})})


def test_candidate_version_wins_over_the_alias():
    # The image was built with production's model (a code change) while
    # @staging already points at a newer one: compare the one in the image
    from common.promotion import model_info

    client = FakeClient()

    assert model_info(client, "m", alias="staging", version="4").version == "4"
    assert model_info(client, "m", alias="staging").version == "5"
    same = decide(
        model_info(client, "m", alias="staging", version="4"),
        model_info(client, "m", alias="production"),
        None,
    )
    assert same.auto and "same model" in same.reason
