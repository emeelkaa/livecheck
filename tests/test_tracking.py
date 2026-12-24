"""Tests for livecheck.tracking (skipped where MLflow isn't installed)."""

from pathlib import Path

import pytest

pytest.importorskip("mlflow")

from livecheck.tracking import MlflowTracker  # noqa: E402


def make_tracker(tmp_path: Path, local_dir: str = "local") -> MlflowTracker:
    return MlflowTracker(
        "test-experiment",
        local_db=tmp_path / local_dir / "mlflow.db",
        artifact_dir=tmp_path / "artifacts",
        backup_db=tmp_path / "drive" / "mlflow.db",
    )


def test_run_logs_params_metrics_and_artifacts(tmp_path: Path) -> None:
    tracker = make_tracker(tmp_path)
    run_id = tracker.start_run("resnet18_seed42", {"model": "resnet18", "epochs": 10})
    tracker.log_metrics(run_id, {"val_auc": 0.9, "train_loss": 0.5}, step=0)
    tracker.log_metrics(run_id, {"val_auc": 0.95, "train_loss": 0.3}, step=1)
    (tmp_path / "history.csv").write_text("epoch,val_auc\n0,0.9\n")
    tracker.log_artifact(run_id, tmp_path / "history.csv")
    tracker.end_run(run_id)

    run = tracker.client.get_run(run_id)
    assert run.data.params == {"model": "resnet18", "epochs": "10"}
    assert run.data.metrics["val_auc"] == 0.95
    assert [m.value for m in tracker.client.get_metric_history(run_id, "val_auc")] == [0.9, 0.95]
    assert run.info.status == "FINISHED"
    assert [a.path for a in tracker.client.list_artifacts(run_id)] == ["history.csv"]


def test_backup_restores_runs_after_local_disk_is_wiped(tmp_path: Path) -> None:
    tracker = make_tracker(tmp_path)
    run_id = tracker.start_run("mobilenet_seed42", {"model": "mobilenet_v3_large"})
    tracker.log_metrics(run_id, {"val_auc": 0.99}, step=0)
    assert (tmp_path / "drive" / "mlflow.db").exists()

    restored = make_tracker(tmp_path, local_dir="fresh_local")  # a fresh runtime: empty local disk
    assert restored.experiment_id == tracker.experiment_id
    assert restored.client.get_run(run_id).data.metrics["val_auc"] == 0.99

    restored.start_run("mobilenet_seed42", {}, run_id=run_id)  # resume the same run
    restored.log_metrics(run_id, {"val_auc": 0.995}, step=1)
    assert len(restored.client.get_metric_history(run_id, "val_auc")) == 2