"""Experiment tracking with MLflow.

The SQLite tracking database lives on fast local disk and is copied to a backup path (on Drive) after every
write, so it survives Colab resets. Artifacts are written straight to the artifact folder.
"""

import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient


class MlflowTracker:
    """Create, resume and log MLflow runs by run ID (no global 'active run' state)."""

    def __init__(self, experiment: str, local_db: Path, artifact_dir: Path, backup_db: Path | None = None) -> None:
        self.local_db = local_db
        self.backup_db = backup_db
        local_db.parent.mkdir(parents=True, exist_ok=True)
        if backup_db is not None and backup_db.exists() and not local_db.exists():
            shutil.copy(backup_db, local_db)  # restore after a Colab reset

        self.tracking_uri = f"sqlite:///{local_db}"
        mlflow.set_tracking_uri(self.tracking_uri)
        self.client = MlflowClient(tracking_uri=self.tracking_uri)
        existing = self.client.get_experiment_by_name(experiment)
        if existing is not None:
            self.experiment_id = existing.experiment_id
        else:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            self.experiment_id = self.client.create_experiment(experiment, artifact_location=artifact_dir.as_uri())
        self._backup()

    def start_run(self, run_name: str, params: dict[str, object], run_id: str | None = None) -> str:
        """Create a run and log its parameters, or continue an existing run; returns the run ID."""
        if run_id is None:
            run_id = self.client.create_run(self.experiment_id, run_name=run_name).info.run_id
            for key, value in params.items():
                self.client.log_param(run_id, key, value)
        else:
            self.client.update_run(run_id, status="RUNNING")
        self._backup()
        return run_id

    def log_metrics(self, run_id: str, metrics: dict[str, float], step: int = 0) -> None:
        """Log a set of metrics at one step (e.g. an epoch)."""
        for key, value in metrics.items():
            self.client.log_metric(run_id, key, float(value), step=step)
        self._backup()

    def log_artifact(self, run_id: str, path: Path) -> None:
        """Copy a file (checkpoint, CSV table, figure) into the run's artifacts."""
        self.client.log_artifact(run_id, str(path))

    def end_run(self, run_id: str) -> None:
        """Mark a run as finished."""
        self.client.set_terminated(run_id, status="FINISHED")
        self._backup()

    def _backup(self) -> None:
        """Copy the database to the backup path via a temporary file, so the backup is never half-written."""
        if self.backup_db is None:
            return
        self.backup_db.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.backup_db.with_suffix(".tmp")
        shutil.copy(self.local_db, tmp_path)
        tmp_path.replace(self.backup_db)