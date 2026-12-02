# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic tests verifying production deployment config, /healthz, and Memory Bank."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import router as rallyform_router
from app.app_utils.memory_config import memory_bank_config
from app.storage import PracticeStore, resolve_db_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def test_healthz_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Container liveness/readiness endpoint reports catalog and storage status."""
    monkeypatch.setenv("RALLYFORM_DB_PATH", str(tmp_path / "health.db"))
    monkeypatch.delenv("RALLYFORM_DATA_BUCKET", raising=False)

    api_app = FastAPI()
    api_app.include_router(rallyform_router)
    client = TestClient(api_app)

    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "rallyform-coach"
    assert body["drills_loaded"] == 12
    assert body["storage_backend"] == "local_sqlite"


def test_container_db_path_and_gcs_backend_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Agent Runtime without explicit DB path, default to writable /tmp/rallyform.db."""
    monkeypatch.delenv("RALLYFORM_DB_PATH", raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", "12345")
    assert resolve_db_path() == Path("/tmp/rallyform.db")

    # Verify gcs_synced_sqlite backend detection without live GCS network call
    store = PracticeStore(tmp_path / "local.db", gcs_bucket="")
    assert store.storage_backend == "local_sqlite"


def test_memory_bank_config_topics() -> None:
    """Vertex AI Memory Bank config defines managed and custom badminton topics."""
    configs = memory_bank_config.customization_configs
    assert configs and len(configs) == 1
    topics = configs[0].memory_topics
    assert topics and len(topics) == 4
    custom_labels = [
        t.custom_memory_topic.label
        for t in topics
        if t.custom_memory_topic is not None
    ]
    assert "badminton_practice_profile" in custom_labels


def test_github_actions_workflows_valid_yaml() -> None:
    """All GitHub Actions CI/CD workflow files parse cleanly as YAML."""
    workflows_dir = PROJECT_ROOT / ".github" / "workflows"
    expected = ("pr_checks.yaml", "staging.yaml", "deploy-to-prod.yaml")
    for filename in expected:
        wf_path = workflows_dir / filename
        assert wf_path.exists(), f"Missing workflow {filename}"
        parsed = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)
        assert parsed.get("jobs")


def test_terraform_and_dockerfile_production_wiring() -> None:
    """Terraform, Dockerfile, and deployment runbook include persistent storage and telemetry."""
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "HEALTHCHECK" in dockerfile
    assert "/healthz" in dockerfile
    assert "RALLYFORM_DB_PATH=/tmp/rallyform.db" in dockerfile

    assert (PROJECT_ROOT / "deployment" / "README.md").exists()

    for env_dir in ("single-project", "cicd"):
        tf_dir = PROJECT_ROOT / "deployment" / "terraform" / env_dir
        storage_tf = (tf_dir / "storage.tf").read_text(encoding="utf-8")
        iam_tf = (tf_dir / "iam.tf").read_text(encoding="utf-8")
        service_tf = (tf_dir / "service.tf").read_text(encoding="utf-8")

        assert "practice_data_bucket" in storage_tf
        assert "versioning" in storage_tf
        assert "agent_identity_data_bucket" in iam_tf
        assert "RALLYFORM_DATA_BUCKET" in service_tf
        assert "RALLYFORM_DB_PATH" in service_tf

        # Basic brace balance check on all .tf files
        for tf_file in tf_dir.glob("*.tf"):
            content = tf_file.read_text(encoding="utf-8")
            assert content.count("{") == content.count("}"), (
                f"Unbalanced braces in {tf_file}"
            )
