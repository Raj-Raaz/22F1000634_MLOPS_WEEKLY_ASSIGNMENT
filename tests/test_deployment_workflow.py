from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_deployment_uses_repository_dvc_remote():
    workflow = (ROOT / ".github" / "workflows" / "cd.yml").read_text()
    dvc_config = (ROOT / ".dvc" / "config").read_text()

    assert "dvc pull --remote gcsremote" in workflow
    assert "dvc remote add" not in workflow
    assert 'url = gs://iitm-mlops-22f1000634/dvc-storage' in dvc_config
