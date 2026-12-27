from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from github import UnknownObjectException

from bughunter.config import load_settings
from bughunter.pulls import PublishError, _blob, _publish

FILES = {"demo.py": "original\n"}
CHANGES = {"demo.py": "verified\n", "test_new.py": "test\n"}


@pytest.fixture
def api() -> MagicMock:
    client = MagicMock()
    client.get_user.return_value = SimpleNamespace(id=10, login="me")
    repo = client.get_repo.return_value
    repo.owner.id = 10
    repo.full_name = "me/fork"
    repo.default_branch = "main"
    repo.fork = True
    tree = repo.get_git_tree.return_value
    tree.truncated = False
    tree.tree = [
        SimpleNamespace(path="demo.py", sha=_blob("original\n"), type="blob", mode="100644")
    ]
    repo.get_git_ref.side_effect = UnknownObjectException(404, {}, None)
    repo.create_pull.return_value.html_url = "review"
    return client


def publish(api: MagicMock, approved: bool = True) -> str:
    return _publish(
        api,
        "me/fork",
        "bughunter/demo",
        "Title",
        "Body",
        FILES,
        CHANGES,
        lambda _: approved,
        lambda: 10,
    )


@pytest.mark.parametrize(
    "invalid", ["unowned", "upstream", "redirect", "changed", "truncated", "exists"]
)
def test_wrong_destination_or_source_rejected_before_push(api: MagicMock, invalid: str) -> None:
    repo = api.get_repo.return_value
    tree = repo.get_git_tree.return_value
    if invalid == "unowned":
        repo.owner.id = 11
    elif invalid == "upstream":
        repo.fork = False
    elif invalid == "redirect":
        repo.full_name = "other/fork"
    elif invalid == "changed":
        tree.tree[0].sha = "new revision"
    elif invalid == "exists":
        tree.tree.append(SimpleNamespace(path="test_new.py"))
    else:
        tree.truncated = True
    with pytest.raises(PublishError):
        publish(api)
    repo.create_git_tree.assert_not_called()
    repo.create_git_ref.assert_not_called()
    repo.create_pull.assert_not_called()


def test_decline_and_publish_single_commit(api: MagicMock) -> None:
    repo = api.get_repo.return_value
    assert publish(api, False) == "declined"
    repo.create_git_tree.assert_not_called()
    assert publish(api) == "review"
    entries = repo.create_git_tree.call_args.args[0]
    assert {entry._identity["path"]: entry._identity["content"] for entry in entries} == CHANGES
    repo.create_git_commit.assert_called_once()
    repo.create_git_ref.assert_called_once_with(
        "refs/heads/bughunter/demo", repo.create_git_commit.return_value.sha
    )
    repo.create_pull.assert_called_once_with(
        title="Title", body="Body", base="main", head="bughunter/demo"
    )


def test_resume_checks_branch_and_does_not_duplicate_pr(api: MagicMock) -> None:
    repo = api.get_repo.return_value
    repo.get_git_ref.side_effect = None
    with pytest.raises(PublishError):
        publish(api)
    parent = repo.get_git_commit.return_value
    parent.parents = [parent]
    repo.compare.return_value.files = [
        SimpleNamespace(filename=path, sha=_blob(text)) for path, text in CHANGES.items()
    ]
    repo.get_pulls.return_value = [SimpleNamespace(html_url="existing")]
    assert publish(api) == "existing"
    repo.create_git_ref.assert_not_called()
    repo.create_pull.assert_not_called()


def test_token_is_excluded_and_approval_defaults_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUGHUNTER_LLM__MODEL", "fixture")
    monkeypatch.setenv("BUGHUNTER_GITHUB_TOKEN", "sensitive")
    settings = load_settings(env_file=tmp_path / ".env")
    assert settings.github_token and settings.pull.require_approval
    assert "sensitive" not in settings.model_dump_json()
    config = tmp_path / "settings.toml"
    config.write_text('BUGHUNTER_GITHUB_TOKEN="sensitive"')
    with pytest.raises(ValueError, match="environment"):
        load_settings(config)
