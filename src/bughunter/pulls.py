"""Prepare review files locally and optionally publish a single commit to an owned fork."""

import hashlib
from collections.abc import Callable

from github import Auth, Github, GithubException, InputGitTreeElement, UnknownObjectException
from github.Repository import Repository
from requests import RequestException

from bughunter.analysis.python import Function, Project
from bughunter.config import Settings
from bughunter.logging import RunLog
from bughunter.repair import apply_patch
from bughunter.state import HuntState


class PublishError(RuntimeError):
    """The destination or branch could not be safely used."""


def _blob(content: str) -> str:
    raw = content.encode()
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()


def _check_tree(repo: Repository, sha: str, files: dict[str, str], test_path: str) -> None:
    tree = repo.get_git_tree(sha, recursive=True)
    if tree.truncated:
        raise PublishError("Cannot verify a truncated fork tree.")
    remote = {}
    for entry in tree.tree:
        if entry.path.casefold() == test_path.casefold():
            raise PublishError("The regression test path already exists.")
        if entry.path.endswith(".py"):
            if entry.mode != "100644" or entry.type != "blob":
                raise PublishError("Expected regular Python files in the fork.")
            remote[entry.path] = entry.sha
    if remote != {path: _blob(source) for path, source in files.items()}:
        raise PublishError("The fork's Python files differ from the tested snapshot.")


def _publish(
    api: Github,
    fork: str,
    branch: str,
    title: str,
    body: str,
    files: dict[str, str],
    changes: dict[str, str],
    approve: Callable[[str], bool],
    remaining: Callable[[], float],
) -> str:
    user = api.get_user()
    repo = api.get_repo(fork)
    if not repo.fork or repo.owner.id != user.id or repo.full_name.casefold() != fork.casefold():
        raise PublishError("Only a fork owned by the authenticated account is allowed.")
    base = repo.default_branch
    parent = repo.get_git_commit(repo.get_branch(base).commit.sha)
    test_path = next(path for path in changes if path not in files)
    _check_tree(repo, parent.tree.sha, files, test_path)
    remaining()
    if not approve(f"Publish {branch} to {fork} against {base}?\n{body}"):
        return "declined"
    remaining()
    try:
        ref = repo.get_git_ref("heads/" + branch)
    except UnknownObjectException as error:
        if error.status != 404:
            raise
        ref = None
    # On resume never overwrite a branch or open a second PR.
    if ref is not None:
        saved = repo.get_git_commit(ref.object.sha)
        if [p.sha for p in saved.parents] != [parent.sha]:
            raise PublishError("The review branch has an unexpected parent.")
        compared = repo.compare(parent.sha, saved.sha)
        if {f.filename: f.sha for f in compared.files} != {
            name: _blob(text) for name, text in changes.items()
        }:
            raise PublishError("The review branch contains different changes.")
        for pull in repo.get_pulls(state="all", head=f"{user.login}:{branch}", base=base):
            return pull.html_url
    else:
        entries = [
            InputGitTreeElement(path, "100644", "blob", content=source)
            for path, source in changes.items()
        ]
        remaining()
        tree = repo.create_git_tree(entries, parent.tree)
        remaining()
        commit = repo.create_git_commit(title, tree, [parent])
        remaining()
        repo.create_git_ref(f"refs/heads/{branch}", commit.sha)
    remaining()
    return repo.create_pull(title=title, body=body, base=base, head=branch).html_url


def review(
    state: HuntState,
    project: Project,
    target: Function,
    log: RunLog,
    settings: Settings,
    publish: bool,
    approve: Callable[[str], bool] | None,
    remaining: Callable[[], float],
) -> None:
    """Write a dry-run preview before any optional network or branch operation."""
    assert state.hypothesis and state.source and state.diff and state.baseline
    assert state.verdict and state.verdict.label == "likely_bug" and state.checks[-1].passed
    hypothesis = state.hypothesis
    key = hashlib.sha256(target.function_id.encode()).hexdigest()[:12]
    branch = f"bughunter/{log.run_id}-{key}"
    test_path = f"test_bughunter_{key}.py"
    if any(name.casefold() == test_path.casefold() for name in project.files):
        raise PublishError("The regression test path already exists.")
    fixed = apply_patch(project.files[target.path], target, state.diff)
    title = f"Fix {target.qualified_name} and add a regression test"
    body = (
        f"## Summary\n\n{hypothesis.suspected_bug}\n\n"
        f"Expected {hypothesis.expected_behavior} for input {hypothesis.trigger_input} "
        f"({hypothesis.expected_behavior_source}). "
        f"Model confidence {hypothesis.confidence:.0%}.\n\n"
        f"Observed before repair — {state.verdict.actual or 'unexpected return value'}. "
        f"The assertion failed in {len(state.verdict.runs)} isolated runs.\n\n"
        f"## Failing test\n\n~~~python\n{state.source.rstrip()}\n~~~\n\n"
        f"## Repair\n\n~~~diff\n{state.diff.rstrip()}\n~~~\n\n"
        f"## Verification\n\nNew test passed. All {len(state.baseline)} existing pytest "
        f"outcomes matched the baseline. Run {log.run_id}.\n"
    )
    preview = f"# {title}\n\nBranch {branch}\n\n{body}"
    if log.redact(preview) != preview or log.redact(fixed) != fixed:
        raise PublishError("Configured credential detected. Review files withheld.")
    directory = log.directory / key
    directory.mkdir(exist_ok=True)
    for name, text in (("pr.md", preview), ("fix.diff", state.diff), (test_path, state.source)):
        (directory / name).write_text(text.rstrip("\n") + "\n", encoding="utf-8", newline="\n")
    state.preview = f"{key}/pr.md"
    state.publication = "dry_run"
    if not publish:
        return
    token, fork = settings.github_token, settings.pull.fork
    if not token or not fork:
        raise PublishError("Publishing requires an explicit fork and BUGHUNTER_GITHUB_TOKEN.")
    if settings.pull.require_approval and approve is None:
        raise PublishError("Publishing requires interactive approval.")
    try:
        with Github(auth=Auth.Token(token.get_secret_value()), retry=0) as api:
            state.publication = _publish(
                api,
                fork,
                branch,
                title,
                body,
                project.files,
                {target.path: fixed, test_path: state.source.rstrip("\n") + "\n"},
                approve if settings.pull.require_approval and approve else lambda _: True,
                remaining,
            )
    except (GithubException, RequestException):
        raise PublishError("GitHub request failed. Check fork access and resume the run.") from None
