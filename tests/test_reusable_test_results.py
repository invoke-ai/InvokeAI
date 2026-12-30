"""scripts/reusable_test_results.py reuses a job's tests only when the latest trusted run on identical content passed."""

import importlib.util
import itertools
import json
import re
import sys
import urllib.error
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.platform_independent

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "reusable_test_results.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "python-tests.yml"

spec = importlib.util.spec_from_file_location("reusable_test_results", SCRIPT)
assert spec is not None and spec.loader is not None
reusable_test_results = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reusable_test_results
spec.loader.exec_module(reusable_test_results)

REPO = "invoke-ai/InvokeAI"
API = "https://api.github.com/"
NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
T0 = "2026-12-10T10:00:00Z"
T1 = "2026-12-10T11:00:00Z"
OLD = "2026-12-03T12:00:00Z"

MAIN = "1" * 40  # B, the queue's base
HEAD = "2" * 40  # H, the pull request head
QUEUE = "3" * 40  # M, the queue commit
MERGE = "4" * 40  # C, the pull request's test merge of H onto B
TREE = "5" * 40  # T, the tree of M and C
OTHER = "6" * 40
ATTEMPT = "7" * 40  # an earlier queue commit of the same entry on the same base
QUEUE_BRANCH = f"gh-readonly-queue/main/pr-10559-{MAIN}"
BRANCH = f"refs/heads/{QUEUE_BRANCH}"  # github.event.merge_group.head_ref
HEAD_REPO = "fork/InvokeAI"
HEAD_REF = "fix-model"
LABEL = "fork:fix-model"
HEAD_REPO_ID = 501
PULL_CREATED = "2026-12-09T00:00:00Z"

LINUX = "py3.12: linux-cpu"
WINDOWS = "py3.12: windows-cpu"
FFMPEG = "py3.12: windows-ffmpeg"
MYSQL = "py3.12: linux-mysql"
MARIADB = "py3.12: linux-mariadb"
JOBS = [LINUX, WINDOWS]
LINUX_URL = f"https://github.com/{REPO}/actions/runs/1/job/11"
WINDOWS_URL = f"https://github.com/{REPO}/actions/runs/1/job/12"
NEWER_LINUX_URL = f"https://github.com/{REPO}/actions/runs/3/job/31"
ATTEMPT_LINUX_URL = f"https://github.com/{REPO}/actions/runs/8/job/81"
QUEUE_LINUX_URL = f"https://github.com/{REPO}/actions/runs/2/job/21"


def query_path(path: str, **query: str) -> str:
    return f"{path}?{urllib.parse.urlencode(sorted(query.items()))}"


RUNS = f"repos/{REPO}/actions/workflows/python-tests.yml/runs"
PR_RUNS = query_path(RUNS, event="pull_request", head_sha=HEAD)
QUEUE_RUNS_BY_BRANCH = query_path(RUNS, branch=QUEUE_BRANCH, event="merge_group")
QUEUE_RUNS_BY_SHA = query_path(RUNS, event="merge_group", head_sha=QUEUE)
PULL = f"repos/{REPO}/pulls/10559"
SAME_LABEL = query_path(f"repos/{REPO}/pulls", head=LABEL, state="all")
EVENTS = f"repos/{REPO}/issues/10559/events"


def commit_path(sha: str) -> str:
    return f"repos/{REPO}/git/commits/{sha}"


def jobs_path(run_id: int) -> str:
    return f"repos/{REPO}/actions/runs/{run_id}/jobs?filter=all"


def commit(tree: str, *parents: str) -> dict:
    return {"tree": {"sha": tree}, "parents": [{"sha": p} for p in parents]}


def pr_run(
    run_id: int,
    head_sha=HEAD,
    repo_id=HEAD_REPO_ID,
    branch=HEAD_REF,
    event="pull_request",
    created="2026-12-10T09:00:00Z",
) -> dict:
    return {
        "id": run_id,
        "event": event,
        "head_sha": head_sha,
        "head_branch": branch,
        "head_repository": {"id": repo_id, "full_name": HEAD_REPO},
        "created_at": created,
    }


def queue_run(run_id: int, head_sha: str, branch=QUEUE_BRANCH) -> dict:
    return {"id": run_id, "event": "merge_group", "head_sha": head_sha, "head_branch": branch}


def runs(*items: dict) -> dict:
    return {"workflow_runs": list(items)}


def job(name, url, tested=MERGE, conclusion="success", step="success", completed=T0, step_name=None) -> dict:
    steps = [{"name": "checkout", "conclusion": "success"}]
    if step != "absent":
        steps.append({"name": step_name or f"run pytest on {tested}", "conclusion": step})
    return {"name": name, "html_url": url, "conclusion": conclusion, "completed_at": completed, "steps": steps}


def pending(name: str) -> dict:
    return job(name, "https://github.com/x/pending", step="absent", conclusion=None, completed=None)


def pr_world() -> dict:
    """A merge group whose pull request run tested the identical tree on the identical base."""
    return {
        commit_path(QUEUE): commit(TREE, MAIN),
        commit_path(MERGE): commit(TREE, MAIN, HEAD),
        PULL: {
            "base": {"ref": "main"},
            "head": {
                "sha": HEAD,
                "ref": HEAD_REF,
                "label": LABEL,
                "repo": {"id": HEAD_REPO_ID, "full_name": HEAD_REPO},
            },
            "created_at": PULL_CREATED,
        },
        SAME_LABEL: [{"number": 10559, "head": {"label": LABEL}}],
        EVENTS: [{"event": "labeled"}, {"event": "head_ref_force_pushed"}],
        PR_RUNS: runs(pr_run(1)),
        jobs_path(1): {"jobs": [job(LINUX, LINUX_URL), job(WINDOWS, WINDOWS_URL), job(FFMPEG, "https://github.com/f")]},
        # The merge group's own run, still waiting on the lookup.
        QUEUE_RUNS_BY_BRANCH: runs(queue_run(9, QUEUE)),
        jobs_path(9): {"jobs": [pending(LINUX), pending(WINDOWS)]},
    }


def push_world() -> dict:
    """The push of M to main: the queue tested linux itself and reused windows from the pull request."""
    world = pr_world()
    world[QUEUE_RUNS_BY_SHA] = world[QUEUE_RUNS_BY_BRANCH] = runs(queue_run(2, QUEUE))
    world[jobs_path(2)] = {
        "jobs": [
            job(LINUX, QUEUE_LINUX_URL, tested=QUEUE, completed=T1),
            job(WINDOWS, "x", tested=QUEUE, step="skipped"),
        ]
    }
    return world


class Paged:
    def __init__(self, payload, next_url: str):
        self.payload = payload
        self.next_url = next_url


class FakeGitHub:
    """Answers GET requests from a mapping of API path (query sorted, per_page dropped) or full URL to payload."""

    def __init__(self, world: dict):
        self.world = world

    def __call__(self, url: str):
        key = url
        if url.startswith(API):
            parts = urllib.parse.urlsplit(url[len(API) :])
            query = sorted((k, v) for k, v in urllib.parse.parse_qsl(parts.query) if k != "per_page")
            key = parts.path + (f"?{urllib.parse.urlencode(query)}" if query else "")
        answer = self.world.get(key, urllib.error.HTTPError(url, 404, "Not Found", None, None))
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, Paged):
            return answer.payload, answer.next_url
        return answer, None


def lookup(monkeypatch, tmp_path, world: dict, branch: str | None, jobs=json.dumps(JOBS)) -> dict:
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GITHUB_SHA", QUEUE)
    monkeypatch.setenv("WORKFLOW", "python-tests.yml")
    monkeypatch.setenv("QUEUE_BRANCH", branch or "")
    monkeypatch.setenv("JOBS", jobs)
    assert reusable_test_results.main(get=FakeGitHub(world), now=NOW) == 0
    (line,) = output.read_text().splitlines()
    name, _, value = line.partition("=")
    assert name == "verified"
    return json.loads(value)


BOTH = {LINUX: LINUX_URL, WINDOWS: WINDOWS_URL}
ONLY_WINDOWS = {WINDOWS: WINDOWS_URL}
RATE_LIMITED = urllib.error.HTTPError("u", 403, "rate limit exceeded", None, None)


def set_path(path: str, value):
    return lambda w: w.update({path: value})


def linux_jobs(*linux: dict) -> dict:
    return {jobs_path(1): {"jobs": [*linux, job(WINDOWS, WINDOWS_URL)]}}


def with_linux(*linux: dict):
    return lambda w: w.update(linux_jobs(*linux))


def update_pull(part: str, **values):
    return lambda w: w[PULL][part].update(values)


def earlier_attempt(tree: str, linux: dict):
    """An earlier queue attempt of the same entry on the same base, run 8 on commit ATTEMPT."""
    return lambda w: w.update(
        {
            QUEUE_RUNS_BY_BRANCH: runs(queue_run(9, QUEUE), queue_run(8, ATTEMPT)),
            commit_path(ATTEMPT): commit(tree, MAIN),
            jobs_path(8): {"jobs": [linux]},
        }
    )


MERGE_GROUP_SCENARIOS = [
    ("identical tree and base", lambda w: None, BOTH),
    ("base advanced", set_path(commit_path(MERGE), commit(TREE, OTHER, HEAD)), {}),
    ("tree differs", set_path(commit_path(MERGE), commit(OTHER, MAIN, HEAD)), {}),
    ("queue commit not on the named base", set_path(commit_path(QUEUE), commit(TREE, OTHER)), {}),
    ("pull request updated since its run", update_pull("head", sha=OTHER), {}),
    ("pull request retargeted", set_path(EVENTS, [{"event": "base_ref_changed"}]), {}),
    ("base changed automatically", set_path(EVENTS, [{"event": "automatic_base_change_succeeded"}]), {}),
    ("pull request targets another base", update_pull("base", ref="release"), {}),
    ("head repository deleted", update_pull("head", repo=None), {}),
    (
        "a second pull request from the same head",
        set_path(SAME_LABEL, [{"number": 10559, "head": {"label": LABEL}}, {"number": 9, "head": {"label": LABEL}}]),
        {},
    ),
    (
        "head filter ignored",
        set_path(SAME_LABEL, [{"number": 10559, "head": {"label": LABEL}}, {"number": 9, "head": {"label": "x:y"}}]),
        {},
    ),
    ("no pull request for the head label", set_path(SAME_LABEL, []), {}),
    (
        "runs from a re-created fork of the same name or another branch",
        set_path(PR_RUNS, runs(pr_run(1, repo_id=999), pr_run(1, branch="other-branch"))),
        {},
    ),
    ("run created before the pull request", set_path(PR_RUNS, runs(pr_run(1, created="2026-12-08T23:59:59Z"))), {}),
    (
        "runs of another event or head returned by the API",
        set_path(PR_RUNS, runs(pr_run(1, event="pull_request_target"), pr_run(1, head_sha=OTHER))),
        {},
    ),
    (
        "listed pull request has another head label",
        set_path(SAME_LABEL, [{"number": 10559, "head": {"label": "x:y"}}]),
        {},
    ),
    (
        "queue runs of another event or branch returned by the API",
        lambda w: (
            earlier_attempt(TREE, job(LINUX, ATTEMPT_LINUX_URL, tested=ATTEMPT, conclusion="failure", step="failure"))(
                w
            ),
            w.update(
                {
                    QUEUE_RUNS_BY_BRANCH: runs(
                        queue_run(9, QUEUE), {**queue_run(8, ATTEMPT), "event": "push"}, queue_run(8, ATTEMPT, "other")
                    )
                }
            ),
        ),
        BOTH,
    ),
    (
        "malformed job outside JOBS",
        set_path(
            jobs_path(1), {"jobs": [job(LINUX, LINUX_URL), job(WINDOWS, WINDOWS_URL), {"name": FFMPEG, "steps": None}]}
        ),
        BOTH,
    ),
    ("pytest step skipped", with_linux(job(LINUX, LINUX_URL, step="skipped")), ONLY_WINDOWS),
    ("step name with a suffix", with_linux(job(LINUX, LINUX_URL, step_name=f"run pytest on {MERGE}0")), ONLY_WINDOWS),
    ("step name with a prefix", with_linux(job(LINUX, LINUX_URL, step_name=f"xrun pytest on {MERGE}")), ONLY_WINDOWS),
    ("pytest failed", with_linux(job(LINUX, LINUX_URL, conclusion="failure", step="failure")), ONLY_WINDOWS),
    ("job cancelled after pytest passed", with_linux(job(LINUX, LINUX_URL, conclusion="cancelled")), ONLY_WINDOWS),
    (
        "a later attempt whose pytest step is in progress",
        lambda w: w.update(
            {
                PR_RUNS: runs(pr_run(1), pr_run(3)),
                jobs_path(3): {"jobs": [job(LINUX, NEWER_LINUX_URL, conclusion=None, step=None, completed=None)]},
            }
        ),
        ONLY_WINDOWS,
    ),
    (
        "a later attempt whose pytest step was cancelled",
        lambda w: w.update(
            {
                PR_RUNS: runs(pr_run(1), pr_run(3)),
                jobs_path(3): {
                    "jobs": [job(LINUX, NEWER_LINUX_URL, conclusion="cancelled", step="cancelled", completed=T1)]
                },
            }
        ),
        ONLY_WINDOWS,
    ),
    (
        "a pass and a failure at the same time",
        lambda w: w.update(
            {
                PR_RUNS: runs(pr_run(1), pr_run(3)),
                jobs_path(3): {"jobs": [job(LINUX, NEWER_LINUX_URL, conclusion="failure", step="failure")]},
            }
        ),
        ONLY_WINDOWS,
    ),
    ("pass older than the limit", with_linux(job(LINUX, LINUX_URL, completed=OLD)), ONLY_WINDOWS),
    (
        "step names a commit that is not the test merge",
        lambda w: w.update(
            {commit_path(OTHER): commit(TREE, MAIN, OTHER), **linux_jobs(job(LINUX, LINUX_URL, tested=OTHER))}
        ),
        ONLY_WINDOWS,
    ),
    (
        "older pass, newer failure on the same content",
        lambda w: w.update(
            {
                PR_RUNS: runs(pr_run(1), pr_run(3)),
                jobs_path(3): {
                    "jobs": [job(LINUX, NEWER_LINUX_URL, conclusion="failure", step="failure", completed=T1)]
                },
            }
        ),
        ONLY_WINDOWS,
    ),
    (
        "older failure, newer pass on the same content",
        lambda w: w.update(
            {
                PR_RUNS: runs(pr_run(3), pr_run(1)),
                jobs_path(1): {
                    "jobs": [job(LINUX, LINUX_URL, conclusion="failure", step="failure"), job(WINDOWS, WINDOWS_URL)]
                },
                jobs_path(3): {"jobs": [job(LINUX, NEWER_LINUX_URL, completed=T1)]},
            }
        ),
        {LINUX: NEWER_LINUX_URL, WINDOWS: WINDOWS_URL},
    ),
    (
        "earlier queue attempt failed",
        earlier_attempt(
            TREE, job(LINUX, ATTEMPT_LINUX_URL, tested=ATTEMPT, conclusion="failure", step="failure", completed=T1)
        ),
        ONLY_WINDOWS,
    ),
    (
        "earlier queue attempt passed and the pull request has no result",
        lambda w: (
            earlier_attempt(TREE, job(LINUX, ATTEMPT_LINUX_URL, tested=ATTEMPT, completed=T1))(w),
            w.update({jobs_path(1): {"jobs": [job(WINDOWS, WINDOWS_URL)]}}),
        ),
        {LINUX: ATTEMPT_LINUX_URL, WINDOWS: WINDOWS_URL},
    ),
    (
        "a failure on other content does not veto",
        earlier_attempt(
            OTHER, job(LINUX, ATTEMPT_LINUX_URL, tested=ATTEMPT, conclusion="failure", step="failure", completed=T1)
        ),
        BOTH,
    ),
    (
        "a queue run's claim about another commit counts for nothing",
        earlier_attempt(
            TREE, job(LINUX, ATTEMPT_LINUX_URL, tested=QUEUE, conclusion="failure", step="failure", completed=T1)
        ),
        BOTH,
    ),
    (
        "jobs over two pages",
        lambda w: w.update(
            {
                jobs_path(1): Paged({"jobs": [job(LINUX, LINUX_URL)]}, f"{API}repos/{REPO}/actions/runs/1/jobs?page=2"),
                f"repos/{REPO}/actions/runs/1/jobs?page=2": {"jobs": [job(WINDOWS, WINDOWS_URL)]},
            }
        ),
        BOTH,
    ),
    (
        "next page outside the API",
        lambda w: w.update(
            {
                jobs_path(1): Paged({"jobs": [job(LINUX, LINUX_URL)]}, "https://example.com/page2"),
                "https://example.com/page2": {"jobs": [job(WINDOWS, WINDOWS_URL)]},
            }
        ),
        {},
    ),
    ("listing a run's jobs fails", set_path(jobs_path(1), RATE_LIMITED), {}),
    ("reading the base events fails", set_path(EVENTS, TimeoutError()), {}),
    ("reading the test merge fails", set_path(commit_path(MERGE), RuntimeError("boom")), {}),
    ("listing the queue attempts fails", set_path(QUEUE_RUNS_BY_BRANCH, RATE_LIMITED), {}),
    ("malformed steps", with_linux({**job(LINUX, LINUX_URL), "steps": None}), {}),
    ("job URL with a line break", with_linux(job(LINUX, "https://github.com/x\n::warning::y")), {}),
]


@pytest.mark.parametrize(
    ("change", "expected"),
    [pytest.param(change, expected, id=name) for name, change, expected in MERGE_GROUP_SCENARIOS],
)
def test_merge_group_reuses_only_the_latest_trusted_pass(monkeypatch, tmp_path, change, expected):
    world = pr_world()
    change(world)
    assert lookup(monkeypatch, tmp_path, world, BRANCH) == expected


@pytest.mark.parametrize(
    "branch",
    ["refs/heads/main", f"gh-readonly-queue/main/pr-10559-{MAIN}0", f"xgh-readonly-queue/main/pr-10559-{MAIN}"],
)
def test_merge_group_with_a_non_queue_branch_reuses_nothing(monkeypatch, tmp_path, branch):
    world = pr_world()
    world[query_path(RUNS, branch=branch.removeprefix("refs/heads/"), event="merge_group")] = runs()
    assert lookup(monkeypatch, tmp_path, world, branch) == {}


def test_stacked_queue_entry_reuses_nothing(monkeypatch, tmp_path):
    """The second entry of a group is based on the first entry's commit, which no pull request run tested on."""
    world = pr_world()
    branch = f"gh-readonly-queue/main/pr-10559-{OTHER}"
    world[commit_path(QUEUE)] = commit(TREE, OTHER)
    world[query_path(RUNS, branch=branch, event="merge_group")] = runs(queue_run(9, QUEUE, branch))
    assert lookup(monkeypatch, tmp_path, world, f"refs/heads/{branch}") == {}


@pytest.mark.parametrize("jobs", ["", "not json", '{"py3.12: linux-cpu": 1}', "[1]", "[[1]]"])
def test_malformed_job_list_reuses_nothing(monkeypatch, tmp_path, jobs):
    assert lookup(monkeypatch, tmp_path, pr_world(), BRANCH, jobs=jobs) == {}


def test_push_reuses_the_queue_pass_and_the_pull_request_pass_the_queue_reused(monkeypatch, tmp_path):
    assert lookup(monkeypatch, tmp_path, push_world(), None) == {LINUX: QUEUE_LINUX_URL, WINDOWS: WINDOWS_URL}


def test_push_runs_a_job_the_queue_failed_after_the_pull_request_passed_it(monkeypatch, tmp_path):
    world = push_world()
    world[jobs_path(2)] = {
        "jobs": [job(LINUX, QUEUE_LINUX_URL, tested=QUEUE, conclusion="failure", step="failure", completed=T1)]
    }
    assert lookup(monkeypatch, tmp_path, world, None) == ONLY_WINDOWS


def test_push_runs_a_job_whose_earlier_queue_attempt_failed_after_the_queue_reused_it(monkeypatch, tmp_path):
    world = push_world()
    failed = job(WINDOWS, "https://github.com/x/8", tested=ATTEMPT, conclusion="failure", step="failure", completed=T1)
    world[QUEUE_RUNS_BY_BRANCH] = runs(queue_run(2, QUEUE), queue_run(8, ATTEMPT))
    world[commit_path(ATTEMPT)] = commit(TREE, MAIN)
    world[jobs_path(8)] = {"jobs": [failed]}
    assert lookup(monkeypatch, tmp_path, world, None) == {LINUX: QUEUE_LINUX_URL}


def test_push_counts_its_own_merge_group_run_when_the_branch_listing_omits_it(monkeypatch, tmp_path):
    world = push_world()
    world[QUEUE_RUNS_BY_BRANCH] = runs()
    world[jobs_path(2)] = {
        "jobs": [job(LINUX, QUEUE_LINUX_URL, tested=QUEUE, conclusion="failure", step="failure", completed=T1)]
    }
    assert lookup(monkeypatch, tmp_path, world, None) == ONLY_WINDOWS


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param({**queue_run(4, QUEUE), "event": "pull_request"}, id="another event"),
        pytest.param(queue_run(4, OTHER), id="another head"),
    ],
)
def test_push_ignores_runs_the_api_returns_for_another_event_or_head(monkeypatch, tmp_path, extra):
    world = push_world()
    world[QUEUE_RUNS_BY_SHA] = runs(queue_run(2, QUEUE), extra)
    failed = {"conclusion": "failure", "step": "failure", "completed": T1}
    world[jobs_path(4)] = {"jobs": [job(LINUX, "https://github.com/x/4", tested=extra["head_sha"], **failed)]}
    assert lookup(monkeypatch, tmp_path, world, None) == {LINUX: QUEUE_LINUX_URL, WINDOWS: WINDOWS_URL}


def test_push_ignores_a_merge_group_claim_about_another_commit(monkeypatch, tmp_path):
    world = push_world()
    world[jobs_path(2)] = {"jobs": [job(LINUX, QUEUE_LINUX_URL, tested=OTHER, completed=T1)]}
    assert lookup(monkeypatch, tmp_path, world, None) == BOTH


def test_push_without_a_merge_group_run_reuses_nothing(monkeypatch, tmp_path):
    world = push_world()
    world[QUEUE_RUNS_BY_SHA] = runs()
    assert lookup(monkeypatch, tmp_path, world, None) == {}


def test_summary_links_reused_jobs_and_names_the_others(monkeypatch, tmp_path):
    world = pr_world()
    with_linux(job(LINUX, LINUX_URL, step="skipped"))(world)
    lookup(monkeypatch, tmp_path, world, BRANCH)
    summary = (tmp_path / "summary.md").read_text()
    assert f'- "{WINDOWS}": reused, tested in {WINDOWS_URL}' in summary
    assert f'- "{LINUX}": no result reused: no trusted run tested this content' in summary


def test_report_of_a_failed_lookup_claims_neither_reuse_nor_a_test_run(monkeypatch, tmp_path, capsys):
    """Change detection runs after the lookup and can still skip pytest."""
    world = pr_world()
    world[EVENTS] = RATE_LIMITED
    assert lookup(monkeypatch, tmp_path, world, BRANCH) == {}
    summary = (tmp_path / "summary.md").read_text()
    assert summary == "### Reusable test results\n\n- lookup failed, no results reused\n"
    assert "lookup failed, no results reused: " in capsys.readouterr().out


def test_report_of_an_empty_job_list_does_not_call_the_lookup_failed(monkeypatch, tmp_path):
    assert lookup(monkeypatch, tmp_path, pr_world(), BRANCH, jobs="[]") == {}
    assert (tmp_path / "summary.md").read_text() == "### Reusable test results\n\n- no job reuses earlier tests\n"


GROUPED = json.dumps([[MYSQL, MARIADB]])


def test_grouped_jobs_are_reused_when_all_of_them_pass(monkeypatch, tmp_path):
    world = pr_world()
    world[jobs_path(1)] = {"jobs": [job(MYSQL, LINUX_URL), job(MARIADB, WINDOWS_URL)]}
    assert lookup(monkeypatch, tmp_path, world, BRANCH, jobs=GROUPED) == {MYSQL: LINUX_URL, MARIADB: WINDOWS_URL}


def test_no_grouped_job_is_reused_or_reported_reused_when_one_has_no_result(monkeypatch, tmp_path):
    world = pr_world()
    world[jobs_path(1)] = {"jobs": [job(MYSQL, LINUX_URL)]}
    assert lookup(monkeypatch, tmp_path, world, BRANCH, jobs=GROUPED) == {}
    summary = (tmp_path / "summary.md").read_text()
    assert f'- "{MYSQL}": no result reused: it is reused only together with "{MARIADB}"' in summary
    assert f'- "{MARIADB}": no result reused: no trusted run tested this content' in summary


def expand_job_names(job: dict) -> set[str]:
    """Every name a job's `name` template takes over its matrix."""
    matrix = job["strategy"]["matrix"]
    axes = {key: values for key, values in matrix.items() if key != "include"}
    combos = [dict(zip(axes, values, strict=True)) for values in itertools.product(*axes.values())] if axes else []
    combos = combos or matrix["include"]
    template = re.sub(r"\$\{\{ matrix\.([\w-]+) \}\}", r"{\1}", job["name"])
    return {template.format_map(combo) for combo in combos}


def test_every_reusable_job_publishes_evidence_of_the_commit_it_checks_out():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    (lookup_step,) = [step for step in jobs["reusable-results"]["steps"] if "JOBS" in step.get("env", {})]
    evidence_step = f"{reusable_test_results.STEP_PREFIX}${{{{ github.sha }}}}"
    publishing = {
        job_id: job for job_id, job in jobs.items() if any(s.get("name") == evidence_step for s in job["steps"])
    }
    published_names = set().union(*(expand_job_names(job) for job in publishing.values()))
    groups = [{entry} if isinstance(entry, str) else set(entry) for entry in json.loads(lookup_step["env"]["JOBS"])]
    assert set().union(*groups) <= published_names
    # One job-level `if` skips the whole database matrix, so its jobs are reused only together.
    assert expand_job_names(jobs["external-database"]) in groups
    for job in publishing.values():
        checkouts = [step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@")]
        assert len(checkouts) == 1
        assert not {"ref", "repository"} & set(checkouts[0].get("with", {}))
