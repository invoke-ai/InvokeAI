"""Decide which jobs of a merge-group run, or of the push after it, can reuse tests that already ran.

An execution of a job on commit X is a job with a step named `run pytest on X` that succeeded or failed; it
passed when that step and the job both succeeded. For queue commit M (tree T, single parent B), executions count
from trusted runs only:

- merge-group runs of M's queue branch, where X must be the run's head commit: X is M, or an earlier attempt on
  the same base with tree T and parents [B]. A push names no queue branch, so the runs of M name it;
- pull_request runs of the queued pull request, bound to it as in `bound_head`, when X has tree T and parents
  [B, H].

Per job, the latest execution decides: reused only if it passed at most MAX_AGE ago. Jobs the workflow can only
skip together are reused only together. Any lookup error reuses nothing. A job without a reused result goes on to
change detection, which can still skip its tests, so the report never says that tests ran.

Environment: GITHUB_REPOSITORY, GITHUB_SHA (M), WORKFLOW (file name), JOBS (JSON array of reusable job names; a
nested array names jobs reused only together), QUEUE_BRANCH (merge group only), GH_TOKEN, GITHUB_OUTPUT,
GITHUB_STEP_SUMMARY. Writes
`verified=<JSON object of job name to job URL>` to GITHUB_OUTPUT and always exits 0. Standard library only: it
runs on the runner's system python3.
"""

import json
import os
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

API = "https://api.github.com/"
STEP_PREFIX = "run pytest on "
# Runner images and other inputs outside the tree drift, so old results prove little.
MAX_AGE = timedelta(days=7)
TIMEOUT_SECONDS = 20

SHA_RE = re.compile(r"[0-9a-f]{40}")
STEP_RE = re.compile(re.escape(STEP_PREFIX) + r"([0-9a-f]{40})")
QUEUE_BRANCH_RE = re.compile(r"gh-readonly-queue/(.+)/pr-([1-9][0-9]*)-([0-9a-f]{40})")
# Job URLs reach logs and the summary, so a line break must not smuggle in a workflow command.
URL_RE = re.compile(r"https://github\.com/\S+")
NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')


class Rejected(Exception):
    """A queue branch or pull request is not trusted; its runs count for nothing."""


@dataclass(frozen=True)
class Execution:
    name: str
    commit: str
    completed: datetime
    passed: bool
    url: str


def timestamp(text: str) -> datetime:
    # Python before 3.11 rejects the API's trailing `Z`.
    return datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)


def http_get(url: str) -> tuple[object, str | None]:
    """GET one API page; return its JSON and the next page's URL."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "reusable-test-results"}
    if token := os.environ.get("GH_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=TIMEOUT_SECONDS) as response:
        payload = json.load(response)
        link = NEXT_LINK_RE.search(response.headers.get("Link", ""))
    return payload, link[1] if link else None


class Lookup:
    def __init__(self, get, repo: str, workflow: str, jobs: set[str], now: datetime):
        self.get = get
        self.repo = repo
        self.workflow = workflow
        self.jobs = jobs
        self.now = now
        self.commits: dict[str, tuple[str, tuple[str, ...]]] = {}

    def page(self, path: str):
        return self.get(f"{API}repos/{self.repo}/{path}")[0]

    def items(self, path: str, key: str | None = None) -> list:
        items, url = [], f"{API}repos/{self.repo}/{path}"
        while url:
            if not url.startswith(API):
                raise ValueError(f"next page {url!r} is outside the API")
            payload, url = self.get(url)
            items += payload if key is None else payload[key]
        return items

    def runs(self, **query: str) -> list[dict]:
        query = urllib.parse.urlencode({**query, "per_page": 100})
        return self.items(f"actions/workflows/{self.workflow}/runs?{query}", "workflow_runs")

    def commit(self, sha: str) -> tuple[str, tuple[str, ...]]:
        """(tree, parents) from the Git API, read once per commit."""
        if sha not in self.commits:
            payload = self.page(f"git/commits/{sha}")
            self.commits[sha] = payload["tree"]["sha"], tuple(p["sha"] for p in payload["parents"])
        return self.commits[sha]

    def executions(self, run: dict) -> list[Execution]:
        if not isinstance(run["id"], int):
            raise ValueError(f"run id {run['id']!r}")
        found = []
        # Every attempt: a re-run must not hide an earlier attempt's result.
        for job in self.items(f"actions/runs/{run['id']}/jobs?filter=all&per_page=100", "jobs"):
            if job["name"] not in self.jobs:
                continue
            for step in job["steps"]:
                # A skipped step tested nothing; an unfinished or cancelled one counts as a failure.
                if (match := STEP_RE.fullmatch(step["name"])) and step["conclusion"] != "skipped":
                    if not URL_RE.fullmatch(job["html_url"]):
                        raise ValueError(f"job URL {job['html_url']!r}")
                    # A job still running counts as the latest result.
                    completed = timestamp(job["completed_at"]) if job["completed_at"] else self.now
                    passed = step["conclusion"] == "success" and job["conclusion"] == "success"
                    found.append(Execution(job["name"], match[1], completed, passed, job["html_url"]))
        return found

    def trusted_executions(self, sha: str, queue_branch: str) -> list[Execution]:
        if queue_branch:
            own = []
            branches = [queue_branch.removeprefix("refs/heads/")]
        else:
            own = [
                r
                for r in self.runs(event="merge_group", head_sha=sha)
                if r["event"] == "merge_group" and r["head_sha"] == sha
            ]
            branches = list(dict.fromkeys(r["head_branch"] for r in own))
        trusted = []
        for branch in branches:
            # Every run of the branch, on a push too: an earlier attempt on the same content can fail after the
            # queue's lookup. `own` stays in case the listing by branch omits a run.
            queue_runs = {
                r["id"]: r
                for r in [*own, *self.runs(event="merge_group", branch=branch)]
                if r["event"] == "merge_group" and r["head_branch"] == branch
            }.values()
            # A step name is the workflow's own claim; a merge-group run's head commit is GitHub's.
            claims = [e for r in queue_runs for e in self.executions(r) if e.commit == r["head_sha"]]
            trusted += [e for e in claims if e.commit == sha]
            try:
                trusted += self.same_base(sha, branch, [e for e in claims if e.commit != sha])
            except Rejected as error:
                print(f"queue branch {json.dumps(branch)}: {error}")
        return trusted

    def same_base(self, sha: str, branch: str, attempts: list[Execution]) -> list[Execution]:
        """Executions of earlier attempts and of the pull request on the content of `sha`."""
        if not (match := QUEUE_BRANCH_RE.fullmatch(branch)):
            raise Rejected("not a merge queue branch")
        base_ref, number, base = match.groups()
        tree, parents = self.commit(sha)
        if parents != (base,):
            raise Rejected(f"{sha} has parents {list(parents)}, not [{base}]")
        trusted = [e for e in attempts if self.commit(e.commit) == (tree, (base,))]
        try:
            head, head_repo_id, head_ref, opened = self.bound_head(number, base_ref)
        except Rejected as error:
            print(f"pull request {number}: {error}; its runs count for nothing")
            return trusted
        for run in self.runs(event="pull_request", head_sha=head):
            if (
                run["event"] == "pull_request"
                and run["head_sha"] == head
                and run["head_branch"] == head_ref
                and (run["head_repository"] or {}).get("id") == head_repo_id
                and timestamp(run["created_at"]) >= opened
            ):
                for execution in self.executions(run):
                    if self.commit(execution.commit) == (tree, (base, head)):
                        trusted.append(execution)
                    else:
                        print(
                            f"{json.dumps(execution.name)} in {execution.url} tested {execution.commit}, other content"
                        )
        return trusted

    def bound_head(self, number: str, base_ref: str) -> tuple[str, int, str, datetime]:
        """Head SHA, repository id, branch and creation time of pull request `number`, if its runs can be trusted.

        A workflow names its own steps, so the run must be one that provably ran this pull request's head merged
        into the queue's base branch. GitHub sets a run's head SHA, head repository and head branch; only a pull
        request from that head label can trigger such a run; this one is the only such pull request and never had
        another base, and a run counts only if it is from the same head repository id (a re-created fork of the same
        name gets a new one) and no older than the pull request. Then the run executed the same workflow content the
        queue would, and its claim is as good as the queue's own run.
        """
        pull = self.page(f"pulls/{number}")
        if pull["base"]["ref"] != base_ref:
            raise Rejected(f"it targets {json.dumps(pull['base']['ref'])}, not {json.dumps(base_ref)}")
        head = pull["head"]
        label = head["label"]
        # First page only: GitHub ignores a malformed `head` filter and then lists every pull request.
        same_head = self.page(f"pulls?{urllib.parse.urlencode({'head': label, 'state': 'all', 'per_page': 100})}")
        if any(p["head"]["label"] != label for p in same_head) or {p["number"] for p in same_head} != {int(number)}:
            numbers = sorted(p["number"] for p in same_head)
            raise Rejected(f"the pull requests from {json.dumps(label)} are {numbers}, not only this one")
        if any("base" in event["event"] for event in self.items(f"issues/{number}/events?per_page=100")):
            raise Rejected("its base changed")
        print(f"pull request {number}: the only one from {json.dumps(label)}, base never changed; its runs count")
        return head["sha"], head["repo"]["id"], head["ref"], timestamp(pull["created_at"])


def decide(groups: list[list[str]], executions: list[Execution], now: datetime) -> dict[str, tuple[str | None, str]]:
    """Per job: the URL to reuse (or None) and the reason. A group is reused only as a whole."""
    decisions: dict[str, tuple[str | None, str]] = {}
    for name in (name for group in groups for name in group):
        mine = [e for e in executions if e.name == name]
        if not mine:
            decisions[name] = None, "no trusted run tested this content"
            continue
        # On a tie a failure wins.
        latest = max(mine, key=lambda e: (e.completed, not e.passed))
        if not latest.passed:
            decisions[name] = None, f"the latest result on this content failed: {latest.url}"
        elif now - latest.completed > MAX_AGE:
            decisions[name] = None, f"the latest pass is older than {MAX_AGE.days} days: {latest.url}"
        else:
            decisions[name] = latest.url, f"reused, tested in {latest.url}"
    for group in groups:
        if running := [json.dumps(name) for name in group if not decisions[name][0]]:
            for name in group:
                if decisions[name][0]:
                    decisions[name] = None, f"it is reused only together with {', '.join(running)}"
    return decisions


def append(variable: str, text: str) -> None:
    if path := os.environ.get(variable):
        try:
            with open(path, "a", encoding="utf-8") as file:
                file.write(text)
        except OSError as error:
            print(f"could not write {variable}: {error!r}")


def main(get=http_get, now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    decisions = {}
    nothing = "no job reuses earlier tests"
    try:
        jobs = json.loads(os.environ["JOBS"])
        groups = [[entry] if isinstance(entry, str) else entry for entry in jobs] if isinstance(jobs, list) else None
        if groups is None or not all(isinstance(g, list) and all(isinstance(n, str) for n in g) for g in groups):
            raise ValueError(f"JOBS is {jobs!r}, not a list of job names and lists of job names")
        sha = os.environ["GITHUB_SHA"]
        if not SHA_RE.fullmatch(sha):
            raise ValueError(f"GITHUB_SHA is {sha!r}")
        names = {name for group in groups for name in group}
        lookup = Lookup(get, os.environ["GITHUB_REPOSITORY"], os.environ["WORKFLOW"], names, now)
        decisions = decide(groups, lookup.trusted_executions(sha, os.environ.get("QUEUE_BRANCH", "")), now)
    except Exception as error:  # noqa: BLE001 - a failure must only prevent reuse
        nothing = "lookup failed, no results reused"
        print(f"{nothing}: {error!r}")
    lines = [
        f"{json.dumps(name)}: {reason if url else f'no result reused: {reason}'}"
        for name, (url, reason) in decisions.items()
    ]
    print("\n".join(lines) or "no job reuses earlier tests")
    reused = {name: url for name, (url, _) in decisions.items() if url}
    append("GITHUB_OUTPUT", f"verified={json.dumps(reused, sort_keys=True)}\n")
    summary = "".join(f"- {line}\n" for line in lines or [nothing])
    append("GITHUB_STEP_SUMMARY", f"### Reusable test results\n\n{summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
