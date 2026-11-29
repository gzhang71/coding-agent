"""Where fixes go: a git host that can receive branches and open pull requests.

GitHubForge talks to the GitHub REST API with a token from $GITHUB_TOKEN, falling back to the
logged-in GitHub CLI (`gh auth token`). Pushes go through a GIT_ASKPASS helper so the token never
appears in a command line, a remote URL, a log line, or the browser. When the token can't push to
the repo, the fix branch goes to a fork and the PR is opened from there.

LocalForge is for non-GitHub URLs (and tests): it can push branches to the remote but cannot open
PRs, so the UI offers the patch for download instead.
"""
from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_GH_URL = re.compile(r"^(?:https?://github\.com/|git@github\.com:|ssh://git@github\.com/)"
                     r"(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+?)(?:\.git)?/?$")


@dataclass
class RepoRef:
    url: str
    owner: str | None = None
    name: str | None = None

    @property
    def is_github(self) -> bool:
        return self.owner is not None

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.name}" if self.is_github else self.url


def parse_repo_url(url: str) -> RepoRef:
    url = url.strip()
    m = _GH_URL.match(url)
    if m:
        return RepoRef(f"https://github.com/{m['owner']}/{m['repo']}.git", m["owner"], m["repo"])
    if not (url.startswith(("https://", "http://", "git@", "ssh://", "file://")) or os.path.isdir(url)):
        raise ValueError(f"not a git URL: {url!r}")
    if os.path.isdir(url):
        url = os.path.abspath(url)   # git runs from other directories: a relative path would break
    return RepoRef(url)


_PR_URL = re.compile(r"^https?://github\.com/(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+)/pull/(?P<n>\d+)(?:[/?#].*)?$")


def parse_pr_url(url: str) -> tuple[RepoRef, int]:
    """https://github.com/owner/repo/pull/123[/files...] -> (RepoRef, 123)."""
    m = _PR_URL.match(url.strip())
    if not m:
        raise ValueError(f"not a GitHub pull request URL: {url!r} (expected https://github.com/owner/repo/pull/N)")
    return RepoRef(f"https://github.com/{m['owner']}/{m['repo']}.git", m["owner"], m["repo"]), int(m["n"])


@dataclass
class PullRequest:
    number: int | None
    url: str
    branch: str


class ForgeError(RuntimeError):
    pass


def github_token() -> str | None:
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        return tok.strip()
    try:
        r = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() or None if r.returncode == 0 else None


def _askpass(dirpath: Path) -> Path:
    p = dirpath / "git-askpass.sh"
    p.write_text('#!/bin/sh\ncase "$1" in\n  Username*) echo x-access-token ;;\n'
                 '  *) printf "%s\\n" "$REPOFIX_GIT_TOKEN" ;;\nesac\n')
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


def git(cwd: str | Path, *args: str, token: str | None = None, askpass_dir: Path | None = None,
        timeout: int = 600) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if token and askpass_dir is not None:
        env.update(GIT_ASKPASS=str(_askpass(askpass_dir)), REPOFIX_GIT_TOKEN=token)
    r = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, env=env, timeout=timeout)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip()
        if token:
            msg = msg.replace(token, "***")
        raise ForgeError(f"git {args[0]} failed: {msg[-800:]}")
    return r.stdout


class LocalForge:
    """Any git remote: clone and push branches, no pull requests."""
    can_open_prs = False

    def __init__(self, ref: RepoRef, workdir: Path):
        self.ref, self.workdir = ref, workdir

    def clone(self, dest: Path, branch: str | None = None) -> str:
        dest = Path(dest).resolve()   # git runs from workdir: a relative dest would nest inside it
        args = ["clone", "--quiet"] + (["--branch", branch] if branch else []) + ["--", self.ref.url, str(dest)]
        git(self.workdir, *args)
        return git(dest, "rev-parse", "--abbrev-ref", "HEAD").strip()

    def push(self, repo: Path, branch: str) -> str:
        git(repo, "push", "--quiet", "origin", f"{branch}:{branch}")
        return "origin"

    def open_pr(self, repo: Path, branch: str, base: str, title: str, body: str) -> PullRequest:
        raise ForgeError("this remote is not on GitHub; download the patch instead")


class GitHubForge(LocalForge):
    can_open_prs = True
    API = "https://api.github.com"

    def __init__(self, ref: RepoRef, workdir: Path, token: str | None = None, opener=None):
        super().__init__(ref, workdir)
        self.token = token if token is not None else github_token()
        self._open = opener or urllib.request.urlopen
        self._push_target: tuple[str, str] | None = None   # (owner, repo) branches are pushed to

    # -- REST -----------------------------------------------------------------------------------
    def api(self, method: str, path: str, body: dict | None = None) -> dict | list:
        if not self.token:
            raise ForgeError("no GitHub token: set GITHUB_TOKEN or run `gh auth login`")
        req = urllib.request.Request(
            self.API + path, method=method, data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json",
                     "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "coding-agent"})
        try:
            with self._open(req, timeout=30) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise ForgeError(f"GitHub {method} {path} -> {e.code}: {detail}") from None
        return json.loads(raw) if raw else {}

    def graphql(self, query: str, variables: dict | None = None) -> dict:
        out = self.api("POST", "/graphql", {"query": query, "variables": variables or {}})
        if out.get("errors"):
            raise ForgeError(f"GitHub GraphQL: {out['errors'][0].get('message', out['errors'])}")
        return out.get("data") or {}

    def whoami(self) -> str:
        return self.api("GET", "/user")["login"]

    # -- pull requests (review agent) ------------------------------------------------------------
    def pr(self, number: int) -> dict:
        return self.api("GET", f"/repos/{self.ref.owner}/{self.ref.name}/pulls/{number}")

    def commit_messages(self, branch: str, since_iso: str, limit: int = 100) -> list[str]:
        """Messages of the commits on `branch` since `since_iso` (newest first)."""
        from urllib.parse import quote
        res = self.api("GET", f"/repos/{self.ref.owner}/{self.ref.name}/commits?sha={quote(branch)}"
                              f"&since={quote(since_iso)}&per_page={min(limit, 100)}")
        return [(c.get("commit") or {}).get("message", "") for c in res or []]

    def pr_files(self, number: int, limit: int = 300) -> list[dict]:
        files, page = [], 1
        while len(files) < limit:
            batch = self.api("GET", f"/repos/{self.ref.owner}/{self.ref.name}/pulls/{number}/files"
                                    f"?per_page=100&page={page}")
            files += batch
            if len(batch) < 100:
                break
            page += 1
        return files[:limit]

    def checks(self, sha: str) -> list[dict]:
        """CI results for a commit: check runs plus legacy commit statuses, as
        [{"name", "state": success|failure|pending|neutral|skipped}]."""
        out = []
        runs = self.api("GET", f"/repos/{self.ref.owner}/{self.ref.name}/commits/{sha}/check-runs?per_page=100")
        for r in runs.get("check_runs", []):
            state = r.get("conclusion") or "pending" if r.get("status") == "completed" else "pending"
            state = {"success": "success", "neutral": "neutral", "skipped": "skipped", "pending": "pending"}.get(
                state, "failure")
            out.append({"name": r.get("name", "?"), "state": state, "url": r.get("html_url", "")})
        combined = self.api("GET", f"/repos/{self.ref.owner}/{self.ref.name}/commits/{sha}/status")
        for st in combined.get("statuses", []):
            state = {"success": "success", "pending": "pending"}.get(st.get("state"), "failure")
            out.append({"name": st.get("context", "?"), "state": state, "url": st.get("target_url") or ""})
        return out

    def post_review(self, number: int, commit_id: str, body: str, event: str, comments: list[dict]) -> dict:
        return self.api("POST", f"/repos/{self.ref.owner}/{self.ref.name}/pulls/{number}/reviews",
                        {"commit_id": commit_id, "body": body, "event": event, "comments": comments})

    def pr_discussion(self, number: int, limit: int = 40) -> list[dict]:
        """The PR's conversation and earlier inline review comments, oldest first:
        [{"author", "body", "path"?, "line"?, "at"}]."""
        o, n = self.ref.owner, self.ref.name
        issue = self.api("GET", f"/repos/{o}/{n}/issues/{number}/comments?per_page=100")
        inline = self.api("GET", f"/repos/{o}/{n}/pulls/{number}/comments?per_page=100")
        out = [{"author": (c.get("user") or {}).get("login", "?"), "body": c.get("body") or "", "at": c.get("created_at", "")}
               for c in issue]
        out += [{"author": (c.get("user") or {}).get("login", "?"), "body": c.get("body") or "", "at": c.get("created_at", ""),
                 "path": c.get("path"), "line": c.get("line") or c.get("original_line")} for c in inline]
        return sorted(out, key=lambda c: c["at"])[-limit:]

    def issue(self, number: int) -> dict:
        return self.api("GET", f"/repos/{self.ref.owner}/{self.ref.name}/issues/{number}")

    def review_requests(self, limit: int = 30) -> list[str]:
        """URLs of open PRs that request your review."""
        res = self.api("GET", f"/search/issues?q=is%3Aopen+is%3Apr+review-requested%3A%40me&per_page={min(limit, 100)}")
        return [i["html_url"] for i in res.get("items", []) if "/pull/" in i.get("html_url", "")]

    def review_threads(self, number: int) -> dict:
        """PR state plus every review thread: {"state", "merged", "threads": [{"resolved", "path", "line",
        "comments": [{"author", "body", "review_id"}]}]}."""
        q = """query($o: String!, $n: String!, $num: Int!) { repository(owner: $o, name: $n) { pullRequest(number: $num) {
          state merged reviewThreads(first: 100) { nodes { isResolved path line comments(first: 30) { nodes {
            author { login } body pullRequestReview { databaseId } } } } } } } }"""
        pr = self.graphql(q, {"o": self.ref.owner, "n": self.ref.name, "num": number})["repository"]["pullRequest"]
        return {"state": pr["state"].lower(), "merged": pr["merged"], "threads": [
            {"resolved": t["isResolved"], "path": t["path"], "line": t["line"], "comments": [
                {"author": (c.get("author") or {}).get("login"), "body": c["body"],
                 "review_id": (c.get("pullRequestReview") or {}).get("databaseId")} for c in t["comments"]["nodes"]]}
            for t in pr["reviewThreads"]["nodes"]]}

    def fetch_pr(self, repo: Path, number: int, base_ref: str) -> None:
        """Fetch the PR head (works for forks) and its base branch into refs/remotes/pr/{head,base}."""
        git(repo, "fetch", "--quiet", "origin", f"+pull/{number}/head:refs/remotes/pr/head",
            f"+{base_ref}:refs/remotes/pr/base", token=self.token, askpass_dir=self.workdir)

    def repo_info(self) -> dict:
        return self.api("GET", f"/repos/{self.ref.owner}/{self.ref.name}")

    def bug_issues(self, label: str = "bug", limit: int = 20) -> list[dict]:
        items = self.api("GET", f"/repos/{self.ref.owner}/{self.ref.name}/issues"
                                f"?state=open&labels={label}&per_page={min(100, limit)}")
        return [i for i in items if "pull_request" not in i][:limit]

    # -- git ------------------------------------------------------------------------------------
    def clone(self, dest: Path, branch: str | None = None) -> str:
        dest = Path(dest).resolve()   # git runs from workdir: a relative dest would nest inside it
        args = ["clone", "--quiet"] + (["--branch", branch] if branch else []) + ["--", self.ref.url, str(dest)]
        git(self.workdir, *args, token=self.token, askpass_dir=self.workdir)
        return git(dest, "rev-parse", "--abbrev-ref", "HEAD").strip()

    def _target(self) -> tuple[str, str]:
        if self._push_target is None:
            info = self.repo_info()
            if (info.get("permissions") or {}).get("push"):
                self._push_target = (self.ref.owner, self.ref.name)
            else:
                fork = self.api("POST", f"/repos/{self.ref.owner}/{self.ref.name}/forks", {})
                owner, name = fork["owner"]["login"], fork["name"]
                for _ in range(30):   # forks are created asynchronously
                    try:
                        self.api("GET", f"/repos/{owner}/{name}")
                        break
                    except ForgeError:
                        time.sleep(2)
                self._push_target = (owner, name)
        return self._push_target

    def push(self, repo: Path, branch: str) -> str:
        owner, name = self._target()
        git(repo, "push", "--quiet", f"https://github.com/{owner}/{name}.git", f"{branch}:{branch}",
            token=self.token, askpass_dir=self.workdir)
        return f"{owner}/{name}"

    def open_pr(self, repo: Path, branch: str, base: str, title: str, body: str) -> PullRequest:
        self.push(repo, branch)
        owner, _ = self._target()
        head = branch if owner == self.ref.owner else f"{owner}:{branch}"
        pr = self.api("POST", f"/repos/{self.ref.owner}/{self.ref.name}/pulls",
                      {"title": title, "head": head, "base": base, "body": body,
                       "maintainer_can_modify": True})
        return PullRequest(pr.get("number"), pr.get("html_url", ""), branch)


def make_forge(ref: RepoRef, workdir: Path) -> LocalForge:
    return GitHubForge(ref, workdir) if ref.is_github else LocalForge(ref, workdir)
