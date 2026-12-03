"""
Publish asset releases to a Hugging Face repo, one branch per asset.

Layout:
  branch <asset>        -> <app>/<file>: latest release files per app version
  tag    <asset>-<ver>  -> snapshot of that branch at release <ver>

Client URLs:
  latest:   https://huggingface.co/<repo>/resolve/<asset>/<app>/<file>
  specific: https://huggingface.co/<repo>/resolve/<asset>-<ver>/<app>/<file>

Usage:
  python release.py --asset detector release v7 --files ./detector.zip --apps 1.2 1.4
  python release.py --asset detector retire 1.3
"""
import argparse
import os
import sys

from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationDelete

REPO = "org/repo"

api = HfApi()


def ensure_branch(branch):
    if branch not in {b.name for b in api.list_repo_refs(REPO).branches}:
        api.create_branch(REPO, branch=branch)
        print(f"Created branch {branch}")


def release(asset, version, files, apps):
    tag = f"{asset}-{version}"
    if tag in {t.name for t in api.list_repo_refs(REPO).tags}:
        sys.exit(f"Tag {tag} already exists. Delete it first to redo this release.")

    names = {os.path.basename(f): f for f in files}
    if len(names) != len(files):
        sys.exit("Two files have the same name.")

    ensure_branch(asset)
    existing = api.list_repo_files(REPO, revision=asset)
    ops = []
    for app in apps:
        # remove files from the previous release that are not in this one
        for path in existing:
            if path.startswith(f"{app}/") and path[len(app) + 1:] not in names:
                ops.append(CommitOperationDelete(path))
        for name, local in names.items():
            ops.append(CommitOperationAdd(f"{app}/{name}", local))

    c = api.create_commit(REPO, operations=ops, revision=asset,
                          commit_message=f"{asset} {version} for {', '.join(apps)}")
    api.create_tag(REPO, tag=tag, revision=c.oid)
    print(f"Released {tag} for {', '.join(apps)} (commit {c.oid[:8]})")


def retire(asset, apps):
    files = api.list_repo_files(REPO, revision=asset)
    folders = {f.split("/")[0] for f in files if "/" in f}
    missing = [a for a in apps if a not in folders]
    if missing:
        sys.exit(f"Not on branch {asset}: {', '.join(missing)}")
    api.create_commit(REPO, revision=asset,
                      operations=[CommitOperationDelete(f"{a}/") for a in apps],
                      commit_message=f"{asset}: retire app {', '.join(apps)}")
    print(f"{asset}: retired {', '.join(apps)} (existing tags unchanged)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--asset", required=True, help="asset name = branch name, e.g. detector")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("release")
    r.add_argument("version")
    r.add_argument("--files", nargs="+", required=True)
    r.add_argument("--apps", nargs="+", required=True)
    t = sub.add_parser("retire")
    t.add_argument("apps", nargs="+")
    a = p.parse_args()

    if a.cmd == "release":
        release(a.asset, a.version, a.files, a.apps)
    else:
        retire(a.asset, a.apps)