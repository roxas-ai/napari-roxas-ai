"""
Publish asset releases to a Hugging Face repo, one branch per asset.

Layout:
  branch <asset>        -> <app>/<file>: latest release files per app version
  tag    <asset>-<ver>  -> snapshot of that branch at release <ver>

Each archive holds a single root folder named like it, which the plugin
installs (e.g. rings_models.zip -> rings_models/linear_rings_conifers_v1.0.pt).

Client URLs:
  latest:   https://huggingface.co/<repo>/resolve/<asset>/<app>/<file>
  specific: https://huggingface.co/<repo>/resolve/<asset>-<ver>/<app>/<file>

Setup (a separate environment; not a dependency of the plugin):
  pip install -r scripts/asset_upload/requirements.txt
  hf auth login   # a token with write access to REPO

Usage:
  python scripts/asset_upload/release.py --asset detector release v7 --files ./detector.zip --apps 1.2 1.4
  python scripts/asset_upload/release.py --asset detector retire 1.3
  python scripts/asset_upload/release.py --asset detector extend 1.4 1.5

extend: a new app version keeps the files of an older one (copied on the
server, nothing is uploaded). The tags of the branch's latest commit (its
latest release) move to the new commit: the specific URLs then also work
for the new app version, and the files they had stay the same.

Nothing is pushed before the planned changes are printed and confirmed.
"""
import argparse
import os
import sys

from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationCopy,
    CommitOperationDelete,
    HfApi,
)

REPO = "roxas-ai/napari-roxas-ai"

api = HfApi()


def confirm(summary, ops):
    """Print what is about to be pushed; False if it must not be."""
    print(f"{summary} on {REPO}:")
    for op in ops:
        if isinstance(op, CommitOperationAdd):
            size = os.path.getsize(op.path_or_fileobj) / 1024 / 1024
            print(f"  add     {op.path_in_repo} ({size:.1f} MB)")
        elif isinstance(op, CommitOperationCopy):
            print(f"  copy    {op.src_path_in_repo} -> {op.path_in_repo}")
        else:
            print(f"  delete  {op.path_in_repo}")
    return input("Push this? [y/N] ").strip().lower() == "y"


def release(asset, version, files, apps):
    tag = f"{asset}-{version}"
    if tag in {t.name for t in api.list_repo_refs(REPO).tags}:
        sys.exit(f"Tag {tag} already exists. Delete it first to redo this release.")

    names = {os.path.basename(f): f for f in files}
    if len(names) != len(files):
        sys.exit("Two files have the same name.")

    new_branch = asset not in {b.name for b in api.list_repo_refs(REPO).branches}
    existing = [] if new_branch else api.list_repo_files(REPO, revision=asset)
    ops = []
    for app in apps:
        # remove files from the previous release that are not in this one
        for path in existing:
            if path.startswith(f"{app}/") and path[len(app) + 1:] not in names:
                ops.append(CommitOperationDelete(path))
        for name, local in names.items():
            ops.append(CommitOperationAdd(f"{app}/{name}", local))

    branch = f"new branch {asset}" if new_branch else f"branch {asset}"
    if not confirm(f"Release {tag} for {', '.join(apps)}"
                   f" ({branch}, then tag {tag})", ops):
        return
    if new_branch:
        api.create_branch(REPO, branch=asset)
        print(f"Created branch {asset}")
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
    ops = [CommitOperationDelete(f"{a}/") for a in apps]
    if not confirm(f"Retire {', '.join(apps)} (branch {asset})", ops):
        return
    api.create_commit(REPO, revision=asset, operations=ops,
                      commit_message=f"{asset}: retire app {', '.join(apps)}")
    print(f"{asset}: retired {', '.join(apps)} (existing tags unchanged)")


def extend(asset, source, apps):
    refs = api.list_repo_refs(REPO)
    head = next((b.target_commit for b in refs.branches if b.name == asset), None)
    if head is None:
        sys.exit(f"No branch {asset}")
    tags = sorted(t.name for t in refs.tags if t.target_commit == head)
    files = api.list_repo_files(REPO, revision=asset)
    copied = [f for f in files if f.startswith(f"{source}/")]
    if not copied:
        sys.exit(f"Not on branch {asset}: {source}")
    names = {f[len(source) + 1:] for f in copied}
    ops = []
    for app in apps:
        # The app gets exactly the source's files
        for path in files:
            if path.startswith(f"{app}/") and path[len(app) + 1:] not in names:
                ops.append(CommitOperationDelete(path))
        for path in copied:
            ops.append(CommitOperationCopy(path, f"{app}/{path[len(source) + 1:]}"))
    retag = (f", then move tag {', '.join(tags)}" if tags
             else ", no tag on its latest commit to move")
    if not confirm(f"Extend {source} to {', '.join(apps)}"
                   f" (branch {asset}{retag})", ops):
        return
    c = api.create_commit(REPO, revision=asset, operations=ops,
                          commit_message=f"{asset}: {source} files for {', '.join(apps)}")
    for tag in tags:
        api.delete_tag(REPO, tag=tag)
        api.create_tag(REPO, tag=tag, revision=c.oid)
    print(f"{asset}: {', '.join(apps)} now get the files of {source}"
          f" (commit {c.oid[:8]}{', tag ' + ', '.join(tags) if tags else ''})")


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
    e = sub.add_parser("extend")
    e.add_argument("source", help="app version whose files are copied")
    e.add_argument("apps", nargs="+")
    a = p.parse_args()

    if a.cmd == "release":
        release(a.asset, a.version, a.files, a.apps)
    elif a.cmd == "extend":
        extend(a.asset, a.source, a.apps)
    else:
        retire(a.asset, a.apps)