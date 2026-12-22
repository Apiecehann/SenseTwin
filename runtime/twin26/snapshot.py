"""Transfer the exact committed trees only. No worktree files, Git config or credentials."""
import argparse
import json
from pathlib import Path
import subprocess


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args]).decode().strip()


def pack(repo,dest):
    refs={}
    objects=set()
    for suffix in ("","-audio","-omni","-tactile"):
        wd=repo.with_name(repo.name+suffix)
        branch=git(wd,"symbolic-ref","HEAD")
        commit=git(wd,"rev-parse","HEAD")
        if git(wd,"rev-parse","--git-common-dir") == "":
            raise ValueError(wd)
        refs[branch]=commit
        objects.update((commit,git(repo,"rev-parse",commit+"^{tree}")))
        for row in git(repo,"ls-tree","-r","-t",commit).splitlines():
            _,kind,object_id=row.split("\t",1)[0].split()
            if kind!="commit":
                objects.add(object_id)
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/"source.pack").open("xb") as stream:
        subprocess.run(["git","-C",str(repo),"pack-objects","--stdout","--threads=3"],
                       input=("\n".join(sorted(objects))+"\n").encode(),stdout=stream,check=True)
    (dest/"refs.json").write_text(json.dumps(refs,indent=2)+"\n")


def unpack(src,dest):
    refs=json.loads((src/"refs.json").read_bytes())
    dest.mkdir(parents=True,exist_ok=False)
    git(dest,"init","-q")
    with (src/"source.pack").open("rb") as stream:
        subprocess.run(["git","index-pack","--stdin"],cwd=dest,stdin=stream,check=True)
    (dest/".git/shallow").write_text("\n".join(sorted(set(refs.values())))+"\n")
    for ref,commit in refs.items():
        if not ref.startswith("refs/heads/"):
            raise ValueError(ref)
        git(dest,"update-ref",ref,commit)
    git(dest,"checkout","-q","feat/twin26-unified-baselines")
    git(dest,"fsck","--full")
    if git(dest,"status","--porcelain"):
        raise RuntimeError("Unexpected working tree differences")
    print(git(dest,"rev-parse","HEAD"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("operation",choices=("pack","unpack"))
    p.add_argument("src",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    (pack if args.operation=="pack" else unpack)(args.src.resolve(),args.dest.resolve())
