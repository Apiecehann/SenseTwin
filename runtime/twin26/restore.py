"""Install from the private archive into a new directory. No source tree or data overwritten."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from paths import CODE,file_sha256


def install(src,root,checkpoint,data):
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    lock=json.loads((CODE/"assets.lock.json").read_bytes())
    pack=src/"runtime.tar.gz"
    inventory=src/"inventory.json"
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        target=Path(tmp)/"runtime"
        shutil.copytree(CODE,target/"code",ignore=shutil.ignore_patterns(".git","__pycache__","*.pyc"))
        for key,path,dest in (("inventory",inventory,"inventory.json"),("archive",pack,"runtime.tar.gz"),
                              ("checkpoint",checkpoint,"checkpoint-4frames.pth")):
            shutil.copyfile(path,target/dest)
            if file_sha256(target/dest)!=lock[key]:
                raise ValueError("Digest mismatch "+key)
        with tarfile.open(target/"runtime.tar.gz","r:gz") as tar:
            for item in tar:
                if not (item.isfile() or item.isdir()) or Path(item.name).parts[0]!="assets":
                    raise ValueError(item.name)
                tar.extract(item,target,filter="data")
        (target/"runtime.tar.gz").unlink()
        model=target/"assets/models/checkpoint-4frames.pth"
        (target/"checkpoint-4frames.pth").rename(model)
        model.chmod(0o600)
        if data:
            if not data.is_dir():
                raise FileNotFoundError(data)
            (target/"data").symlink_to(data.resolve())
        for script in [*(target/"code").glob("*.sh"),target/"code"/"twin26"]:
            script.chmod(0o755)
        env=dict(os.environ,TWIN26_HOME=str(target))
        subprocess.run(["bash",str(target/"code/bind.sh")],env=env,check=True)
        subprocess.run([sys.executable,"-B",str(target/"code/lock.py")],env=env,check=True)
        target.rename(root)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("archive_dir","destination","checkpoint"):
        p.add_argument(name,type=Path)
    p.add_argument("--data",type=Path)
    args=p.parse_args()
    install(args.archive_dir.resolve(),args.destination.absolute(),args.checkpoint,args.data)
