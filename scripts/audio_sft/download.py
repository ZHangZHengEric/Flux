"""Run in the dataset directory. Keep HF manifests for reproducible verification."""
import concurrent.futures as cf
import hashlib
import json
import subprocess
import time
from pathlib import Path

SOURCES = {
    "gijs/clotho": ("data/train-",),
    "bolshyC/Muse": ("train_cn.jsonl", "cn_part01_of_25.tar"),
    "amaai-lab/MusicBench": ("MusicBench_train.json", "MusicBench.tar.gz"),
    "blanchon/udio_dataset": ("data/0000.tar",),
    "wyzowl/sfx-kit": ("",),
}
CHUNK = 32 * 1024**2


def manifest():
    for repo, names in SOURCES.items():
        name = repo.split("/")[-1]
        tree = Path(("gijs" if name == "clotho" else name) + ".tree")
        if not tree.exists():
            data = subprocess.check_output(["curl", "-fsSL", "--retry", "4",
                f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"])
            json.loads(data)
            tree.write_bytes(data)
        rows = [x for x in json.loads(tree.read_text())
                if x["type"] == "file" and x["path"].startswith(names)]
        if len(rows) != {"clotho": 6, "sfx-kit": 329}.get(name, len(names)):
            raise ValueError((repo, len(rows)))
        for row in rows:
            path = Path(row["path"])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(path)
            yield Path("raw") / name / path, repo, row


def verify(path, row):
    size = row["size"]
    if path.stat().st_size != size:
        raise ValueError(path)
    h = hashlib.sha256() if "lfs" in row else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(4194304), b""):
            h.update(data)
    if h.hexdigest() != row.get("lfs", row)["oid"]:
        raise ValueError(f"checksum mismatch {path}")


def part(path, repo, row, start, stop):
    dest = path.with_name(path.name + f".range-{start}")
    for attempt in range(20):
        offset = start + (dest.stat().st_size if dest.exists() else 0)
        if offset == stop:
            return dest
        host = ("huggingface.co", "hf-mirror.com")[attempt % 2]
        url = f"https://{host}/datasets/{repo}/resolve/main/{row['path']}"
        piece = dest.with_suffix(".tmp-" + str(start))
        result = subprocess.run(["curl", "-fsSL", "--connect-timeout", "20",
            "--max-time", "900", "--speed-limit", "2048", "--speed-time", "60",
            "--max-filesize", str(stop-offset), "-r", f"{offset}-{stop-1}",
            "-w", "%{http_code}", "-o", str(piece), url], stdout=subprocess.PIPE)
        if piece.exists() and (result.stdout == b"206" or
                (result.stdout == b"200" and offset == 0 and stop == row["size"])):
            if 0 < piece.stat().st_size <= stop-offset:
                with dest.open("ab") as out:
                    out.write(piece.read_bytes())
                piece.unlink()
                if dest.stat().st_size == stop-start:
                    return dest
        time.sleep(min(30, attempt+1))
    raise RuntimeError(dest)


def main():
    jobs = sorted(manifest(), key=lambda j: j[2]["size"])
    with cf.ThreadPoolExecutor(16) as pool:
        pending = {}
        for path, repo, row in jobs:
            path.parent.mkdir(exist_ok=True, parents=True)
            if path.exists():
                verify(path, row)
                continue
            tmp = path.with_name(path.name + ".part")
            start = tmp.stat().st_size if tmp.exists() else 0
            pending[path] = (row, tmp, [pool.submit(part, path, repo, row, i,
                min(i+CHUNK, row["size"])) for i in range(start, row["size"], CHUNK)])
        for path, (row, tmp, parts) in pending.items():
            with tmp.open("ab") as out:
                for future in parts:
                    piece = future.result()
                    out.write(piece.read_bytes())
                    out.flush()
                    piece.unlink()
            verify(tmp, row)
            tmp.rename(path)
            print("verified", path, flush=True)
    print("DONE", len(jobs))


if __name__ == "__main__":
    main()
