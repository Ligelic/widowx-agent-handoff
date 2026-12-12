"""Stage the official RynnBrain 1.1 2B weights from ModelScope via SFTP."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import re
import subprocess
from shlex import quote

SIZE = 4426558864
SHA256 = "2819d84441c27c18c403c1302f60ff1ba2c9cfcdc989657bf6589e8cd11a7e6d"
NAME = "model.safetensors"
CHUNK = 32 * 2**20
PAGE = "https://www.modelscope.cn/models/DAMO_Academy/RynnBrain1.1-2B/resolve/master/model.safetensors"
API = "https://modelscope.cn/api/v1/models/DAMO_Academy/RynnBrain1.1-2B/repo?Revision=master&FilePath=model.safetensors"
SSH = ["-o", "BatchMode=yes", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3"]


def download(folder, start, end):
    ready = folder / f"{NAME}.{start}"
    partial = ready.with_suffix(ready.suffix + ".mspart")
    needed = end - start + 1
    if ready.is_file() and ready.stat().st_size == needed:
        return ready
    for attempt in range(8):
        offset = partial.stat().st_size if partial.exists() else 0
        left = start + offset
        tail = ready.with_suffix(ready.suffix + ".mstail")
        result = subprocess.run([
            "curl.exe", "-fLsS", "--connect-timeout", "10", "--max-time", "130",
            "--range", f"{left}-{end}", "-D", "-", "-o", str(tail),
            PAGE if attempt % 2 == 0 else API
        ], capture_output=True, text=True)
        ranges = re.findall(r"^content-range: bytes (\d+)-(\d+)/(\d+)", result.stdout, re.I | re.M)
        if ranges and tuple(map(int, ranges[-1])) == (left, end, SIZE) and tail.is_file():
            data = tail.read_bytes()
            if 0 < len(data) <= end - left + 1:
                with partial.open("ab") as fd:
                    fd.write(data)
                if partial.stat().st_size == needed:
                    partial.replace(ready)
                    tail.unlink()
                    return ready
    raise RuntimeError(f"Download incomplete: {start}-{end}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, type=Path)
    ap.add_argument("--server", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    folder = args.stage / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    spans = [(start, min(start + CHUNK, SIZE) - 1) for start in range(0, SIZE, CHUNK)]
    target = args.stage / NAME
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(download, folder, lo, hi) for lo, hi in spans]
        for number, task in enumerate(as_completed(tasks), 1):
            task.result()
            if number % 8 == 0 or number == len(tasks):
                print(f"Completed {number}/{len(tasks)} chunks", flush=True)
    digest = hashlib.sha256()
    with target.open("wb") as out:
        for start, _ in spans:
            data = (folder / f"{NAME}.{start}").read_bytes()
            digest.update(data)
            out.write(data)
    if digest.hexdigest() != SHA256:
        raise RuntimeError("Weight SHA-256 mismatch")
    print("Verified local weight SHA-256", flush=True)
    stable = f"{args.root}/models/rynnbrain11-2b/{NAME}"
    incoming = stable + ".modelscope-partial"
    subprocess.run(["ssh.exe", *SSH, args.server, "bash -s"],
                   input=f"set -e\ntouch {quote(incoming)}\n".encode(), check=True)
    batch = f'reput "{target.as_posix()}" "{incoming}"\n'
    for _ in range(4):
        result = subprocess.run(["sftp.exe", "-q", "-b", "-", *SSH, args.server],
                                input=batch, text=True)
        if result.returncode == 0:
            break
    else:
        raise RuntimeError("Weight upload incomplete")
    script = f"set -e\nprintf '%s  %s\\n' '{SHA256}' '{incoming}' | sha256sum -c -\nmv '{incoming}' '{stable}'\n"
    subprocess.run(["ssh.exe", *SSH, args.server, "bash -s"], input=script.encode(), check=True)


if __name__ == "__main__":
    main()
