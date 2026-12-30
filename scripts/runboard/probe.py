"""Read-only Slurm snapshot. Sent to the login node over stdin. Standard library only."""

import csv
import getpass
import json
import os
import re
import subprocess
import time
from pathlib import Path


def run(args):
    env = dict(os.environ, PATH="/opt/slurm/current/bin:" + os.environ["PATH"])
    p = subprocess.run(
        args,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=15,
    )
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[-250:] or args[0] + " failed")
    return p.stdout.splitlines()


def tail(path):
    try:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 8192))
            return f.read().decode(errors="replace"), int(os.fstat(f.fileno()).st_mtime)
    except OSError:
        return "", 0


def progress(err, out, cfg):
    clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", err)
    lines = [s.strip() for s in clean.splitlines() if s.strip()]
    info = {"phase": "Starting", "log": (lines or out.splitlines() or [""])[-1][-160:]}
    starts = re.findall(r"FAST16 (\d+) ", out)
    if "WIN16 " in out:
        info["phase"] = "Adam setup"
    elif starts:
        info.update(phase="Fast starts", n=int(starts[-1]) + 1, total=16)
    for line in reversed(lines):
        m = re.search(r"(\d+)\s*/\s*(\d+)\s*\[([^]]*)", line)
        if not m:
            continue
        n, total = map(int, m.group(1, 2))
        if total <= 1:
            continue
        eta = re.search(r"<(\d+(?::\d+){1,2})", m[3])
        warm, draws = cfg.get("warmup", 0), cfg.get("draws", 0)
        phase = cfg.get("steps", {}).get(str(total), "Working")
        sampler = warm + draws == total and draws
        if sampler:
            if n < warm or (n == warm and "warmup" in line):
                phase, total, eta = "Warmup", warm, None
            else:
                phase, n, total = "Sampling", n - warm, draws
        elif "warmup" in line.lower():
            phase = "Warmup"
        elif "sample:" in line.lower():
            phase = "Sampling"
        if n >= total:
            phase = {
                "Continuum": "Adam setup",
                "Full Adam": "NUTS setup",
                "Sampling": "Saving",
                "Warmup": "NUTS setup",
            }.get(phase, "Finishing")
            info = {"phase": phase}
        else:
            info = dict(phase=phase, n=n, total=total, eta=eta.group(1) if eta else "")
            if phase == "Warmup" and n:
                speed = re.search(r"([\d.]+)\s*(it/s|s/it)", m[3])
                if speed and float(speed[1]):
                    rate = float(speed[1])
                    secs = int((total - n) * (rate if speed[2] == "s/it" else 1 / rate))
                    info["eta"] = "%d:%02d" % divmod(secs, 60)
        info["log"] = line[-160:]
        break
    return info


def snapshot(cfg):
    root = Path(cfg.get("root", ".")).expanduser()
    jobs = {str(r["job"]): r for r in cfg["runs"]}
    if not all(k.isdigit() for k in jobs):
        raise ValueError("Expected numeric array IDs")

    def rows(k):
        if not cfg.get(k):
            return []
        with (root / cfg[k]).open() as f:
            return list(csv.DictReader(f))

    sample = rows("sample")
    verified = {(r["arm"], r["id"]): r for r in rows("results")}
    tasks, warnings = {}, []
    live = run(
        ["squeue", "-h", "-r", "-u", getpass.getuser(), "-o", "%F|%K|%t|%M|%N|%R"]
    )
    for line in live:
        job, i, state, elapsed, node, reason = line.strip().split("|", 5)
        if job not in jobs:
            continue
        idx = int(i) if i.isdigit() and int(i) < 4294967294 else 0
        tasks[job, idx] = dict(code=state, elapsed=elapsed, node=node, reason=reason)
    if any(
        sum(j == k for j, i in tasks) < r.get("slurm_count", r["count"])
        for k, r in jobs.items()
    ):
        try:
            ac = run(
                [
                    "sacct",
                    "-X",
                    "-nP",
                    "-u",
                    getpass.getuser(),
                    "-j",
                    ",".join(jobs),
                    "--format=JobID,State,Elapsed,NodeList,ExitCode",
                ]
            )
            for line in ac:
                name, code, elapsed, node, exitcode = line.split("|")[:5]
                j, _, idx = name.partition("_")
                if j in jobs and (idx.isdigit() or not idx):
                    tasks.setdefault(
                        (j, int(idx or 0)),
                        dict(
                            code=code.split()[0],
                            elapsed=elapsed,
                            node=node,
                            reason=exitcode,
                        ),
                    )
        except Exception as e:
            warnings.append(str(e))
    logs = list(root.glob(cfg["log_dir"])) if cfg.get("log_dir") else [root]
    data = []
    for j, r in jobs.items():
        base = r.get("first", 0)
        if cfg.get("sample") and len(sample) != r.get("slurm_count", r["count"]):
            raise ValueError("Sample length does not match array size")
        for offset in range(r.get("slurm_count", r["count"])):
            idx = base + offset
            t = tasks.get((j, idx), dict(code="?"))
            s = sample[offset] if sample else {}
            oid = s.get("id", s.get("object_id", ""))
            t.update(job=j, index=idx, oid=oid, z=s.get("z"), faint=s.get("faint"))
            v = verified.get((r["key"], oid))
            if not cfg.get("results") and t["code"] in ("CD", "COMPLETED"):
                t["verified"] = True
            if v is not None:
                t.update(verified=True, div=v.get("div"), depth=v.get("depth"))
            if t["code"] in (
                "R",
                "CG",
                "RUNNING",
                "FAILED",
                "TIMEOUT",
                "OUT_OF_MEMORY",
            ) and cfg.get("log_pattern"):
                stem = cfg["log_pattern"].format(job=j, index=idx)
                for folder in logs:
                    err, a = tail(folder / (stem + ".err"))
                    out, b = tail(folder / (stem + ".out"))
                    if a or b:
                        t.update(progress(err, out, cfg), mtime=max(a, b))
                        break
            data.append(t)
    return dict(at=int(time.time()), tasks=data, warnings=warnings)


def worker_report(cfg):
    tasks = worker_snapshot(cfg)
    counts = {}
    other_active = []
    for name, root in cfg.get("vega_groups", {}).items():
        try:
            group = tasks if root == cfg["worker_root"] else worker_snapshot(dict(cfg, worker_root=root))
            counts[name] = sum(t["code"] == "R" for t in group)
            if root != cfg["worker_root"]:
                other_active.extend(
                    dict(t, index="VB" + t["index"][1:], sample_group=name)
                    for t in group if t["code"] == "R"
                )
            else:
                for t in tasks:
                    t["sample_group"] = name
        except OSError:
            counts[name] = None
    return {"tasks": tasks, "vega_counts": counts, "other_active": other_active}


def worker_snapshot(cfg):
    """Map secondary host log files to the same experiment arms."""
    root = Path(cfg["worker_root"]).expanduser()
    sample = list(csv.DictReader((root / "vega.csv").open()))
    verified = {
        (r["arm"], r["id"]): r for r in csv.DictReader((root / "raw.csv").open())
    }
    tasks = []
    for r in cfg["runs"]:
        for i, s in enumerate(sample):
            stem = root / "logs" / (r["key"] + "_" + str(i))
            start = stem.with_suffix(".start")
            rc = stem.with_suffix(".rc")
            t = dict(
                job=r["job"],
                index="V" + str(i),
                machine="Vega",
                oid=s["id"],
                z=s["z"],
                faint=s["faint"],
                code="PD",
                reason="Worker queue",
            )
            if start.exists():
                t["code"] = "R"
                t["reason"] = ""
                end = time.time()
                if rc.exists() and rc.stat().st_size:
                    end = rc.stat().st_mtime
                    t["code"] = (
                        "COMPLETED" if rc.read_text().strip() == "0" else "FAILED"
                    )
                dt = int(end - start.stat().st_mtime)
                t["elapsed"] = "%d:%02d:%02d" % (dt // 3600, dt // 60 % 60, dt % 60)
                err, a = tail(stem.with_suffix(".err"))
                out, b = tail(stem.with_suffix(".out"))
                t.update(progress(err, out, cfg), mtime=max(a, b))
                if stem.with_suffix(".paused").exists() and not rc.exists():
                    t.update(code="PD", reason="Paused", phase="Paused", eta="")
            v = verified.get((r["key"], s["id"]))
            if v:
                t.update(verified=True, div=v.get("div"), depth=v.get("depth"))
            tasks.append(t)
    return tasks
