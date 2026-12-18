import json
import subprocess
import time
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cache(cfg):
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    return HERE / ".cache" / (key + ".json")


def fetch(cfg):
    if cfg.get("snapshot"):
        return json.loads(Path(cfg["snapshot"]).read_text())
    if cfg.get("worker_only"):
        data = {"at": int(time.time()), "tasks": [], "warnings": []}
    else:
        host = cfg.get("host", "local")
        cmd = (
            []
            if host == "local"
            else [
                "ssh",
                "-T",
                "-oBatchMode=yes",
                "-oConnectTimeout=7",
                "-oServerAliveInterval=8",
                "--",
                host,
            ]
        )
        source = (
            (HERE / "probe.py").read_text()
            + "\nprint(json.dumps(snapshot("
            + repr(cfg)
            + ")))\n"
        )
        result = subprocess.run(
            cmd + ["python3", "-S", "-"],
            input=source,
            text=True,
            capture_output=True,
            timeout=45,
        )
        if result.returncode:
            raise RuntimeError(
                (result.stderr or "Snapshot failed").strip().splitlines()[-1]
            )
        data = json.loads(result.stdout.strip().splitlines()[-1])
    if cfg.get("worker_root"):
        code = (
            (HERE / "probe.py").read_text()
            + "\nprint(json.dumps(worker_report("
            + repr(cfg)
            + ")))\n"
        )
        worker = subprocess.run(
            [
                "ssh",
                "-T",
                "-oBatchMode=yes",
                "-oConnectTimeout=6",
                "-oBindInterface=en0",
                "-p",
                "5908",
                "-oHostKeyAlias=vega",
                "dutra@192.168.18.4",
                "python3",
                "-S",
                "-",
            ],
            input=code,
            text=True,
            capture_output=True,
            timeout=16,
        )
        if worker.returncode:
            data["warnings"].append("Vega unavailable · showing Bouchet only")
        else:
            report = json.loads(worker.stdout.strip().splitlines()[-1])
            data["vega_counts"] = report["vega_counts"]
            data["other_active"] = report["other_active"]
            extra = report["tasks"]
            tasks = data["tasks"] + extra
            for run in cfg["runs"]:
                ids = [t["oid"] for t in tasks if t["job"] == run["job"]]
                if len(set(ids)) != len(ids) or len(ids) != run["count"]:
                    raise ValueError("Missing or duplicated quasar across machines")
            data["tasks"] = tasks
    p = cache(cfg)
    p.parent.mkdir(exist_ok=True, mode=0o700)
    tmp = p.with_suffix(f".{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(p)
    return data
