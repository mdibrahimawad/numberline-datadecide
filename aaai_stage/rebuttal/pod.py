"""RunPod pods for the rebuttal runs, with a hard dollar cap.

Three layers keep the total under BUDGET_USD even if this laptop or session disappears:

  1. ledger    every pod is recorded in rebuttal/runpod_ledger.json with its hourly price
               and deadline; `create` refuses a pod whose worst case (price x hours) plus the
               money already spent plus the worst case of the pods still alive exceeds the cap.
  2. deadline  the pod's start command launches a watchdog *on the pod* before anything else:
               at the deadline it deletes the pod through RunPod's REST API with the pod-scoped
               key every pod receives (fallbacks: runpodctl, then stop). No local process needed.
  3. sync      results are pulled after every job (rebuttal/launch.sh sync), so the deadline
               never destroys anything that is not already on the laptop.

API key: $RUNPOD_API_KEY, else ~/.runpod/config.toml (written by `runpodctl config --apiKey`).

    python -m rebuttal.pod prices --match H100
    python -m rebuttal.pod create --name rb-ckpt --gpu-type "NVIDIA H100 80GB HBM3" --hours 10
    python -m rebuttal.pod status          # spend so far, money left, pods and deadlines
    python -m rebuttal.pod ssh rb-ckpt     # prints the ssh command
    python -m rebuttal.pod delete rb-ckpt  # or: delete all
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path

BUDGET_USD = 200.0
SAFETY = 1.05  # price uncertainty, volume storage, minutes between deadline and deletion
LEDGER = Path(__file__).with_name("runpod_ledger.json")
REST = "https://rest.runpod.io/v1"
GRAPHQL = "https://api.runpod.io/graphql"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"

WATCHDOG = (
    "( sleep {secs}; "
    "curl -s -X DELETE -H \"Authorization: Bearer $RUNPOD_API_KEY\" {rest}/pods/$RUNPOD_POD_ID "
    "|| runpodctl remove pod $RUNPOD_POD_ID "
    "|| curl -s -X POST -H \"Authorization: Bearer $RUNPOD_API_KEY\" {rest}/pods/$RUNPOD_POD_ID/stop "
    ") > /workspace/watchdog.log 2>&1 & "
    "echo $(( $(date +%s) + {secs} )) > /workspace/DEADLINE_EPOCH; "
    "exec /start.sh"
)


def api_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"]
    cfg = Path.home() / ".runpod" / "config.toml"
    if cfg.exists():
        m = re.search(r'api[_]?key\s*=\s*"([^"]+)"', cfg.read_text(), re.I)
        if m:
            return m.group(1)
    raise SystemExit("No RunPod API key: export RUNPOD_API_KEY=... or run `runpodctl config --apiKey ...`")


def rest(method: str, path: str, body: dict | None = None):
    req = urllib.request.Request(REST + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {api_key()}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


def graphql(query: str) -> dict:
    req = urllib.request.Request(GRAPHQL, data=json.dumps({"query": query}).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {api_key()}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
    if out.get("errors"):
        raise SystemExit(f"RunPod GraphQL error: {out['errors']}")
    return out["data"]


# --------------------------------------------------------------------------- #
# ledger
# --------------------------------------------------------------------------- #

def load_ledger() -> dict:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return {"budget_usd": BUDGET_USD, "pods": []}


def save_ledger(led: dict) -> None:
    LEDGER.write_text(json.dumps(led, indent=1))


def accounting(led: dict, now: float | None = None) -> dict:
    """spent: money already billed (start -> min(now, end, deadline)); committed: worst case
    still to come for live pods (now -> deadline)."""
    now = now or time.time()
    spent = committed = 0.0
    for p in led["pods"]:
        end = min(p.get("ended") or now, p["deadline"], now)
        spent += p["usd_per_hour"] * max(0.0, end - p["created"]) / 3600
        if not p.get("ended") and p["deadline"] > now:
            committed += p["usd_per_hour"] * (p["deadline"] - now) / 3600
    return {"spent": spent, "committed": committed,
            "left": led["budget_usd"] - spent * SAFETY - committed * SAFETY}


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

def cmd_prices(a) -> None:
    d = graphql("query { gpuTypes { id displayName memoryInGb securePrice communityPrice "
                "lowestPrice(input: {gpuCount: 1}) { stockStatus } } }")
    for g in sorted(d["gpuTypes"], key=lambda g: g.get("securePrice") or 1e9):
        if a.match.lower() in (g["id"] + g["displayName"]).lower():
            print(f"{g['id']:40s} {g['memoryInGb']:4d} GB  secure ${g.get('securePrice')}/h  "
                  f"community ${g.get('communityPrice')}/h  stock={(g.get('lowestPrice') or {}).get('stockStatus')}")


def gpu_price(gpu_type: str, cloud: str) -> float:
    d = graphql("query { gpuTypes { id securePrice communityPrice } }")
    for g in d["gpuTypes"]:
        if g["id"] == gpu_type:
            price = g["securePrice"] if cloud == "SECURE" else g["communityPrice"]
            if price:
                return float(price)
    raise SystemExit(f"no {cloud} price for {gpu_type!r}; see `python -m rebuttal.pod prices`")


def cmd_create(a) -> None:
    led = load_ledger()
    if any(p["name"] == a.name and not p.get("ended") for p in led["pods"]):
        raise SystemExit(f"a live pod named {a.name} is already in the ledger")
    price = gpu_price(a.gpu_type, a.cloud) * a.gpus
    acc = accounting(led)
    hours = a.hours
    if price * hours * SAFETY > acc["left"]:
        hours = acc["left"] / (price * SAFETY)
        if hours < a.min_hours:
            raise SystemExit(f"budget: ${acc['left']:.2f} left of ${led['budget_usd']:.0f} "
                             f"(spent ${acc['spent']:.2f}, committed ${acc['committed']:.2f}); "
                             f"{a.gpus}x {a.gpu_type} at ${price:.2f}/h allows only {hours:.1f} h")
        print(f"[budget] shortening the deadline to {hours:.1f} h to stay under ${led['budget_usd']:.0f}")
    secs = int(hours * 3600)
    body = {
        "name": a.name, "imageName": a.image, "gpuTypeIds": [a.gpu_type], "gpuCount": a.gpus,
        "cloudType": a.cloud, "containerDiskInGb": a.container_disk, "volumeInGb": a.volume,
        "volumeMountPath": "/workspace", "ports": ["22/tcp"], "supportPublicIp": True,
        "allowedCudaVersions": ["12.8", "12.9"],  # vLLM 0.11 wheels are built for CUDA 12.8
        "env": {"HF_HOME": "/workspace/hf_cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"},
        "dockerStartCmd": ["bash", "-c", WATCHDOG.format(secs=secs, rest=REST)],
    }
    if a.dry_run:
        print(json.dumps(body, indent=1))
        print(f"worst case ${price * hours:.2f} ({hours:.1f} h at ${price:.2f}/h); ${acc['left']:.2f} left")
        return
    pod = rest("POST", "/pods", body)
    price = float(pod.get("costPerHr") or price)  # the price RunPod actually charges
    now = time.time()
    led["pods"].append({"name": a.name, "id": pod["id"], "gpu": a.gpu_type, "gpus": a.gpus, "usd_per_hour": price,
                        "created": now, "deadline": now + secs, "ended": None})
    save_ledger(led)
    print(f"[create] {a.name} = {pod['id']}: {a.gpus}x {a.gpu_type} at ${price:.2f}/h, "
          f"self-deletes in {hours:.1f} h (worst case ${price * hours:.2f})")


def live_pods() -> dict[str, dict]:
    pods = rest("GET", "/pods")
    pods = pods if isinstance(pods, list) else pods.get("pods", [])
    return {p["id"]: p for p in pods}


def cmd_status(a) -> None:
    led = load_ledger()
    live = live_pods()
    now = time.time()
    for p in led["pods"]:
        if not p.get("ended") and p["id"] not in live:
            p["ended"] = min(now, p["deadline"])  # deleted (by us, the watchdog or the console)
    save_ledger(led)
    acc = accounting(led)
    print(f"budget ${led['budget_usd']:.0f}: spent ~${acc['spent']:.2f}, live worst case ${acc['committed']:.2f}, "
          f"left for new pods ${acc['left']:.2f}")
    for p in led["pods"]:
        state = "ended" if p.get("ended") else live.get(p["id"], {}).get("desiredStatus", "?")
        left = (p["deadline"] - now) / 3600
        print(f"  {p['name']:12s} {p['id']:16s} {p['gpus']}x{p['gpu']:28s} ${p['usd_per_hour']:.2f}/h  "
              f"{state:10s} deadline in {left:5.1f} h")
    unknown = set(live) - {p["id"] for p in led["pods"]}
    if unknown:
        print(f"  NOTE: {len(unknown)} pod(s) on the account are not in the ledger: {sorted(unknown)}")


def find(name: str) -> dict:
    led = load_ledger()
    for p in reversed(led["pods"]):
        if p["name"] == name or p["id"] == name:
            return p
    raise SystemExit(f"no pod {name!r} in the ledger")


def ssh_target(name: str) -> tuple[str, int]:
    pod = rest("GET", f"/pods/{find(name)['id']}")
    ip, port = pod.get("publicIp"), (pod.get("portMappings") or {}).get("22")
    if not ip or not port:
        raise SystemExit(f"{name}: no public SSH yet (status {pod.get('desiredStatus')}); retry in a minute")
    return ip, int(port)


def cmd_ssh(a) -> None:
    ip, port = ssh_target(a.name)
    print(f"ssh -o StrictHostKeyChecking=accept-new -i ~/.ssh/id_ed25519 -p {port} root@{ip}")


def cmd_delete(a) -> None:
    led = load_ledger()
    targets = [p for p in led["pods"] if not p.get("ended") and (a.name == "all" or a.name in (p["name"], p["id"]))]
    for p in targets:
        try:
            rest("DELETE", f"/pods/{p['id']}")
        except Exception as exc:  # noqa: BLE001
            print(f"[delete] {p['name']}: {exc}")
            continue
        p["ended"] = time.time()
        print(f"[delete] {p['name']} ({p['id']}) deleted")
    save_ledger(led)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prices")
    s.add_argument("--match", default="H100")
    s = sub.add_parser("create")
    s.add_argument("--name", required=True)
    s.add_argument("--gpu-type", default="NVIDIA H100 80GB HBM3")
    s.add_argument("--gpus", type=int, default=1)
    s.add_argument("--hours", type=float, required=True, help="self-delete deadline")
    s.add_argument("--min-hours", type=float, default=2.0)
    s.add_argument("--cloud", choices=["SECURE", "COMMUNITY"], default="SECURE")
    s.add_argument("--volume", type=int, default=250)
    s.add_argument("--container-disk", type=int, default=60)
    s.add_argument("--image", default=IMAGE)
    s.add_argument("--dry-run", action="store_true")
    sub.add_parser("status")
    s = sub.add_parser("ssh")
    s.add_argument("name")
    s = sub.add_parser("delete")
    s.add_argument("name")
    a = ap.parse_args(argv)
    {"prices": cmd_prices, "create": cmd_create, "status": cmd_status, "ssh": cmd_ssh, "delete": cmd_delete}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
