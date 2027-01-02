#!/usr/bin/env python3
"""Start a test llama-server for a model from config/config.yaml.

The argument list is built the same way llama-switch builds it
(llamaServerEngine.BuildArgs in src/engine_llama.go): model fields, then
backend.common_args minus flags the model overrides, then extra_args.
On top of that you can change flags for the experiment:

  launch.py qwen-27b                             # exactly what llama-switch runs
  launch.py qwen-27b -- --spec-draft-n-max 4     # replace one flag
  launch.py qwen-27b --drop spec-draft-model,spec-draft-device \\
      -- -m /path/other.gguf --spec-type draft-mtp
  launch.py qwen-27b --print                     # show the command, don't run
  launch.py qwen4-35b --env QE_KV_BITS=4         # QEngine model, one setting changed
  launch.py --stop                               # kill the test server

Every flag after "--" replaces the same flag (and its values) wherever it
appears in the built list. Spell flags the way config.yaml does (for
example "--override-tensor", not "-ot"), otherwise both copies are passed.

QEngine models (engine: qengine, a "podman run" line in args) run the same
container under the name "ctxtest"; change their settings with --env.

The server listens on 127.0.0.1:$CTXTEST_PORT (default 8300), logs to
work/<name>.log, and this script waits until /health answers, then prints
nvidia-smi free memory per GPU. Stop llama-switch first
(systemctl --user stop llama-switch) so nothing else loads a model.
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json  # noqa: E402

from _common import PORT, REPO, URL, gpu_free, work_path  # noqa: E402


def expand(s):
    """Mirror of expand() in src/config.go: ~ and $VAR in each ':' part."""
    parts = []
    for p in str(s).split(":"):
        if p == "~" or p.startswith("~/"):
            p = os.path.expanduser(p)
        parts.append(os.path.expandvars(p))
    return ":".join(parts)


def flag_name(tok):
    if not tok.startswith("-") or len(tok) == 1:
        return None
    try:
        float(tok)
        return None
    except ValueError:
        pass
    return tok.split("=", 1)[0]


def drop_flags(args, names):
    """Remove each flag in names together with its values (tokens up to the next flag)."""
    out, skipping = [], False
    for tok in args:
        n = flag_name(tok)
        if n is not None:
            skipping = n in names
        if not skipping:
            out.append(tok)
    return out


CONTAINER = "ctxtest"


def build_qengine(m, be, changes):
    """The model's own "podman run" line with the test port and container name, and changed -e settings."""
    a = [expand(str(x).replace("{port}", str(PORT))) for x in m["args"]]
    if a[:1] != ["run"]:
        sys.exit(f"{m['id']}: expected args to start with \"run\"")
    a = [f"--name={CONTAINER}" if x.startswith("--name=") else x for x in a]
    for kv in changes:
        key = kv.split("=", 1)[0] + "="
        old = [i for i, x in enumerate(a) if x.startswith(key) and a[i - 1] == "-e"]
        if old:
            a[old[0]] = kv
        else:
            a[1:1] = ["-e", kv]
    env = dict(os.environ)
    env.update({k: expand(v) for k, v in (m.get("env") or {}).items()})
    return expand(m["binary"]), a, env, expand(be.get("workdir", "~"))


def build(cfg, mid, changes=()):
    be = cfg.get("backend", {})
    m = next((x for x in cfg["models"] if x.get("id") == mid
              or str(x.get("name", "")).lower() == mid.lower()), None)
    if m is None:
        sys.exit(f"model {mid!r} not in config; ids: " + ", ".join(x["id"] for x in cfg["models"]))
    if m.get("engine") == "qengine":
        return build_qengine(m, be, changes)
    if changes:
        sys.exit("--env is for QEngine models; use flags after -- instead")
    if m.get("args"):
        sys.exit(f"{mid} uses a raw args list; launch it by hand")
    a = ["-m", expand(m["path"])]
    if m.get("mmproj"):
        a += ["--mmproj", expand(m["mmproj"])]
    if m.get("name"):
        a += ["--alias", m["name"]]
    a += ["-c", str(m.get("context_size", 0))]
    if m.get("parallel"):
        a += ["--parallel", str(m["parallel"])]
    if m.get("devices"):
        a += ["--device", ",".join(m["devices"])]
    if m.get("tensor_split"):
        a += ["--tensor-split", str(m["tensor_split"])]
    cc = m.get("ctx_checkpoints") or be.get("ctx_checkpoints")
    if cc:
        a += ["--ctx-checkpoints", str(cc)]
    cr = m["cache_ram"] if "cache_ram" in m else be.get("cache_ram")
    if cr is not None and (cr != 0 or "cache_ram" in m):
        a += ["--cache-ram", str(cr)]
    a += ["--host", "127.0.0.1", "--port", str(PORT)]
    extra = [str(x) for x in m.get("extra_args", [])]
    common = [str(x) for x in be.get("common_args", [])]
    a += drop_flags(common, {flag_name(t) for t in extra if flag_name(t)})
    a += extra
    binary = expand(m.get("binary") or be["binary"])
    env = dict(os.environ)
    env.update({k: expand(v) for k, v in (be.get("env") or {}).items()})
    env.update({k: expand(v) for k, v in (m.get("env") or {}).items()})
    return binary, a, env, expand(be.get("workdir", "~"))


def qengine_version(args):
    image = next((x for x in args if "qengine:" in x or "qengine@" in x), "")
    p = subprocess.run(["podman", "image", "inspect", "--format",
                        '{{index .Config.Labels "org.opencontainers.image.version"}} {{.Digest}}', image],
                       capture_output=True, text=True)
    return f"QEngine {p.stdout.strip() or image}"


def engine_version(binary, env):
    try:
        out = subprocess.run([binary, "--version"], env=env, capture_output=True, text=True, timeout=60)
        return " | ".join(l.strip() for l in (out.stdout + out.stderr).splitlines()
                          if l.startswith(("version", "built")))
    except Exception as e:
        return f"unknown ({e})"


def write_run(o, cfg, binary, args, env, free, load_s, log):
    """Record what is running in work/run.json; the test scripts copy it into each result."""
    m = next(x for x in cfg["models"] if x.get("id") == o.model or str(x.get("name", "")).lower() == o.model.lower())
    qe = m.get("engine") == "qengine"
    if qe:  # QE_MODEL is the path inside the container
        path = next((x.split("=", 1)[1] for x in args if x.startswith("QE_MODEL=")), "")
        path = os.path.join(next((x.split(":")[0] for x in args if x.endswith(":/app/models:ro")), ""),
                            os.path.basename(path))
    else:
        path = expand(m["path"])
    variant = o.name if o.name and o.name != m["id"] else None
    changed = bool(o.drop or o.overrides or o.binary or o.env)
    if changed and not variant:
        variant = "custom"
    rec = {
        "model": m["id"],
        "variant": variant,
        "production": not changed,
        "overrides": {"drop": o.drop, "flags": o.overrides, "binary": o.binary, "env": o.env},
        "binary": binary,
        "engine": qengine_version(args) if qe
        else engine_version(binary, env),
        "args": args,
        "gguf": os.path.basename(path),
        "gguf_bytes": os.path.getsize(path) if os.path.isfile(path) else None,
        "mmproj": os.path.basename(expand(m["mmproj"])) if m.get("mmproj") else None,
        "context": m.get("context_size"),
        "context_per_slot": (m.get("context_size") or 0) // (m.get("parallel") or 1) or None,
        "tokenizer": os.path.join(path, "tokenizer.json") if qe else None,
        "idle_free_mib": free,
        "load_seconds": round(load_s),
        "launched": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "log": log,
    }
    with open(work_path("run.json"), "w") as f:
        json.dump(rec, f, indent=1)


def stop():
    if shutil.which("podman") and not subprocess.run(["podman", "container", "exists", CONTAINER]).returncode:
        subprocess.run(["podman", "stop", "-t", "20", CONTAINER], capture_output=True)
    out = subprocess.run(["pgrep", "-f", f"llama-server.*--port {PORT}( |$)"],
                         capture_output=True, text=True).stdout.split()
    for pid in out:
        os.kill(int(pid), signal.SIGTERM)
    for _ in range(30):
        if not subprocess.run(["pgrep", "-f", f"llama-server.*--port {PORT}( |$)"],
                              capture_output=True).stdout:
            return
        time.sleep(1)


def main():
    argv = sys.argv[1:]
    overrides = []
    if "--" in argv:
        i = argv.index("--")
        argv, overrides = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?")
    p.add_argument("--config", default=os.path.join(REPO, "config", "config.yaml"))
    p.add_argument("--name", help="log name (default: model id)")
    p.add_argument("--drop", action="append", default=[], metavar="FLAG",
                   help="remove FLAG (without leading dashes, comma-separated or repeated) and its values")
    p.add_argument("--binary", help="run this llama-server instead of the configured one (e.g. for an A/B)")
    p.add_argument("--env", action="append", default=[], metavar="K=V", help="QEngine models: change or add one setting")
    p.add_argument("--print", action="store_true", help="print the command and exit")
    p.add_argument("--stop", action="store_true", help="stop the test server and exit")
    p.add_argument("--timeout", type=int, default=300)
    o = p.parse_args(argv)
    o.overrides = overrides
    if o.stop:
        stop()
        if os.path.exists(work_path("run.json")):
            os.remove(work_path("run.json"))
        return
    if not o.model:
        p.error("model id required")

    cfg = yaml.safe_load(open(o.config))
    binary, args, env, wd = build(cfg, o.model, o.env)
    if binary.endswith("podman") and (o.drop or overrides or o.binary):
        sys.exit("QEngine models take --env, not --drop, --binary or flags after --")
    if o.drop:
        names = {n if n.startswith("-") else ("-" if len(n) == 1 else "--") + n
                 for d in o.drop for n in d.split(",") if n}
        args = drop_flags(args, names)
    if overrides:
        args = drop_flags(args, {flag_name(t) for t in overrides if flag_name(t)}) + overrides
    if o.binary:
        binary = os.path.expanduser(o.binary)
    if o.print:
        print(binary, " ".join(f"'{x}'" if any(c in x for c in " |()[]\\*") else x for x in args))
        return

    stop()
    log = work_path(f"{o.name or o.model}.log")
    with open(log, "w") as lf:
        lf.write(" ".join([binary] + args) + "\n\n")
        lf.flush()
        proc = subprocess.Popen([binary] + args, env=env, cwd=wd, stdout=lf, stderr=subprocess.STDOUT,
                                start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < o.timeout:
        if proc.poll() is not None:
            print(f"DIED (exit {proc.returncode}); last lines of {log}:")
            lines = open(log, errors="replace").read().splitlines()
            print("\n".join(l for l in lines[-40:] if " E " in l or "error" in l.lower() or "memory" in l) or "\n".join(lines[-15:]))
            sys.exit(1)
        try:
            urllib.request.urlopen(URL + "/health", timeout=2)
            free = gpu_free()
            write_run(o, cfg, binary, args, env, free, time.time() - t0, log)
            print(f"UP after {time.time() - t0:.0f}s on {URL}; idle free: "
                  + "  ".join(f"GPU{i} {v} MiB" for i, v in enumerate(free)))
            return
        except Exception:
            time.sleep(2)
    print(f"TIMEOUT after {o.timeout}s; see {log}")
    sys.exit(1)


if __name__ == "__main__":
    main()
