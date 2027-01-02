#!/usr/bin/python3
"""Keep the QEngine container images up to date without disturbing anyone.

  qengine-update.py                 # what the daily timer runs
  qengine-update.py --check         # only say what is installed and available
  qengine-update.py --version 2.7.1 # go to this version instead of the newest

config.yaml starts QEngine from two local tags, localhost/qengine:current and
:current-vision, so an update moves the tags and reloads the model; llama-switch
keeps running, and so do the other models. One run:

  1. Compare the installed version with the newest X.Y.Z tag in the registry
     and pull it (not on a metered network).
  2. Wait until no QEngine model is loaded, or none has had a request for 15
     minutes (--idle-minutes).
  3. Unload the model, move the tags (the old images become :previous and
     :previous-vision) and test every QEngine model with one question. The
     model that was loaded comes last and stays loaded.
  4. If a model does not start or answer, go back to the old version, reload,
     and never try that version again (it stays in the state file as "bad").
  5. Remove every other QEngine image: only the current and the previous
     version are kept.

A test never interrupts anyone: while some language model was used in the last
15 minutes, it waits. State: ~/.local/share/qengine/update-state.json.
"""
import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
CONFIG = os.environ.get("LLAMA_SWITCH_CONFIG", os.path.join(REPO, "config", "config.yaml"))
STATE = os.path.expanduser("~/.local/share/qengine/update-state.json")
REMOTE = "ghcr.io/bpx03/qengine"
LOCAL = "localhost/qengine"
POLL = 30  # seconds between looks while waiting


class Unreachable(Exception):
    """llama-switch does not answer: nothing can be said about the image."""


def log(*a):
    print(*a, flush=True)


def podman(*args, check=True):
    p = subprocess.run(["podman", *args], capture_output=True, text=True)
    if check and p.returncode:
        raise RuntimeError(f"podman {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout.strip() if not p.returncode else None


def notify(text):
    try:
        subprocess.run(["notify-send", "-a", "llama-switch", "QEngine update", text], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pass  # the journal has it


def key(version):
    return tuple(int(x) for x in version.split("."))


# ── State ─────────────────────────────────────────────────────

def load_state():
    try:
        with open(STATE) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def save_state(state):
    with open(STATE + ".tmp", "w") as f:
        json.dump(state, f, indent=1)
    os.replace(STATE + ".tmp", STATE)


# ── Images ────────────────────────────────────────────────────

def image_id(ref):
    return podman("image", "inspect", "--format", "{{.Id}}", ref, check=False)


def image_version(ref):
    return podman("image", "inspect", "--format", '{{index .Config.Labels "org.opencontainers.image.version"}}', ref,
                  check=False)


def newest(suffixes):
    """The highest plain X.Y.Z tag that exists for every image variant in use."""
    with urllib.request.urlopen(f"https://ghcr.io/token?scope=repository:{REMOTE.split('/', 1)[1]}:pull", timeout=60) as r:
        token = json.load(r)["token"]
    tags, url = set(), f"https://ghcr.io/v2/{REMOTE.split('/', 1)[1]}/tags/list?n=1000"
    while url:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            tags |= set(json.load(r)["tags"])
            link = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        url = urllib.parse.urljoin(url, link[1]) if link else None
    versions = [t for t in tags if re.fullmatch(r"\d+(\.\d+)+", t) and all(t + s in tags for s in suffixes)]
    return max(versions, key=key)


def metered():
    p = subprocess.run(["busctl", "get-property", "org.freedesktop.NetworkManager", "/org/freedesktop/NetworkManager",
                        "org.freedesktop.NetworkManager", "Metered"], capture_output=True, text=True)
    return p.stdout.split()[-1:] in (["1"], ["3"])  # yes, or guessed yes


def point(suffixes, version):
    """Move :current to version, keeping what it pointed to as :previous."""
    for s in suffixes:
        if image_id(f"{LOCAL}:current{s}") != image_id(f"{REMOTE}:{version}{s}"):
            podman("tag", f"{LOCAL}:current{s}", f"{LOCAL}:previous{s}")
            podman("tag", f"{REMOTE}:{version}{s}", f"{LOCAL}:current{s}")


def clean_up(suffixes):
    """Remove every QEngine image except the current and the previous one."""
    keep = {image_id(f"{LOCAL}:{t}{s}") for t in ("current", "previous") for s in suffixes}
    for line in (podman("images", "--no-trunc", "--format", "{{.ID}} {{.Repository}}:{{.Tag}}") or "").splitlines():
        iid, ref = line.split(" ", 1)
        if ref.rsplit(":", 1)[0] in (REMOTE, LOCAL) and iid.removeprefix("sha256:") not in keep:
            target = iid if ref.endswith("<none>") else ref
            log(f"removing old image {ref}", "" if podman("rmi", target, check=False) is not None else "(failed)")


# ── llama-switch ──────────────────────────────────────────────

class Switch:
    def __init__(self, cfg, idle):
        srv = cfg["server"]
        self.url, self.idle = f"http://{srv['host']}:{srv['port']}", idle
        self.headers = {"Content-Type": "application/json"}
        if srv.get("api_key"):
            self.headers["Authorization"] = "Bearer " + os.path.expandvars(srv["api_key"])

    def call(self, path, body=None, timeout=30):
        """(HTTP status, JSON)"""
        req = urllib.request.Request(self.url + path, json.dumps(body).encode() if body else None, self.headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, {"error": e.read().decode(errors="replace")[:500]}
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise Unreachable(str(e)) from e

    def llms(self):
        """Loaded models, without the speech models (they have a card of their own)."""
        status, r = self.call("/v1/loaded")
        if status != 200:
            raise Unreachable(f"/v1/loaded: {status}")
        return [m for m in r["data"] if m.get("engine") != "audiocpp"]

    def busy(self, models):
        return [m["id"] for m in models if m["in_flight"] or m.get("idle_seconds", 0) < self.idle]

    def wait_quiet(self, what, engine=None):
        """Wait until every loaded model (of this engine) is idle; return those models."""
        said = None
        while True:
            try:
                models = [m for m in self.llms() if engine in (None, m.get("engine"))]
                busy = self.busy(models)
                if not busy:
                    return models
                why = f"{', '.join(busy)} was used in the last {self.idle / 60:g} minutes"
            except Unreachable:
                why = "llama-switch does not answer"
            if why != said:
                log(f"waiting to {what}: {why}")
                said = why
            time.sleep(POLL)

    def unload(self, name):
        return self.call("/models/unload", {"model": name}, 120)[0] == 200  # 409: a request came in

    def works(self, name):
        """Load the model and ask it one question. Twice, in case something else got in the way."""
        for _ in range(2):
            t0 = time.time()
            status, r = self.call("/models/load", {"model": name}, 1500)
            if status == 200:
                took = time.time() - t0
                status, r = self.call("/v1/chat/completions", {
                    "model": name, "max_tokens": 4000,
                    "messages": [{"role": "user", "content": "What is 17 + 25? Reply with the number only."}]}, 1500)
                text = (r["choices"][0]["message"].get("content") or "") if status == 200 else r.get("error")
                if status == 200 and "42" in text:
                    log(f"{name}: loaded in {took:.0f} s and answers")
                    return True
                log(f"{name}: bad answer ({status}): {str(text)[:300]!r}")
            else:
                log(f"{name}: does not load ({status}): {r.get('error')}")
        return False


# ── Swap ──────────────────────────────────────────────────────

def test_all(sw, state):
    """Test each QEngine model still pending; False as soon as one fails. Models that were loaded are put back."""
    while state["pending"]:
        name = state["pending"][0]
        loaded = [m["id"] for m in sw.wait_quiet(f"test {name}")]
        if loaded:  # the user loaded something since; that is what has to come back
            state["restore"] = loaded
            save_state(state)
        if not all([sw.unload(other) for other in loaded]):
            continue  # a request came in: wait again
        if not sw.works(name):
            return False
        state["pending"].pop(0)
        if name in state["restore"]:
            state["restore"].remove(name)
        else:
            sw.unload(name)
        save_state(state)
    restore(sw, state)
    return True


def restore(sw, state):
    if not sw.llms():  # else somebody already uses another model
        for name in state["restore"]:
            log(f"loading {name} again: {'ok' if sw.call('/models/load', {'model': name}, 1500)[0] == 200 else 'FAILED'}")
    state["restore"] = []


def finish_swap(sw, state, suffixes, models):
    """Test the version that :current points to; go back if it does not work."""
    version, names = state["testing"], [m["name"] for m in models]
    point(suffixes, version)  # does nothing unless the last run was interrupted in between
    if test_all(sw, state):
        log(f"QEngine {version} is in use")
        ok = True
    else:
        log(f"QEngine {version} failed; going back to {state['from']}")
        failed = state["pending"][0]
        for name in names:
            sw.unload(name)
        for s in suffixes:
            podman("tag", f"{LOCAL}:previous{s}", f"{LOCAL}:current{s}")
        if sw.works(failed):
            state.setdefault("bad", []).append(version)
        else:
            log(f"{failed} does not work with {state['from']} either, so {version} may not be to blame; will try it again")
        if failed not in state["restore"]:
            sw.unload(failed)
        restore(sw, state)
        notify(f"QEngine {version} failed with {failed}. Back on {state['from']}.")
        ok = False
    for k in ("testing", "from", "pending", "restore"):
        state.pop(k, None)
    save_state(state)
    clean_up(suffixes)
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="show the installed and the newest version and exit")
    p.add_argument("--version", help="install this version instead of the newest (also one marked bad)")
    p.add_argument("--idle-minutes", type=float, default=15)
    o = p.parse_args()

    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    models, suffixes = [], set()
    for m in cfg["models"]:
        for a in m.get("args") or []:
            if str(a).startswith(f"{LOCAL}:current"):
                models.append(m)
                suffixes.add(a.removeprefix(f"{LOCAL}:current"))
    if not models:
        sys.exit(f"no model in {CONFIG} uses {LOCAL}:current")
    suffixes = sorted(suffixes)
    missing = [s for s in suffixes if not image_id(f"{LOCAL}:current{s}")]
    if missing:
        sys.exit(f"missing local image tag: {', '.join(f'{LOCAL}:current{s}' for s in missing)}")

    lock = open(STATE + ".lock", "w")
    if not o.check:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("another update is running")
    state = load_state()
    sw = Switch(cfg, o.idle_minutes * 60)

    if state.get("testing") and not o.check:
        log(f"continuing the interrupted test of QEngine {state['testing']}")
        if not finish_swap(sw, state, suffixes, models):
            sys.exit(1)

    installed = min((image_version(f"{LOCAL}:current{s}") for s in suffixes), key=key)
    target = o.version or newest(suffixes)
    log(f"QEngine installed: {installed}, {'wanted' if o.version else 'newest'}: {target}"
        + (" (failed before, skipped)" if target in state.get("bad", []) and not o.version else ""))
    if o.check:
        return
    if not o.version and (key(target) <= key(installed) or target in state.get("bad", [])):
        return
    if target == installed:
        return
    for s in suffixes:
        if not image_id(f"{REMOTE}:{target}{s}"):
            if metered():
                log("metered network, not downloading now")
                return
            log(f"pulling {REMOTE}:{target}{s}")
            podman("pull", "-q", f"{REMOTE}:{target}{s}")

    while True:
        loaded = [m["id"] for m in sw.wait_quiet(f"swap to {target}", "qengine")]
        if all([sw.unload(name) for name in loaded]):
            break
    names = [m["name"] for m in models]
    state.update({"testing": target, "from": installed, "restore": loaded,
                  "pending": [n for n in names if n not in loaded] + loaded})
    save_state(state)
    point(suffixes, target)
    log(f"swapped {installed} -> {target}")
    if not finish_swap(sw, state, suffixes, models):
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except (Unreachable, RuntimeError, OSError) as e:
        log(f"stopped: {e}; the next run carries on from here")
        sys.exit(75)  # the systemd unit tries again in 15 minutes
