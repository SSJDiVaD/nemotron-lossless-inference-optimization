#!/usr/bin/env python3
"""Dedicated-endpoint lifecycle for the provider comparison: discover shapes, create, wait, describe, delete.

  endpoint.py discover --provider fireworks|together|all            # list hardware shapes for the model (no spend)
  endpoint.py create   --provider P --shape S --state-file F         # create 1-replica dedicated endpoint (SPENDS MONEY)
  endpoint.py wait     --state-file F [--timeout-min 60]            # until a real chat completion returns 200
  endpoint.py describe --state-file F                               # endpoint metadata -> stdout (JSON)
  endpoint.py delete   --state-file F                               # idempotent teardown

Providers:
  fireworks : REST API (https://api.fireworks.ai/v1/accounts/{account}/...). Env: FIREWORKS_API_KEY, FIREWORKS_ACCOUNT_ID
  together  : official `tg` CLI (Together CLI >= 3.0). Env: TOGETHER_API_KEY (+ optional TOGETHER_PROJECT_ID)
  mock      : local mock server (bench/provider/mock_server.py) for free end-to-end tests

The state file (JSON) records everything needed to reach and tear down the endpoint, and is written BEFORE waiting,
so a crashed or cancelled run can always be cleaned up (the GitHub workflow's always() teardown job reads it).
Stdlib only.
"""
import argparse, json, os, re, shutil, subprocess, sys, time, urllib.error, urllib.request
import socket

# Force IPv4: on networks with broken IPv6, urllib hangs on the AAAA address (curl falls back; urllib doesn't).
_orig_getaddrinfo = socket.getaddrinfo
socket.getaddrinfo = lambda host, port, family=0, *a, **k: _orig_getaddrinfo(host, port, socket.AF_INET, *a, **k)

FW_API = os.environ.get("FIREWORKS_API_BASE", "https://api.fireworks.ai/v1")  # overridable for tests
FW_INFER = "https://api.fireworks.ai/inference/v1"
FW_MODELS = ["accounts/fireworks/models/nvidia-nemotron-3p5-super-vl-120b-a12b-nvfp4"]
TG_INFER = "https://api.together.xyz/v1"
TG_MODEL_PATTERN = r"(?i)nemotron.*3\.?5.*super"
UA = {"User-Agent": "nemotron-provider-bench/1.0"}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def http(method, url, key, body=None, timeout=60):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", **UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read()[:2000].decode("utf-8", "replace")}
    except (urllib.error.URLError, TimeoutError) as e:
        return 0, {"error": repr(e)}


def env(name):
    v = os.environ.get(name)
    if not v:
        sys.exit(f"missing env var {name}")
    return v


def run(cmd, check=True):
    log("+", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.stdout.strip():
        log(r.stdout.strip()[-4000:])
    if r.stderr.strip():
        log(r.stderr.strip()[-2000:])
    if check and r.returncode != 0:
        sys.exit(f"command failed ({r.returncode}): {' '.join(cmd)}")
    return r


# ----------------------------------------------------------------------------------------------- Fireworks (REST)
def fw_discover():
    key, acct = env("FIREWORKS_API_KEY"), env("FIREWORKS_ACCOUNT_ID")
    out = []
    for model in FW_MODELS:
        code, d = http("POST", f"{FW_API}/accounts/{acct}/deploymentShapeVersions:match", key,
                       {"createDeploymentRequest": {"deployment": {"baseModel": model}}})
        if code != 200:
            log(f"fireworks match failed for {model}: HTTP {code} {d}")
            continue
        for v in d.get("deploymentShapeVersions", []):
            snap = v.get("snapshot", {})
            out.append({"provider": "fireworks", "model": model, "shape": v.get("name"),
                        "gpu": snap.get("acceleratorType"), "count": snap.get("acceleratorCount"),
                        "precision": snap.get("precision"), "validated": v.get("validated")})
    return out


def fw_create(shape, model, state_file):
    key, acct = env("FIREWORKS_API_KEY"), env("FIREWORKS_ACCOUNT_ID")
    dep_id = f"provider-bench-{int(time.time())}"
    name = f"accounts/{acct}/deployments/{dep_id}"
    st = {"provider": "fireworks", "deployment": name, "base_url": FW_INFER, "model": name,
          "api_key_env": "FIREWORKS_API_KEY", "shape": shape, "pending": True}
    save(st, state_file)  # written BEFORE the API call: teardown works even if the create response is lost
    # One GPU max. min=0 + 30-min scale-to-zero is a provider-side safety net: if every teardown path fails,
    # Fireworks releases the GPU after 30 idle minutes (benchmark traffic keeps it busy until then).
    body = {"baseModel": model, "deploymentShape": shape, "minReplicaCount": 0, "maxReplicaCount": 1,
            "autoscalingPolicy": {"scaleToZeroWindow": "1800s"}, "displayName": "provider-bench (auto-deleted)"}
    code, d = http("POST", f"{FW_API}/accounts/{acct}/deployments?deploymentId={dep_id}", key, body)
    if code != 200:
        log(f"fireworks create failed: HTTP {code} {d}; state kept so teardown can verify/delete")
        sys.exit(1)
    st.update(deployment=d.get("name") or name, model=d.get("name") or name, pending=False, create_response=d)
    return st


def fw_describe(st):
    code, d = http("GET", f"{FW_API}/{st['deployment']}", env("FIREWORKS_API_KEY"))
    return {"http": code, **d}


def fw_delete(st):
    code, d = http("DELETE", f"{FW_API}/{st['deployment']}", env("FIREWORKS_API_KEY"))
    if code in (200, 204, 404):  # 404 = already deleted
        return True
    log(f"fireworks REST delete HTTP {code} {d}; trying firectl")
    if shutil.which("firectl"):
        return run(["firectl", "deployment", "delete", st["deployment"].split("/")[-1]], check=False).returncode == 0
    return False


# --------------------------------------------------------------------------------------------- Together (tg CLI)
def tg_project():
    """(project_id, slug) for the API key's project; mutating tg commands need --project in --json mode."""
    pid = os.environ.get("TOGETHER_PROJECT_ID")
    r = run(["tg", "--json", "projects", "list"], check=False)
    try:
        projs = (json.loads(r.stdout) or {}).get("data") or []
    except json.JSONDecodeError:
        projs = []
    p = next((x for x in projs if not pid or x.get("id") == pid), projs[0] if projs else {})
    return p.get("id"), p.get("slug")


def tg(args, check=True):
    if not shutil.which("tg"):
        sys.exit("Together CLI `tg` not found (install the Together CLI >= 3.0)")
    proj = ["--project", os.environ["TOGETHER_PROJECT_ID"]] if os.environ.get("TOGETHER_PROJECT_ID") else []
    r = run(["tg", "--json", "--non-interactive", *proj, *args], check=check)
    try:
        return r.returncode, json.loads(r.stdout) if r.stdout.strip() else {}
    except json.JSONDecodeError:
        return r.returncode, {"raw": r.stdout}


def tg_discover():
    out = []
    _, pub = tg(["models", "public"], check=False)
    items = pub if isinstance(pub, list) else pub.get("data") or pub.get("models") or []
    names = sorted({(m.get("modelName") or m.get("id") or m.get("name") or "") for m in items if isinstance(m, dict)})
    hits = [n for n in names if re.search(TG_MODEL_PATTERN, n)]
    if not hits:
        log("together: no public model matched", TG_MODEL_PATTERN, "- raw listing above")
    for n in hits:
        _, cfg = tg(["models", "configs", n], check=False)
        cfgs = cfg if isinstance(cfg, list) else cfg.get("data") or cfg.get("configs") or [cfg]
        for c in cfgs:
            if not isinstance(c, dict):
                continue
            out.append({"provider": "together", "model": n, "shape": c.get("id") or c.get("name"),
                        "gpu": c.get("hardware") or c.get("gpuType") or c.get("gpu"),
                        "count": c.get("gpuCount") or c.get("numGpus"), "precision": c.get("precision") or c.get("quantization"),
                        "raw": c})
    return out


def tg_find_id(name):
    """Endpoint id (ep_...) for an endpoint name, via `tg endpoints list` (rm requires the id, not the name)."""
    _, lst = tg(["endpoints", "list"], check=False)
    items = lst if isinstance(lst, list) else (lst.get("data") or lst.get("endpoints") or [])
    for ep in items:
        if isinstance(ep, dict) and name and (ep.get("name") == name or str(ep.get("name", "")).endswith("/" + name)):
            return ep.get("id")
    return None


def tg_create(shape, model, state_file):
    name = f"provider-bench-{int(time.time())}"
    pid, slug = tg_project()
    if pid:
        os.environ["TOGETHER_PROJECT_ID"] = pid
    full = f"{slug}/{name}" if slug else name  # requests address the endpoint as <project_slug>/<endpoint_name>
    st = {"provider": "together", "endpoint": name, "endpoint_id": None, "project_id": pid, "base_url": TG_INFER,
          "model": full, "api_key_env": "TOGETHER_API_KEY", "shape": shape, "pending": True}
    save(st, state_file)  # before the API call: teardown can find the endpoint by name even if the response is lost
    # One fixed replica; --inactive-timeout 30 is a provider-side safety net (auto-stop after 30 idle minutes).
    args = ["endpoints", "deploy", model, "--endpoint", name, "--min-replicas", "1", "--max-replicas", "1",
            "--inactive-timeout", "30"]
    if shape and shape.startswith("cr_"):
        args += ["--config", shape]
    code, d = tg(args, check=False)
    ep = d.get("endpoint") if isinstance(d.get("endpoint"), dict) else d
    ep_id = (ep or {}).get("id") if str((ep or {}).get("id", "")).startswith("ep_") else None
    st.update(endpoint_id=ep_id or tg_find_id(name), create_response=d)
    if (ep or {}).get("name"):
        st["model"] = ep["name"] if "/" in ep["name"] else st["model"]
    save(st, state_file)
    if code != 0:
        log("together deploy returned an error; state kept so teardown can verify/delete"); sys.exit(1)
    st["pending"] = False
    return st


def tg_describe(st):
    ref = st.get("endpoint_id") or tg_find_id(st["endpoint"])
    if not ref:
        return {"not_found": True}
    _, d = tg(["endpoints", "get", ref], check=False)
    return d


def tg_delete(st):
    if st.get("project_id"):
        os.environ.setdefault("TOGETHER_PROJECT_ID", st["project_id"])
    ref = st.get("endpoint_id") or tg_find_id(st["endpoint"])
    if not ref:
        log(f"together: no endpoint named {st['endpoint']} found - nothing to delete"); return True
    tg(["endpoints", "rm", ref, "--force"], check=False)
    gone = tg_find_id(st["endpoint"]) is None
    log(f"together endpoint {st['endpoint']} ({ref}): {'deleted' if gone else 'STILL LISTED'}")
    return gone


# ------------------------------------------------------------------------------------------------ DeepInfra
# The deployment is created by you in the DeepInfra dashboard ("Deploy Private Endpoint", 1 instance); we attach to it
# by deploy id, benchmark it, and DELETE it via the API on exit.
DI_API = os.environ.get("DEEPINFRA_API_BASE", "https://api.deepinfra.com")
DI_INFER = os.environ.get("DEEPINFRA_INFER_BASE", "https://api.deepinfra.com/v1/openai")


def di_list():
    code, d = http("GET", f"{DI_API}/deploy/list", env("DEEPINFRA_API_KEY"))
    if code != 200:
        log(f"deepinfra list failed: HTTP {code} {d}")
        return None
    return d if isinstance(d, list) else d.get("deployments") or d.get("data") or []


def di_find(dep_id):
    for dep in di_list() or []:
        if str(dep.get("deploy_id") or dep.get("id")) == str(dep_id):
            return dep
    return None


def di_attach(dep_id, model):
    dep = di_find(dep_id)
    if dep is None:
        sys.exit(f"deepinfra deployment {dep_id} not found in /deploy/list")
    name = model or dep.get("model_name") or f"deploy_id:{dep_id}"
    return {"provider": "deepinfra", "deploy_id": dep_id, "base_url": DI_INFER, "model": name,
            "api_key_env": "DEEPINFRA_API_KEY", "shape": f"{dep.get('gpu')} x{dep.get('num_gpus', 1)}", "attach_info": dep}


def di_describe(st):
    return di_find(st["deploy_id"]) or {"not_found": True}


def di_delete(st):
    code, d = http("DELETE", f"{DI_API}/deploy/{st['deploy_id']}", env("DEEPINFRA_API_KEY"))
    if code in (200, 204, 404):
        dep = di_find(st["deploy_id"])
        gone = dep is None or str(dep.get("status", "")).lower() in ("deleted", "deleting", "stopped")
        log(f"deepinfra delete HTTP {code}; remaining status: {dep.get('status') if dep else 'gone'}")
        return gone
    log(f"deepinfra delete failed: HTTP {code} {d}")
    return False


# ---------------------------------------------------------------------------------------- Hugging Face Endpoints
# Created by you in the HF UI (dedicated, 1x H200, vLLM); we attach by name, benchmark, and delete via huggingface_hub
# (run with `uv run --with huggingface_hub ...`). The served model id is read from the endpoint's own /v1/models.
def hf_endpoint(name, namespace):
    from huggingface_hub import get_inference_endpoint
    return get_inference_endpoint(name, namespace=namespace, token=env("HF_TOKEN"))


def hf_attach(name, namespace):
    ep = hf_endpoint(name, namespace)
    if not ep.url:
        sys.exit(f"HF endpoint {name} has no URL yet (status={ep.status}); wait until it is running")
    base = ep.url.rstrip("/") + "/v1"
    code, d = http("GET", base + "/models", env("HF_TOKEN"))
    served = ((d.get("data") or [{}])[0].get("id")) if code == 200 else None
    raw = ep.raw if hasattr(ep, "raw") else {}
    compute = (raw.get("compute") or {}) if isinstance(raw, dict) else {}
    return {"provider": "hf", "hf_name": ep.name, "hf_namespace": ep.namespace, "base_url": base,
            "model": served or ep.repository, "api_key_env": "HF_TOKEN",
            "shape": f"{compute.get('instanceType', '?')} {compute.get('instanceSize', '?')} ({compute.get('accelerator', '?')})",
            "attach_info": raw}


def hf_describe(st):
    ep = hf_endpoint(st["hf_name"], st.get("hf_namespace"))
    return ep.raw if hasattr(ep, "raw") else {"status": ep.status}


def hf_delete(st):
    from huggingface_hub.utils import HfHubHTTPError
    try:
        hf_endpoint(st["hf_name"], st.get("hf_namespace")).delete()
    except HfHubHTTPError as e:
        if getattr(e.response, "status_code", None) != 404:
            log(f"hf delete failed: {e}"); return False
    try:
        hf_endpoint(st["hf_name"], st.get("hf_namespace"))
        log("hf endpoint still listed after delete"); return False
    except HfHubHTTPError as e:
        return getattr(e.response, "status_code", None) == 404


# ---------------------------------------------------------------------------------------------------- Modal
# Our vLLM configs on a dedicated Modal 1x H100 (modal_app.py). Needs the `modal` CLI (uv run --with modal) and a
# token from `modal token new`. Shape = config name: baseline | pc | pcmtp.
MODAL_APP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modal_app.py")


def modal_cli(args, extra_env=None, check=True):
    if not shutil.which("modal"):
        sys.exit("`modal` CLI not found (run via: uv run --with modal ...)")
    log("+ modal", " ".join(args))
    r = subprocess.run(["modal", *args], capture_output=True, text=True, env={**os.environ, **(extra_env or {})})
    out = (r.stdout or "") + (r.stderr or "")
    log(out.strip()[-3000:])
    if check and r.returncode != 0:
        sys.exit(f"modal {' '.join(args)} failed ({r.returncode})")
    return r.returncode, out


def modal_create(shape, model, state_file):
    import secrets
    cfg = shape or "baseline"
    app_name = f"provider-bench-{cfg}-{int(time.time())}"
    key = secrets.token_urlsafe(24)
    st = {"provider": "modal", "app_name": app_name, "config": cfg, "base_url": None, "model": "nemotron",
          "api_key": key, "api_key_env": "MODAL_BENCH_KEY", "shape": f"H100 80GB x1 (Modal, config={cfg})", "pending": True}
    save(st, state_file)  # before deploy: teardown can stop the app by name even if deploy output is lost
    os.chmod(state_file, 0o600)  # holds the endpoint's API key
    # Wide, colourless output so Modal doesn't wrap the URL across lines (it did: the first live deploy was missed).
    code, out = modal_cli(["deploy", MODAL_APP_FILE],
                          {"MODAL_BENCH_CONFIG": cfg, "MODAL_BENCH_KEY": key, "MODAL_BENCH_APP": app_name,
                           "COLUMNS": "400", "TERM": "dumb", "NO_COLOR": "1"}, check=False)
    joined = re.sub(r"\s*\n\s*[│├└─ ]*", "", out)  # also re-join any wrapped lines, as a fallback
    urls = re.findall(r"https://[A-Za-z0-9.-]+\.modal\.(?:run|direct)[^\s'\"(]*", out) or \
           re.findall(r"https://[A-Za-z0-9.-]+\.modal\.(?:run|direct)[^\s'\"(]*", joined)
    if code != 0 or not urls:
        log("modal deploy failed or printed no URL; state kept so teardown can stop the app")
        sys.exit(1)
    st.update(base_url=urls[-1].rstrip("/") + "/v1", pending=False)
    return st


def modal_apps():
    code, out = modal_cli(["app", "list", "--json"], check=False)
    try:
        return json.loads(out[out.index("["):]) if code == 0 else None
    except ValueError:
        return None


def modal_describe(st):
    apps = modal_apps() or []
    return next((a for a in apps if st["app_name"] in json.dumps(a)), {"not_listed": True})


def modal_delete(st):
    code, _ = modal_cli(["app", "stop", st["app_name"], "--yes"], check=False)
    if code != 0:
        code, _ = modal_cli(["app", "stop", st["app_name"]], check=False)
    a = modal_describe(st)
    state = str(a.get("State") or a.get("state") or a.get("status") or "")
    gone = a.get("not_listed") or "stop" in state.lower()
    log(f"modal app {st['app_name']}: {'stopped' if gone else 'STILL ' + state}")
    return bool(gone)


# ---------------------------------------------------------------------------------------------------- mock
def mock_create(shape, model, state_file=None):
    return {"provider": "mock", "base_url": os.environ.get("MOCK_BASE_URL", "http://127.0.0.1:18765/v1"),
            "model": "mock/provider-bench-endpoint", "api_key_env": None, "shape": shape}


# ------------------------------------------------------------------------------------------------- common
def save(st, path):
    st.setdefault("created_at", time.time())
    tmp = path + ".tmp"
    json.dump(st, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, path)


def retry(fn, st, tries=4):
    for i in range(tries):
        try:
            if fn(st):
                return True
        except SystemExit as e:
            log(f"delete attempt {i + 1} error: {e}")
        time.sleep(float(os.environ.get("RETRY_SLEEP_S", "15")) * (i + 1))
    return False


# ------------------------------------------------------------------------------------------- janitor
def fw_list():
    key, acct = env("FIREWORKS_API_KEY"), env("FIREWORKS_ACCOUNT_ID")
    out, token = [], ""
    while True:
        code, d = http("GET", f"{FW_API}/accounts/{acct}/deployments?pageSize=200" + (f"&pageToken={token}" if token else ""), key)
        if code != 200:
            log(f"fireworks list failed: HTTP {code} {d}"); return out
        out += d.get("deployments", [])
        token = d.get("nextPageToken")
        if not token:
            return out


def janitor(max_age_h, dry):
    """Delete provider-bench-* endpoints older than max_age_h at every provider we have credentials for."""
    now, n = time.time(), 0
    if os.environ.get("FIREWORKS_API_KEY") and os.environ.get("FIREWORKS_ACCOUNT_ID"):
        for dep in fw_list():
            name = dep.get("name", "")
            m = re.search(r"provider-bench-(\d{9,})", name)
            if not m or dep.get("state") in ("DELETED", "DELETING"):
                continue
            age_h = (now - int(m.group(1))) / 3600
            log(f"fireworks {name} state={dep.get('state')} age={age_h:.1f}h")
            if age_h > max_age_h:
                n += 1
                if not dry:
                    retry(fw_delete, {"deployment": name})
    if os.environ.get("TOGETHER_API_KEY") and shutil.which("tg"):
        pid, _ = tg_project()
        if pid:
            os.environ.setdefault("TOGETHER_PROJECT_ID", pid)
        _, lst = tg(["endpoints", "list"], check=False)
        items = lst if isinstance(lst, list) else lst.get("data") or lst.get("endpoints") or []
        for ep in items:
            nm = str(ep.get("name", "")) if isinstance(ep, dict) else ""
            m = re.search(r"provider-bench-(\d{9,})", nm)
            if not m:
                continue
            age_h = (now - int(m.group(1))) / 3600
            log(f"together {nm} age={age_h:.1f}h")
            if age_h > max_age_h:
                n += 1
                if not dry:
                    retry(tg_delete, {"endpoint": nm, "endpoint_id": ep.get("id") or nm})
    log(f"janitor: {n} stale provider-bench endpoint(s) {'would be ' if dry else ''}deleted")


def chat_ok(st):
    key = st.get("api_key") or (os.environ.get(st["api_key_env"]) if st.get("api_key_env") else "none")
    code, d = http("POST", st["base_url"].rstrip("/") + "/chat/completions", key,
                   {"model": st["model"], "max_tokens": 8, "messages": [{"role": "user", "content": "Say hi."}]}, timeout=120)
    return code, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["discover", "create", "attach", "wait", "describe", "delete", "janitor", "list"])
    ap.add_argument("--deploy-id", default=None, help="deepinfra: id of a deployment you created in the dashboard")
    ap.add_argument("--max-age-hours", type=float, default=6)
    ap.add_argument("--provider", choices=["fireworks", "together", "deepinfra", "hf", "modal", "mock", "all"], default="all")
    ap.add_argument("--endpoint-name", default=None, help="hf: name of the dedicated endpoint you created in the HF UI")
    ap.add_argument("--namespace", default=None, help="hf: user or org that owns the endpoint (default: token owner)")
    ap.add_argument("--shape", default=None, help="Fireworks shape-version name or Together config id (cr_...)")
    ap.add_argument("--model", default=None, help="override base model id")
    ap.add_argument("--state-file", default="endpoint_state.json")
    ap.add_argument("--timeout-min", type=float, default=60)
    ap.add_argument("--dry-run", action="store_true", help="create: print what would be created, spend nothing")
    a = ap.parse_args()

    if a.cmd == "discover":
        rows = []
        for p, fn in (("fireworks", fw_discover), ("together", tg_discover)):
            if a.provider in (p, "all"):
                try:
                    rows += fn()
                except SystemExit as e:
                    log(f"{p}: skipped ({e})")
        print(json.dumps(rows, indent=1, default=str))
        hopper = [r for r in rows if re.search(r"(?i)h100|h200", str(r.get("gpu")))]
        log(f"\n{len(rows)} shapes found; Hopper (H100/H200) shapes: {len(hopper)}")
        for r in rows:
            log(f"  {r['provider']:9s} {str(r.get('gpu')):22s} x{r.get('count')}  {str(r.get('precision')):10s} {r.get('shape')}")
        return

    if a.cmd == "create":
        if a.provider not in ("fireworks", "together", "modal", "mock"):
            sys.exit("create needs --provider fireworks|together|modal|mock")
        if a.provider not in ("mock", "modal") and not a.shape:
            sys.exit("create needs an explicit --shape (pick one from `discover`)")
        model = a.model or {"fireworks": FW_MODELS[0], "together": None, "modal": "nemotron", "mock": "mock"}[a.provider]
        if a.provider == "together" and not model:
            sys.exit("together create needs --model (the modelName shown by `discover`)")
        if a.dry_run:
            print(json.dumps({"would_create": {"provider": a.provider, "model": model, "shape": a.shape,
                                               "replicas": "min=max=1"}}))
            return
        st = {"fireworks": fw_create, "together": tg_create, "modal": modal_create, "mock": mock_create}[a.provider](a.shape, model, a.state_file)
        save(st, a.state_file)
        print(json.dumps({k: st[k] for k in ("provider", "base_url", "model")}))
        return

    if a.cmd == "attach":
        if a.provider == "deepinfra" and a.deploy_id:
            st = di_attach(a.deploy_id, a.model)
        elif a.provider == "hf" and a.endpoint_name:
            st = hf_attach(a.endpoint_name, a.namespace)
        else:
            sys.exit("attach needs --provider deepinfra --deploy-id ID, or --provider hf --endpoint-name NAME")
        save(st, a.state_file)
        print(json.dumps({k: st[k] for k in ("provider", "base_url", "model", "shape")}))
        return

    if a.cmd == "list":
        print(json.dumps(di_list(), indent=1, default=str)); return

    if a.cmd == "janitor":
        janitor(a.max_age_hours, a.dry_run); return

    if not os.path.exists(a.state_file):
        if a.cmd == "delete":
            log("no state file: nothing to delete"); return
        sys.exit(f"state file {a.state_file} not found")
    st = json.load(open(a.state_file))

    if a.cmd == "wait":
        deadline = time.time() + a.timeout_min * 60
        while time.time() < deadline:
            code, d = chat_ok(st)
            if code == 200:
                log(f"endpoint ready after {(time.time() - st.get('created_at', time.time())) / 60:.1f} min; model={d.get('model')}")
                print(json.dumps({"ready": True, "served_model": d.get("model")}))
                return
            log(f"not ready yet: HTTP {code} {str(d)[:200]}")
            time.sleep(30)
        sys.exit(f"endpoint not ready after {a.timeout_min} min")

    if a.cmd == "describe":
        d = {"fireworks": fw_describe, "together": tg_describe, "deepinfra": di_describe, "hf": hf_describe, "modal": modal_describe, "mock": lambda s: {"mock": True}}[st["provider"]](st)
        safe = {k: ("<redacted>" if k == "api_key" else v) for k, v in st.items()}  # never write keys into results
        print(json.dumps({"state": safe, "describe": d}, indent=1, default=str))
        return

    if a.cmd == "delete":
        ok = retry({"fireworks": fw_delete, "together": tg_delete, "deepinfra": di_delete, "hf": hf_delete, "modal": modal_delete, "mock": lambda s: True}[st["provider"]], st)
        log("deleted" if ok else "DELETE FAILED - check the provider console now")
        if ok:
            os.replace(a.state_file, a.state_file + ".deleted")
        sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
