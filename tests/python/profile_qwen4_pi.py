#!/usr/bin/env python3
"""Profile a real eight-client Pi workload on Qwen4. Run after make lib.

python3 tests/python/profile_qwen4_pi.py
python3 tests/python/profile_qwen4_pi.py --summarize build/pi-profile/<run>

Requires local Pi, Node 24, rocprofv3, the split Q8 model and vision projector in
~/Downloads, and the DFlash2 GGUF under build/models. MODEL, MMPROJ and DRAFTER
override those paths. Budget includes model load and estimated trace processing.
"""
import argparse
import csv
import ctypes
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]
SELF = Path(__file__).resolve()
MODEL_ID = "qwen4-35b-a3b-mk"
NOW = time.monotonic


def serve():
    # Only the benchmark server gets a hard output limit. Timestamp its requests
    # in the profiler's own clock domain, excluding all startup and shutdown work.
    sys.path.insert(0, str(ROOT / "quartz/server"))
    import quartz_server as server
    out = Path(os.environ["BENCH_DIR"])
    stamp = ctypes.CDLL("librocprofiler-sdk.so").rocprofiler_get_timestamp

    def timestamp():
        value = ctypes.c_uint64()
        if stamp(ctypes.byref(value)) != 0:
            raise RuntimeError("rocprofiler_get_timestamp failed")
        return value.value

    complete = server.Handler._complete

    def limited(handler, req, chat):
        cap = int((out / "cap").read_text())
        req["max_completion_tokens"] = min(cap, req.get("max_completion_tokens")
                                          or req.get("max_tokens") or cap)
        start = timestamp()
        try:
            return complete(handler, req, chat)
        finally:
            with (out / "requests.csv").open("a") as log:
                print(start, timestamp(), req["max_completion_tokens"], sep=",", file=log)

    class BenchServer(server.ThreadingHTTPServer):
        request_queue_size = 32

        def serve_forever(self):
            self.timeout = .2
            (out / "ready").touch()
            while not (out / "stop").exists():
                self.handle_request()
            # Allow abort notifications and the scheduler summary to drain.
            time.sleep(1)

    server.Handler._complete = limited
    server.ThreadingHTTPServer = BenchServer
    sys.argv.pop(1)
    server.main()


def stop_group(proc, sig):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass


def client_env(out, port, cap):
    # Keep Pi independent of user credentials, extensions and global sessions.
    pi = shutil.which("pi")
    if not pi:
        sys.exit("pi is not on PATH")
    env = dict(os.environ, PI_OFFLINE="1", NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
    versions = sorted((Path.home()/".nvm/versions/node").glob("v24.*/bin"), reverse=True)
    if versions:
        env["PATH"] = str(versions[0]) + os.pathsep + env["PATH"]
    model = dict(id=MODEL_ID, name="Qwen4 35B", reasoning=True, input=["text","image"],
                 contextWindow=524288, maxTokens=cap,
                 thinkingLevelMap={"off":"off","minimal":"low","low":"low","medium":"high","high":"xhigh"})
    provider = dict(api="openai-completions", baseUrl=f"http://127.0.0.1:{port}/v1",
                    apiKey="local", models=[model],
                    compat=dict(supportsDeveloperRole=False, supportsReasoningEffort=True))
    for j in range(8):
        agent = out / f"pi-{j}"
        agent.mkdir()
        (agent / "models.json").write_text(json.dumps({"providers":{"mk":provider}}))
    env["PI_CODING_AGENT_DIR"] = str(out / "pi-0")
    subprocess.run([pi, "--offline", "--version"], env=env, check=True, timeout=10)
    return env


TOPICS = [
    ("docs/concurrent-serving.md", "batch admission and fairness"),
    ("docs/configuration.md", "which Qwen4 knobs affect throughput"),
    ("quartz/arch/qwen4/qwen4_batch.h", "how speculative drafts are accepted"),
    ("quartz/core/batch.h", "the lifecycle of a request that joins a running batch"),
    ("docs/hip-graphs.md", "graph capture and replay costs"),
    ("quartz/arch/qwen4/qwen4_wide.h", "row grouping and GPU occupancy"),
    ("quartz/server/quartz_server.py", "how streaming requests stop and resume"),
    ("docs/images/bench/qwen4-35b-a3b-batch.png", "what the attached chart shows about scaling"),
]


def workload(out, env, deadline, cap):
    wave = 0
    durations = []
    while deadline - NOW() > 12:
        remaining = deadline - NOW()
        if wave and remaining < max(12, .35 * durations[-1]):
            break
        limit = min(cap, max(128, int(remaining * 14)))
        (out / "cap").write_text(str(limit))
        print(f"Wave {wave+1}, 8 Pi sessions, {limit} tokens per completion, {remaining:.0f}s left", flush=True)
        clients = []
        start = NOW()
        try:
            for j,(path,topic) in enumerate(TOPICS):
                agent = out / f"pi-{j}"
                cmd = ["pi", "-p", "--offline", "--no-extensions", "--no-mcp", "--no-skills",
                       "--no-themes", "--no-context-files", "--no-prompt-templates", "--tools", "read",
                       "--provider", "mk", "--model", MODEL_ID, "--thinking", "medium",
                       "--session", str(agent / "session.jsonl")]
                if wave == 0:
                    if j == 7:
                        cmd.append("@" + path)
                        prompt = "Inspect the attached benchmark image."
                    else:
                        prompt = f"Use read on {path} (first 140 lines) before answering."
                    prompt += f" Explain {topic}. Give a practical engineering review with examples and caveats."
                else:
                    action = ["Propose a reproducible performance experiment", "Design regression tests",
                              "Analyze bottlenecks and expected tradeoffs", "Review corner cases"][wave % 4]
                    prompt = f"{action} for {topic}. Use the previous evidence and provide concrete details. Round {wave+1}."
                with (agent/f"{wave}.log").open("w") as log:
                    clients.append(subprocess.Popen(cmd+[prompt], cwd=ROOT, start_new_session=True,
                        env=dict(env, PI_CODING_AGENT_DIR=str(agent)), stdout=log, stderr=subprocess.STDOUT))
            while NOW() < deadline and any(p.poll() is None for p in clients):
                time.sleep(.2)
            codes = [p.poll() for p in clients]
            # Pi 1.4 reports finish_reason=length as exit 1, even for an
            # otherwise successful response. Do not suppress other failures.
            capped = [j for j,code in enumerate(codes) if code == 1 and
                      "Response was truncated: the model reached its output token limit." in
                      (out/f"pi-{j}"/f"{wave}.log").read_text(errors="replace")]
            with (out/"waves.jsonl").open("a") as log:
                print(json.dumps(dict(wave=wave, cap=limit, seconds=NOW()-start, exit_codes=codes, capped=capped)), file=log)
            if any(code not in (0,None) and j not in capped for j,code in enumerate(codes)):
                raise RuntimeError(f"Pi failed {codes}, see {out}/pi-*/{wave}.log")
        finally:
            for p in clients:
                stop_group(p, signal.SIGTERM)
            for p in clients:
                try:
                    p.wait(2)
                except subprocess.TimeoutExpired:
                    stop_group(p, signal.SIGKILL)
                    p.wait()
        durations.append(NOW()-start)
        wave += 1
    if not wave:
        raise RuntimeError("No time left for Pi after startup")


def run(args):
    os.chdir(ROOT)
    os.umask(0o077)
    out = ROOT/"build/pi-profile"/time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    print(f"Results in {out}", flush=True)
    lock = open("/tmp/quartz-gpu.lock","a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    start = NOW()
    lib = ROOT/"build/bin/libquartz.so"
    model = Path(os.getenv("MODEL",Path.home()/"Downloads/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"))
    vision = Path(os.getenv("MMPROJ",Path.home()/"Downloads/mmproj-F16.gguf"))
    draft = Path(os.getenv("DRAFTER","build/models/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"))
    for path in (lib,model,vision,draft,Path(TOPICS[-1][0])):
        if not path.is_file():
            raise FileNotFoundError(path)
    if any(p.stat().st_mtime > lib.stat().st_mtime for p in Path("quartz").rglob("*")
           if p.suffix in (".cpp",".h") and p.is_file()):
        raise RuntimeError("Stale libquartz, run make lib first")
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port = s.getsockname()[1]
    clients = client_env(out, port, args.tokens)
    clean = {k:v for k,v in os.environ.items() if not k.startswith("QZ_")}
    settings = dict(QZ_START_RETRIES="0", QZ_SCHED_LOG="1", QZ_TRACE=str(out/"trace"),
                    QZ_SCHED_BATCH="1", QZ_KV_POOL="1", QZ_KV_STORE="1", QZ_Q4_WIDE_R="24",
                    QZ_QWEN4_DFLASH2="1", QZ_QWEN4_DFLASH2_T="8", QZ_QWEN4_MTP="1",
                    QZ_QWEN4_SWITCH="1", QZ_Q4_WIDE_DF="1", QZ_Q4_WIDE_MTP="0", QZ_Q4_KEYED="1")
    cmd = ["rocprofv3","--kernel-trace","--stats","-f","csv","-d",str(out),"-o","pi","--",
           sys.executable,"-u",str(SELF),"--serve","--model",str(model),"--drafter",str(draft),
           "--mmproj",str(vision),"--max-ctx","524288","--host","127.0.0.1","--port",str(port),
           "--temp","1.0","--top-p","0.95","--top-k","20","--min-p","0","--progress","1"]
    (out/"config.json").write_text(json.dumps(dict(command=cmd,env=settings,budget=args.seconds,
                                                   tokens=args.tokens),indent=2))
    # Allow for CSV generation and reduction of millions of dispatches.
    deadline = start + args.seconds * .83
    with (out/"server.log").open("w") as log:
        proc = subprocess.Popen(cmd,env=dict(clean,**settings,BENCH_DIR=str(out)),
                                start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
    try:
        while not (out/"ready").exists():
            if proc.poll() is not None or NOW() > deadline:
                raise RuntimeError(f"Server not ready, see {out}/server.log")
            time.sleep(.4)
        print(f"Full server ready in {NOW()-start:.1f}s",flush=True)
        workload(out, clients, deadline, args.tokens)
    finally:
        (out/"stop").touch()
        try:
            proc.wait(timeout=max(40, start+args.seconds-NOW()))
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            stop_group(proc,signal.SIGKILL)
            proc.wait()
            raise
        lock.close()
    if proc.returncode:
        raise RuntimeError(f"Profiler exited with {proc.returncode}, see server.log")
    print(f"Trace flushed at {NOW()-start:.1f}s",flush=True)
    summarize(out)
    (out/"elapsed.txt").write_text(f"{NOW()-start:.2f} seconds\n")


def dashboard(out):
    """Render the small aggregate files only, without re-reading the raw trace."""
    data = {}
    for key in ("families", "kernels"):
        with (out / (key+".csv")).open() as f:
            data[key] = [row+[group_name(family(row[1]))] for row in list(csv.reader(f))[1:]]
    text = (out/"overview.txt").read_text().splitlines()
    data["head"] = text[:5]
    html = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4 · Pi GPU profile</title>
<style>
body{background:#f4f7f8;color:#15293c;font:15px/1.5 system-ui;margin:3vw auto;padding:0 3vw;max-width:1300px}
h1{font-size:clamp(25px,4vw,39px);letter-spacing:-.04em;margin:0}
header{color:#00736a;font-weight:700;letter-spacing:.11em}
pre{font:14px/1.6 system-ui;white-space:pre-wrap;color:#425970}
main{background:white;border:1px solid #d7e0e5;border-radius:12px;overflow:auto}
nav{display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}
select,input{border:1px solid #b9cbd6;border-radius:6px;background:white;color:inherit;padding:10px;font:inherit}
input{flex:1}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:10px 12px;text-align:right;white-space:nowrap;border-bottom:1px solid #e5ebf0}
th{background:#1a354b;color:white;cursor:pointer}th:first-child,td:first-child{text-align:left}
td:first-child{font:13px monospace;white-space:normal;overflow-wrap:anywhere;min-width:240px}
td:nth-child(2){min-width:105px;background:linear-gradient(to right,#b4ecdf var(--v),transparent 0)}
tr:hover{background:#eff8fa}small{display:block;color:#556877;margin:12px 0}
</style>
<header>QUARTZ &nbsp; / &nbsp; QWEN4 35B A3B &nbsp; / &nbsp; GFX906</header>
<h1>Pi session kernel profile</h1>
<pre id="facts"></pre>
<nav><select aria-label="GPU" id="gpu"></select>
<select aria-label="Detail" id="kind"><option value="families">Kernel families</option><option value="kernels">Full signatures</option></select>
<select aria-label="Group" id="group"><option value="">All groups</option></select>
<input type="search" aria-label="Search kernels" id="query" placeholder="Filter by kernel name"></nav>
<small id="summary"></small>
<main><table><thead><tr id="cols"></tr></thead><tbody id="rows"></tbody></table></main>
<small>Click any column to sort. Shares use all kernel time on the selected GPU(s), including concurrent work.
Bars scale to the largest displayed share. Groups follow kernel names and may span several execution phases.
Only dispatches launched between the first request and last response are included.</small>
<script>
const data=__DATA__, el=id=>document.getElementById(id);
el("facts").textContent=data.head.join("\\n");
for(const id of new Set(data.families.map(r=>r[0]))) el("gpu").add(new Option(id=="all"?"Both GPUs":id,id));
for(const g of new Set(data.families.map(r=>r[8]))) el("group").add(new Option(g,g));
let sort=3,dir=-1;
const fields=[1,4,3,2,5,6,7],labels=["Kernel","Share","GPU ms","Calls","Mean µs","Min µs","Max µs"];
function render(){
 const needle=el("query").value.toLowerCase();
 const list=data[el("kind").value].filter(r=>r[0]==el("gpu").value&&(!el("group").value||r[8]==el("group").value)&&r[1].toLowerCase().includes(needle));
 list.sort((a,b)=>dir*(sort==1?a[1].localeCompare(b[1]):a[sort]-b[sort]));
 const max=Math.max(.00001,...list.map(r=>+r[4]));
 el("summary").textContent=list.length+" entries · "+list.reduce((s,r)=>s+Number(r[4]),0).toFixed(2)+"% of GPU time";
 el("rows").replaceChildren();
 for(const r of list){
  const tr=el("rows").insertRow();
  for(const f of fields){
   const td=tr.insertCell();
   td.textContent=f==1?r[1]:f==2?Number(r[f]).toLocaleString():f==4?Number(r[f]).toFixed(3)+"%":(r[f]/(f==3?1e6:f>5?1e3:1)).toFixed(3);
   if(f==4)td.style.setProperty("--v",100*r[4]/max+"%");
  }
 }
}
fields.forEach((f,i)=>{const th=document.createElement("th");th.textContent=labels[i];
 th.onclick=()=>{dir=f==sort?-dir:f==1?1:-1;sort=f;render()};el("cols").append(th)});
document.querySelector("nav").oninput=render;render();
</script></html>"""
    (out/"profile.html").write_text(html.replace("__DATA__", json.dumps(data).replace("<","\\u003c")))


def main():
    if sys.argv[1:2] == ["--serve"]:
        serve()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds",type=int,default=300)
    parser.add_argument("--tokens",type=int,default=1024)
    parser.add_argument("--summarize",type=Path,help="rebuild the overview, CSVs and profile.html from the trace")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize.resolve())
    elif args.seconds < 90 or args.tokens < 1:
        parser.error("use at least 90 seconds and a positive token cap")
    else:
        run(args)


def family(name):
    name = re.sub(r"^void ", "", name).split("(")[0].split("<")[0]
    return name.removesuffix(".kd")


def group_name(name):
    # Buckets describe code families. A shared kernel can run in several phases.
    short = name.split("::")[-1]
    if name.startswith("qwen3vl::"):
        return "Vision"
    if short.startswith(("dff_", "df_")):
        return "DFlash2"
    if short.startswith(("p4_", "k4_")):
        return "Prefill kernels"
    if short.startswith(("k_w_", "k_v8_")):
        return "Wide and graph verifier"
    if "mtp" in short.lower():
        return "MTP"
    if "topk" in short:
        return "Candidate selection"
    if short.startswith(("q4_verify","q4_cycle")):
        return "Target megakernels"
    return "Other and runtime"


def summarize(out):
    windows = [tuple(map(int,row)) for row in csv.reader((out/"requests.csv").open())]
    start = min(w[0] for w in windows)
    end = max(w[1] for w in windows)
    traces = list(out.rglob("*_kernel_trace.csv"))
    if not traces:
        raise RuntimeError("No kernel trace found")
    stats = defaultdict(lambda: [0,0,10**20,0])
    total = 0
    for path in traces:
        with path.open(newline="") as f:
            rows = csv.reader(f)
            header = next(rows)
            ia,ik,ib,ie = (header.index(s) for s in
                           ("Agent_Id","Kernel_Name","Start_Timestamp","End_Timestamp"))
            for row in rows:
                total += 1
                begin = int(row[ib])
                if begin < start or begin > end:
                    continue
                duration = int(row[ie]) - begin
                if duration < 0:
                    raise ValueError("Invalid kernel timestamps")
                a = stats[row[ia],row[ik]]
                a[0] += 1
                a[1] += duration
                if duration < a[2]:
                    a[2] = duration
                if duration > a[3]:
                    a[3] = duration
    if not stats:
        raise RuntimeError("No GPU dispatches in Pi request window")
    # Check the raw export before filtering out startup.
    domain_files = list(out.rglob("*_domain_stats.csv"))
    expected = sum(int(row["Calls"]) for path in domain_files
                   for row in csv.DictReader(path.open()) if row["Name"] == "KERNEL_DISPATCH")
    if expected and expected != total:
        raise RuntimeError(f"Trace has {total} dispatches, profiler reported {expected}")
    agents = sorted({gpu for gpu,_ in stats})
    calls = sum(s[0] for s in stats.values())
    ns = sum(s[1] for s in stats.values())
    def table(group, gpu=None):
        merged = defaultdict(lambda: [0,0,10**20,0])
        for (device,name),(n,t,lo,hi) in stats.items():
            if gpu and device != gpu:
                continue
            a = merged[family(name) if group else name]
            a[0] += n
            a[1] += t
            a[2] = min(a[2],lo)
            a[3] = max(a[3],hi)
        base = sum(v[1] for v in merged.values())
        for name,(n,t,lo,hi) in sorted(merged.items(), key=lambda item:-item[1][1]):
            yield [gpu or "all", name, n, t, round(100*t/base,5), round(t/n/1000,4), lo, hi]

    for filename,group in [("kernels.csv",False),("families.csv",True)]:
        with (out/filename).open("w",newline="") as f:
            w = csv.writer(f)
            w.writerow(["agent","kernel","calls","total_ns","share_pct","mean_us","min_ns","max_ns"])
            for gpu in [None]+agents:
                w.writerows(table(group,gpu))
    log = (out/"server.log").read_text(errors="replace")
    # Total joins over a batch lifetime can exceed the simultaneous stream count.
    initial = re.findall(r"qz_sched: batch S=(\d+)",log)
    sizes = [int(x) for x in initial + re.findall(r"decode batch S=(\d+)",log)]
    sizes += [int(x)+1 for x in re.findall(r"into a batch of (\d+)",log)]
    wide = [(int(a),int(b)) for a,b in re.findall(r">16 rows (\d+)/(\d+)",log)]
    counts = Counter()
    for path in (out/"trace").glob("*.json"):
        tr = json.loads(path.read_text())
        for key in ("n_prompt","n_cached","n_gen"):
            counts[key] += tr.get(key,0)
        counts["tools"] += len(tr.get("tool_calls") or [])
        counts["requests"] += 1
    waves = [json.loads(row) for row in (out/"waves.jsonl").read_text().splitlines()]
    capped = sum(len(w.get("capped",[])) for w in waves)
    stopped = sum(w["exit_codes"].count(None) for w in waves)
    lines = [f"Pi workload | {len(windows)} completions | {(end-start)/1e9:.2f} s request window",
             f"8 sessions | {len(waves)} waves | {capped} capped Pi exits | {stopped} clients stopped at deadline",
             f"Prompt tokens {counts['n_prompt']:,} | cached {counts['n_cached']:,} | generated {counts['n_gen']:,} | tool calls {counts['tools']}",
             f"Logged batches {len(initial)} | peak streams {max(sizes,default=0)} | >16 rows {sum(a for a,b in wide)}/{sum(b for a,b in wide)} rounds",
             f"Dispatches {calls:,} in window, {total-calls:,} excluded | {len(agents)} GPU agents",
             f"Summed kernel time {ns/1e9:.3f} GPU-s (includes overlap, not elapsed time)"]
    for gpu in agents:
        lines.append(f"{gpu}  {sum(t for (dev,_),(_,t,_,_) in stats.items() if dev==gpu)/1e9:.3f} GPU-s")
    groups = Counter()
    for _,name,_,t,_,_,_,_ in table(True):
        groups[group_name(name)] += t
    lines += ["", "Time by kernel name group (shared kernels counted once)"]
    for label, t in groups.most_common():
        lines.append(f"{100*t/ns:6.2f}% {t/1e9:8.3f} GPU-s  {label}")
    lines += ["", "  Share    GPU-s       Calls   Mean us   Kernel family"]
    for _,name,n,t,pct,avg,_,_ in list(table(True))[:35]:
        lines.append(f"{pct:6.2f}% {t/1e9:8.3f} {n:11,} {avg:9.2f}   {name}")
    lines.append("Full signatures and per-agent rankings in kernels.csv and families.csv")
    report = "\n".join(lines)+"\n"
    (out/"overview.txt").write_text(report)
    dashboard(out)
    print(report)
    if len(agents)!=2 or max(sizes,default=0)<8 or not counts["n_gen"]:
        raise RuntimeError("Expected two GPU agents, an eight-client batch and generated tokens")


if __name__ == "__main__":
    main()
