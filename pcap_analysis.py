"""Extract DNS packets with TShark and replay the selection algorithms."""
import csv
import io
import shutil
import subprocess
import tempfile
from pathlib import Path
import pandas as pd
from dns_probe import SERVERS, TIMEOUT
from algorithms import Selector, ALGORITHMS, WARMUP, summary

def find_tshark():
    return shutil.which("tshark") or next((str(p) for p in [Path(r"C:\Program Files\Wireshark\tshark.exe"),Path(r"C:\Program Files (x86)\Wireshark\tshark.exe")] if p.exists()), None)


def validate_capture(data, attempts, tshark=None):
    tshark = tshark or find_tshark()
    if not tshark: raise RuntimeError("TShark not found. Install it with Wireshark.")
    # Extract only the fields needed to match DNS requests and replies.
    fields = ["frame.number","frame.time_epoch","ip.src","ip.dst","udp.srcport","udp.dstport","dns.id","dns.qry.name","dns.response_to","dns.time","dns.flags.rcode","dns.a","dns.flags.truncated"]
    def extract(path, filt):
        cmd = [tshark,"-n","-2","-r",str(path),"-Y",filt,"-T","fields","-E","header=y","-E","separator=,","-E","quote=d","-E","occurrence=f"]
        for field in fields: cmd.extend(["-e",field])
        proc = subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=120)
        if proc.returncode: raise RuntimeError(proc.stderr)
        return list(csv.DictReader(io.StringIO(proc.stdout)))
    def dnsid(x):
        return int(x,16) if x.lower().startswith("0x") else int(x)
    def key(ip,port,tid,domain):
        return (ip,int(port),dnsid(str(tid)),domain.lower().rstrip("."))
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"capture.pcapng"; path.write_bytes(data)
        req=extract(path,"dns.flags.response == 0 && udp.port == 53")
        res=extract(path,"dns.flags.response == 1 && udp.port == 53")
    # Index packets by resolver IP, client port, transaction ID and domain.
    index={}; by_frame={}; reverse={}
    for p in req:
        try: index.setdefault(key(p["ip.dst"],p["udp.srcport"],p["dns.id"],p["dns.qry.name"]),[]).append(p)
        except (ValueError,KeyError): continue
    for p in res:
        if p.get("dns.response_to"): by_frame.setdefault(p["dns.response_to"],[]).append(p)
        try: reverse.setdefault(key(p["ip.src"],p["udp.dstport"],p["dns.id"],p["dns.qry.name"]),[]).append(p)
        except (ValueError,KeyError): continue
    # Match each logged attempt against the actual packet capture.
    output=[]; used=set()
    for a in attempts:
        k=key(a["ip"],a["source_port"],a["transaction_id"],a["domain"])
        candidates=[p for p in index.get(k,[]) if p["frame.number"] not in used and abs(float(p["frame.time_epoch"])-a["timestamp"])<=3]
        row={**a,"request_frame":None,"response_frame":None,"pcap_rtt_ms":None,"pcap_rcode":"","pcap_valid_a":0,"capture_status":"REQUEST_MISSING"}
        if candidates:
            p=min(candidates,key=lambda p:abs(float(p["frame.time_epoch"])-a["timestamp"])); used.add(p["frame.number"])
            t=float(p["frame.time_epoch"]); row["request_frame"]=p["frame.number"]
            matches=[r for r in by_frame.get(p["frame.number"],[])+reverse.get(k,[]) if r["ip.dst"]==p["ip.src"] and r["ip.src"]==a["ip"] and r["udp.dstport"]==p["udp.srcport"] and r["dns.id"]==p["dns.id"] and 0<=float(r["frame.time_epoch"])-t<=TIMEOUT]
            row["capture_status"]="RESPONSE_MISSING"
            if matches:
                r=min(matches,key=lambda r:float(r["frame.time_epoch"])); row.update(response_frame=r["frame.number"],pcap_rtt_ms=(float(r["frame.time_epoch"])-t)*1000,capture_status="MATCHED",pcap_rcode=str(dnsid(r["dns.flags.rcode"])) if r["dns.flags.rcode"] else "",pcap_valid_a=int(bool(r["dns.a"]) and r["dns.flags.truncated"] in ("0","False","false")))
        output.append(row)
    return pd.DataFrame(output)


def pcap_replay(checked):
    """Independent retrospective wire-only comparison on fully observed probe batches.

    Controlled application delays/drops are NOT applied here. Unmatched probes
    are excluded rather than assumed failed. Select using earlier batches only.
    """
    probe=checked[checked.role=="probe"].copy()
    selector=Selector(); outcomes=[]; skipped=0; warm=0
    for batch,g in probe.groupby("batch",sort=True):
        if len(g)!=len(SERVERS) or set(g.resolver)!=set(SERVERS) or not (g.capture_status=="MATCHED").all():
            skipped+=1; continue
        # Only use successful real DNS answers, including replies intentionally
        # discarded by the client after arrival if packet RCODE is NOERROR.
        if not (g.pcap_rcode.astype(str)=="0").all() or not (g.pcap_valid_a==1).all():
            skipped+=1; continue
        obs=[dict(resolver=r.resolver,success=1,latency_ms=float(r.pcap_rtt_ms)) for r in g.itertuples()]
        if warm>=WARMUP and batch>0:
            _,_,rank=selector.rankings(); by={r["resolver"]:r["latency_ms"] for r in obs}
            for algo in ALGORITHMS:
                primary=rank[algo][0]; elapsed=by[primary]
                outcomes.append(dict(batch=batch,algorithm=algo,phase=g.iloc[0].phase,primary=primary,final=primary,success=1,primary_success=1,latency_ms=elapsed,cost_ms=elapsed,failovers=0,recovered=0))
        selector.update(obs); warm+=1
    return summary(outcomes),skipped


