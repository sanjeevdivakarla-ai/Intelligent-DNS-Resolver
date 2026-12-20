"""Run the DNS experiments and display the final Streamlit dashboard."""
import random
import time
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np

from dns_probe import SERVERS, DOMAINS, TIMEOUT, phase_for, query, resolve
from algorithms import ALGORITHMS, MAIN_ALGORITHMS, WINDOW, ALPHA, WARMUP, Selector, summary
from pcap_analysis import validate_capture, pcap_replay

VERSION = "AP-TOPSIS-v1"
ROOT = Path(__file__).resolve().parent / "ap_topsis_results"


def save_run(run):
    # Results are generated only when an experiment is run.
    folder=ROOT/run["id"]; folder.mkdir(parents=True,exist_ok=True)
    for name, rows in [("attempts",run["attempts"]),("client_results",run["results"]),("adaptive_decisions",run["decisions"]),("probe_metrics",run["metrics"]),("predictions",run["predictions"]),("topsis_details",run["topsis"])]:
        pd.DataFrame(rows).to_csv(folder/f"{name}.csv",index=False)
    summary(run["results"]).to_csv(folder/"algorithm_comparison.csv",index=False)
    pd.DataFrame([{"version":VERSION,"scenario":run["scenario"],"mode":run["mode"],"failover":run["failover"],"batches_per_phase":run["size"],"warmup":WARMUP,"window":WINDOW,"alpha":ALPHA,"kalman_Q":25,"kalman_R":400,"timeout_seconds":TIMEOUT,"failure_target":run.get("failure_target","Google")}]).to_csv(folder/"settings.csv",index=False)
    return folder


def main():
    import streamlit as st
    import plotly.express as px
    st.set_page_config(page_title="DNS Navigator | Network Lab",page_icon="🌐",layout="wide")
    st.title("DNS Navigator | AP-TOPSIS")
    st.caption("Intelligent DNS resolver selection | Five algorithms | Real UDP DNS and PCAP validation")
    st.sidebar.header("Experiment controls")
    scenario=st.sidebar.radio("Scenario",["Normal Wi-Fi","Dynamic network"])
    size=st.sidebar.slider("Batches per phase",5,100,25,5)
    target=st.sidebar.selectbox("Controlled failure target",list(SERVERS),disabled=scenario=="Normal Wi-Fi")
    failover=st.sidebar.checkbox("Automatic failover (all algorithms)",True)
    demo=st.sidebar.checkbox("Synthetic practice mode (not real traffic)",False)
    st.sidebar.caption(f"{WARMUP} warm-up batches; {WINDOW}-sample history; UDP timeout {TIMEOUT:g}s.")
    st.sidebar.caption("Dynamic: normal → client-side delay/jitter → discarded responses from chosen resolver → recovery. Controlled impairments, not public server outages.")
    # Reload saved experiments when the dashboard is reopened.
    if "runs" not in st.session_state:
        st.session_state.runs={}
        if ROOT.exists():
            for folder in sorted(ROOT.iterdir()):
                try:
                    settings=pd.read_csv(folder/"settings.csv").iloc[0]
                    if settings.get("version") != VERSION: continue
                    recovered={"id":folder.name,"scenario":settings.scenario,"mode":settings["mode"],
                               "failover":str(settings.failover).lower()=="true","size":int(settings.batches_per_phase),"failure_target":settings.get("failure_target","Google")}
                    for key,name in [("attempts","attempts"),("results","client_results"),("decisions","adaptive_decisions"),("metrics","probe_metrics"),("predictions","predictions"),("topsis","topsis_details")]:
                        recovered[key]=pd.read_csv(folder/f"{name}.csv").fillna({"algorithm":""}).to_dict("records")
                    if recovered["results"]: st.session_state.runs[folder.name]=recovered
                except (OSError,ValueError,KeyError,IndexError): continue
    start=st.sidebar.button("Start experiment",type="primary")
    status=st.empty(); live=st.empty()
    # Run shared monitoring probes, then test each algorithm on a client query.
    if start:
        n=size*(4 if scenario=="Dynamic network" else 1)
        run=dict(id=datetime.now().strftime("%Y%m%d_%H%M%S_%f"),scenario=scenario,mode="SYNTHETIC" if demo else "LIVE",failover=failover,size=size,failure_target=target,attempts=[],results=[],decisions=[],metrics=[],predictions=[],topsis=[])
        sel=Selector(); rng=random.Random(42)
        progress=st.progress(0)
        interrupted=False
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for i in range(1-WARMUP,n+1):
                    phase=phase_for(scenario,i,size) if i>0 else "Warm-up"
                    domain=DOMAINS[(i-1)%len(DOMAINS)]
                    status.info(f"{phase} · batch {max(i,0)}/{n} · {domain} · {run['mode']}")
                    # Save predictions before seeing the next probe (no look-ahead).
                    prior=sel.metrics()
                    probes=list(pool.map(lambda s:query(s,domain,i,phase,"probe",demo=demo,failure_target=target),SERVERS))
                    run["attempts"].extend(probes); sel.update(probes)
                    if i<=0: continue
                    for r in probes:
                        s=r["resolver"]
                        if r["success"] and prior[s]["failure"]<1:
                            run["predictions"].append(dict(batch=i,phase=phase,resolver=s,actual=r["latency_ms"],ewma=prior[s]["ewma"],kalman=prior[s]["kalman"]))
                    # Rank resolvers using the latest common monitoring history.
                    m,w,rank=sel.rankings()
                    for s,detail in sel.detail.items():
                        run["topsis"].append(dict(batch=i,phase=phase,resolver=s,rank=rank["AP-TOPSIS"].index(s)+1,**detail))
                    run["decisions"].append(dict(batch=i,phase=phase,latency_weight=w[0],jitter_weight=w[1],failure_weight=w[2],selected=rank["AP-TOPSIS"][0]))
                    for s,v in m.items(): run["metrics"].append(dict(batch=i,phase=phase,resolver=s,**v))
                    # Shuffle test order to reduce systematic ordering bias.
                    order=ALGORITHMS.copy(); rng.shuffle(order)
                    for algo in order:
                        attempts,result=resolve(rank[algo],domain,i,phase,algo,failover,demo,target)
                        result["ranking_us"]=sel.timing[algo]
                        run["attempts"].extend(attempts); run["results"].append(result)
                    progress.progress(i/n)
                    with live.container():
                        a,b,c,d=st.columns(4)
                        a.metric("AP-TOPSIS primary",rank["AP-TOPSIS"][0]); b.metric("Latency weight",f"{w[0]:.1%}"); c.metric("Jitter weight",f"{w[1]:.1%}"); d.metric("Failure weight",f"{w[2]:.1%}")
                        st.plotly_chart(px.line(pd.DataFrame(run["metrics"]),x="batch",y="mean",color="resolver",title="Live probe mean response time (ms)"),use_container_width=True,key=f"live_{i}")
                    time.sleep(.05 if demo else .2)
        except Exception as exc:
            interrupted=True
            status.error(f"Experiment interrupted: {exc}. Partial results are retained.")
            counts=pd.DataFrame(run["results"])
            if not counts.empty:
                complete=set(counts.groupby("batch").size().loc[lambda x:x==len(ALGORITHMS)].index)
                run["results"]=[r for r in run["results"] if r["batch"] in complete]
        finally:
            st.session_state.runs[run["id"]]=run
            folder=save_run(run)
        progress.empty(); live.empty()
        if not interrupted:
            status.success(f"Saved {len(run['results'])} client measurements in {folder}")
    if not st.session_state.runs:
        st.info("Start Wireshark before clicking Start experiment. Use practice mode only to test the interface.")
        return
    runs=st.session_state.runs
    rid=st.selectbox("Inspect completed run",list(reversed(runs)),format_func=lambda k:f"{runs[k]['scenario']} | {runs[k]['mode']} | failover {'on' if runs[k]['failover'] else 'off'} | {k}")
    run=runs[rid]; results=run["results"]
    if not results: st.warning("No client measurements in this run."); return
    # Presentation view: one compact comparison and only the plots needed to
    # explain performance, adaptation, prediction and the final decision.
    st.caption(f"{run['mode']} · {run['scenario']} · Failover {'on' if run['failover'] else 'off'} · Target: {run['failure_target'] if run['scenario']=='Dynamic network' else 'none'}")
    show_static=st.checkbox("Show optional Static DNS baseline",False)
    visible=ALGORITHMS if show_static else MAIN_ALGORITHMS
    colors={"Minimum RTT":"#64748b","EWMA":"#94a3b8","TOPSIS":"#2563eb","Kalman Filter":"#8b5cf6","AP-TOPSIS":"#059669","Static DNS":"#d97706"}
    essential=["Algorithm","Queries","Avg resolution (ms)","P95 (ms)","Jitter (ms)","Primary failure (%)","Success (%)","Mean cost (ms)","Recovered queries"]
    st.subheader("1. Algorithm performance")
    phases=["All phases"]+list(dict.fromkeys(r["phase"] for r in results))
    phase=st.selectbox("Evaluate network phase",phases)
    subset=results if phase=="All phases" else [r for r in results if r["phase"]==phase]
    table=summary(subset)
    table=table[table.Algorithm.isin(visible)]
    st.dataframe(table[essential].round(2),hide_index=True,use_container_width=True)
    metric=st.selectbox("Performance graph",["Mean cost (ms)","Avg resolution (ms)","P95 (ms)","Jitter (ms)","Primary failure (%)","Success (%)"])
    fig=px.bar(table,x="Algorithm",y=metric,color="Algorithm",color_discrete_map=colors,text_auto=".2f")
    fig.update_layout(showlegend=False); fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Mean cost includes all attempts, including unsuccessful queries. Average resolution covers successful queries only, including their failover time. Lower is better except success rate.")
    st.download_button("Download full comparison CSV",table.to_csv(index=False),file_name=f"{rid}_comparison.csv")
    # Compare the latest normal and dynamic runs with matching mode and failover.
    comparable=[]
    for k,r in runs.items():
        if r["mode"]==run["mode"] and r["failover"]==run["failover"] and r["results"]:
            comparable.append(summary(r["results"]).assign(Run=k,Scenario=r["scenario"]))
    if comparable:
        cross=pd.concat(comparable,ignore_index=True)
        latest=cross.sort_values("Run").drop_duplicates(["Scenario","Algorithm"],keep="last")
        latest=latest[latest.Algorithm.isin(visible)]
        if latest.Scenario.nunique()==2:
            st.plotly_chart(px.bar(latest,x="Algorithm",y=metric,color="Scenario",barmode="group",title="Normal vs dynamic network"),use_container_width=True)
            st.caption("Latest runs with matching mode and failover; workloads and failure targets can differ.")
    st.subheader("2. AP-TOPSIS: adaptive priorities")
    decisions=pd.DataFrame(run["decisions"])
    if not decisions.empty:
        fig=px.line(decisions,x="batch",y=["latency_weight","jitter_weight","failure_weight"],hover_data=["phase","selected"],labels={"value":"Weight","variable":"Criterion"})
        fig.update_yaxes(tickformat=".0%",range=[0,1])
        for ph,g in decisions.groupby("phase",sort=False):
            if run["scenario"]=="Dynamic network":
                fig.add_vline(x=float(g.batch.min())-.5,line_dash="dot",line_color="gray")
                fig.add_annotation(x=float(g.batch.mean()),y=1.04,yref="paper",text=ph,showarrow=False,font_size=10)
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Weights respond to observed jitter and failure rates, not simply to the phase label. The rolling history can delay recovery.")
    st.subheader("3. Prediction accuracy")
    pred=pd.DataFrame(run["predictions"])
    if not pred.empty:
        pred_table=[]
        for estimator in ["ewma","kalman"]:
            error=pred[estimator]-pred.actual
            pred_table.append({"Estimator":estimator.upper(),"Matched predictions":len(error),"MAE (ms)":abs(error).mean(),"RMSE (ms)":np.sqrt((error**2).mean())})
        st.dataframe(pd.DataFrame(pred_table).round(2),hide_index=True,use_container_width=True)
        chosen=st.selectbox("Prediction resolver",list(dict.fromkeys(pred.resolver)))
        st.plotly_chart(px.line(pred[pred.resolver==chosen],x="batch",y=["actual","ewma","kalman"],labels={"value":"Latency (ms)","variable":"Series"},title="Actual vs prior-batch predictions"),use_container_width=True)
        st.caption("Predictions precede the measured probe; failed observations are excluded equally. Error metrics cover all matched resolvers.")
    else:
        st.info("No matched successful predictions in this run.")
    st.subheader("4. Why AP-TOPSIS selects a resolver")
    details=pd.DataFrame(run["topsis"])
    if not details.empty:
        batch=st.select_slider("Inspect decision batch",options=sorted(details.batch.unique()),value=int(details.batch.max()))
        d=details[details.batch==batch].sort_values("rank")
        st.caption(f"Batch {batch} · {d.iloc[0]['phase']} · Selected: {d.iloc[0]['resolver']}")
        display=d[["rank","resolver","predicted_latency","jitter","failure","closeness"]].copy()
        display["failure"]*=100
        display.columns=["Rank","Resolver","Predicted RTT (ms)","Jitter (ms)","Failure (%)","Closeness"]
        st.dataframe(display.round(3),hide_index=True,use_container_width=True)
        st.caption("Higher closeness is better. All three input criteria are costs (lower is better).")
        with st.expander("TOPSIS calculation details (for viva)"):
            cols=["weighted_latency","weighted_jitter","weighted_failure"]
            st.dataframe(d[["resolver"]+cols+["ideal_distance","worst_distance"]].round(5),hide_index=True)
            st.dataframe(pd.DataFrame([d[cols].min(),d[cols].max()],index=["Ideal best","Ideal worst"]).round(5))
    st.subheader("5. Wireshark / PCAP validation")
    st.caption("Upload the capture from this exact run. Packet RTT measures wire time; injected delays and discarded replies are application-level and do not alter PCAP timestamps.")
    if run["mode"]!="LIVE": st.warning("Synthetic runs cannot be validated against a real capture."); return
    uploaded=st.file_uploader("Capture file",type=["pcap","pcapng"],key=f"capture_{rid}")
    if uploaded and st.button("Validate against PCAP"):
        try:
            with st.spinner("Matching packets using TShark..."):
                checked=validate_capture(uploaded.getvalue(),run["attempts"])
            st.session_state[f"validated_{rid}"]=checked
            checked.to_csv(ROOT/rid/"pcap_validation.csv",index=False)
            (ROOT/rid/"capture.pcapng").write_bytes(uploaded.getvalue())
        except Exception as exc: st.error(str(exc))
    checked=st.session_state.get(f"validated_{rid}")
    if checked is None and (ROOT/rid/"pcap_validation.csv").exists():
        checked=pd.read_csv(ROOT/rid/"pcap_validation.csv",dtype={"pcap_rcode":str})
    if checked is not None:
        st.dataframe(pd.crosstab(checked.resolver,checked.capture_status),use_container_width=True)
        matched=checked[checked.capture_status=="MATCHED"].copy()
        if not matched.empty:
            matched["difference_ms"]=matched.wire_ms-matched.pcap_rtt_ms
            st.metric("Matched transactions",f"{len(matched)}/{len(checked)}")
            st.dataframe(matched.groupby("resolver")[["wire_ms","pcap_rtt_ms","difference_ms"]].mean().round(3),use_container_width=True)
        replay, skipped = pcap_replay(checked)
        with st.expander("Independent PCAP-only replay (optional)"):
            st.caption(f"Complete valid probe batches only; {skipped} excluded. Prior batches determine the next choice. Wire-only, excludes client-side faults and failover.")
            if not replay.empty:
                st.dataframe(replay.round(3),hide_index=True,use_container_width=True)
                replay.to_csv(ROOT/rid/"pcap_wire_comparison.csv",index=False)
            else:
                st.warning("Not enough fully matched valid probe batches for wire-only replay.")
        st.download_button("Download PCAP validation CSV",checked.to_csv(index=False),file_name=f"{rid}_pcap_validation.csv",mime="text/csv")
    st.caption("Missing capture packets are not automatically classified as network failures. UDP-only A-record benchmark; no system DNS configuration changes.")


if __name__ == "__main__":
    main()
