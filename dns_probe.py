"""DNS requests, controlled network conditions and automatic failover."""
import random
import socket
import time
import dns.message
import dns.rcode
import dns.flags

SERVERS = {"Google": "8.8.8.8", "Cloudflare": "1.1.1.1", "Quad9": "9.9.9.9", "OpenDNS": "208.67.222.222"}
DOMAINS = ["google.com", "youtube.com", "amazon.com", "wikipedia.org", "github.com", "microsoft.com", "apple.com", "reddit.com", "stackoverflow.com", "example.com"]
TIMEOUT = 2.0  # Maximum UDP response wait in seconds.

def phase_for(scenario, n, size):
    # Divide the dynamic experiment into four equal phases.
    if scenario == "Normal Wi-Fi":
        return "Normal"
    return ["Normal", "Delay / jitter", "Controlled failure", "Recovery"][min((n-1)//size, 3)]


def fault(phase, server, n, failure_target="Google"):
    # Client-side impairment, never a claim about the public server itself.
    if phase == "Controlled failure" and server == failure_target:
        return 0.0, True
    if phase == "Delay / jitter":
        base = {"Google": 0.09, "Cloudflare": 0.025, "Quad9": 0.04, "OpenDNS": 0.06}[server]
        return base * (1 if n % 2 else 3), False
    return 0.0, False


def query(server, domain, batch, phase, role, algorithm="", attempt=1, demo=False, failure_target="Google"):
    # Build an A-record query and record the timing of this attempt.
    delay, discard = fault(phase, server, batch, failure_target)
    ip = SERVERS[server]
    msg = dns.message.make_query(domain, "A")
    record = dict(batch=batch, phase=phase, role=role, algorithm=algorithm, attempt=attempt,
                  resolver=server, ip=ip, domain=domain, transaction_id=msg.id,
                  source_port=0, timestamp=time.time(), wire_ms=None, latency_ms=None,
                  elapsed_ms=None, success=0, status="ERROR", injected_delay_ms=delay*1000,
                  injected_drop=int(discard), mode="SYNTHETIC" if demo else "LIVE")
    start = time.perf_counter()
    # Practice mode uses simulated observations, without network packets.
    if demo:
        base = {"Google": 35, "Cloudflare": 43, "Quad9": 52, "OpenDNS": 65}[server]
        wire = base + random.Random(f"{batch}:{server}:{role}").uniform(-8, 8)
        record.update(wire_ms=wire, elapsed_ms=2000 if discard else wire+delay*1000,
                      success=int(not discard), status="INJECTED_TIMEOUT" if discard else "NOERROR",
                      latency_ms=None if discard else wire+delay*1000)
        return record
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("", 0))
            sock.connect((ip, 53))
            sock.settimeout(TIMEOUT)
            record["source_port"] = sock.getsockname()[1]
            record["timestamp"] = time.time()
            wire_start = time.perf_counter()
            sock.send(msg.to_wire())
            data = sock.recv(65535)
            record["wire_ms"] = (time.perf_counter()-wire_start)*1000
            response = dns.message.from_wire(data)
            if discard:
                # Intentionally ignore the received response and consume the timeout budget.
                time.sleep(max(0, TIMEOUT-(time.perf_counter()-start)))
                record["status"] = "INJECTED_TIMEOUT"
            elif not msg.is_response(response):
                record["status"] = "INVALID_RESPONSE"
            elif response.flags & dns.flags.TC:
                record["status"] = "TRUNCATED_UDP"
            elif response.rcode() != dns.rcode.NOERROR:
                record["status"] = dns.rcode.to_text(response.rcode())
            elif not any(rr.rdtype == 1 for rr in response.answer):
                record["status"] = "NO_A_ANSWER"
            else:
                if delay:
                    time.sleep(delay)
                record["success"] = 1
                record["status"] = "NOERROR"
    except socket.timeout:
        record["status"] = "NETWORK_TIMEOUT"
    except Exception as exc:
        record["status"] = type(exc).__name__
    record["elapsed_ms"] = (time.perf_counter()-start)*1000
    if record["success"]:
        record["latency_ms"] = record["elapsed_ms"]
    return record


def resolve(ranking, domain, batch, phase, algorithm, failover, demo, failure_target="Google"):
    # Try the ranked resolvers in order until one succeeds.
    attempts = []
    for i, server in enumerate(ranking if failover else ranking[:1], 1):
        r = query(server, domain, batch, phase, "client", algorithm, i, demo, failure_target)
        attempts.append(r)
        if r["success"]:
            break
    last = attempts[-1]
    elapsed = sum(r["elapsed_ms"] for r in attempts)
    return attempts, dict(batch=batch, phase=phase, domain=domain, algorithm=algorithm,
                          primary=ranking[0], final=last["resolver"] if last["success"] else "None",
                          success=last["success"], primary_success=attempts[0]["success"],
                          latency_ms=elapsed if last["success"] else None, cost_ms=elapsed,
                          failovers=len(attempts)-1, recovered=int(len(attempts)>1 and last["success"]))


