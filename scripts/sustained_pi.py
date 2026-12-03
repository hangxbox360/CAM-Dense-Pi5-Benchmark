#!/usr/bin/env python3
"""Sustained-load test on the Raspberry Pi 5: run one ONNX model back to back for --minutes and log every clip's latency
plus SoC temperature, ARM clock, throttling flags and fan speed. Run it from the pi_bench_20261202c folder's .venv.
    .venv/bin/python sustained_pi.py [--minutes 30] [--threads 4] [--models n1a,n1a_int8k4]
 -> <out>/pi_sustained_<date>_<time>.json / .md / _clips.csv
Input is the fixed ref_input.npy (noise): this measures speed and heat, not accuracy."""
import argparse, csv, glob, json, platform, statistics as st, subprocess, time
from pathlib import Path
import numpy as np, onnxruntime as ort

HERE = Path(__file__).resolve().parent
FILES = {"n1a": "camdense_N1A_fp32.onnx", "n1a_int8k4": "camdense_N1A_int8k4.onnx", "n1a_int8k6": "camdense_N1A_int8k6.onnx"}


def vc(*a):
    try:
        return subprocess.run(["vcgencmd", *a], capture_output=True, text=True, timeout=5).stdout.strip().split("=")[-1]
    except Exception:
        return None


def temp():
    return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000


def fan():
    for p in glob.glob("/sys/class/hwmon/hwmon*/fan1_input"):
        try:
            return int(Path(p).read_text())
        except Exception:
            pass
    return None


def sample(t):
    clk = vc("measure_clock", "arm")
    return dict(t=round(t, 1), temp=temp(), mhz=round(int(clk) / 1e6) if clk else None, throttled=vc("get_throttled"), fan_rpm=fan())


def cool(target, limit):
    t0 = time.time()
    while temp() > target and time.time() - t0 < limit:
        time.sleep(5)
    print(f"  start temperature {temp():.1f} C after {time.time() - t0:.0f} s of cooling", flush=True)


def run(key, threads, minutes):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(str(HERE / "models" / FILES[key]), so, providers=["CPUExecutionProvider"])
    feed = {s.get_inputs()[0].name: np.load(HERE / "ref_input.npy")}
    for _ in range(3):
        s.run(None, feed)
    clips, samples, t0 = [], [sample(0)], time.perf_counter()
    next_s, next_p = 10.0, 60.0
    while (now := time.perf_counter() - t0) < 60 * minutes:
        a = time.perf_counter(); s.run(None, feed); clips.append((now, 1000 * (time.perf_counter() - a)))
        now = time.perf_counter() - t0
        if now >= next_s:
            samples.append(sample(now)); next_s += 10
        if now >= next_p:
            m = [c for t, c in clips if t >= next_p - 60]; x = samples[-1]
            print(f"{key} min {next_p / 60:.0f}/{minutes:g}: {st.median(m):.0f} ms, {x['temp']:.1f} C, {x['mhz']} MHz, "
                  f"fan {x['fan_rpm']}, throttled {x['throttled']}", flush=True)
            next_p += 60
    samples.append(sample(time.perf_counter() - t0))
    return clips, samples


def summarise(clips, samples, minutes):
    w = 60 * min(5, minutes / 2); end = 60 * minutes
    ms = sorted(c for _, c in clips)
    first = st.median(c for t, c in clips if t < w); last = st.median(c for t, c in clips if t >= end - w)
    half = [x["temp"] for x in samples if x["t"] >= end - w]
    return dict(clips=len(ms), median_ms=st.median(ms), p95_ms=ms[int(0.95 * (len(ms) - 1))], max_ms=ms[-1], window_min=w / 60,
                first_window_ms=first, last_window_ms=last, slowdown_pct=100 * (last / first - 1),
                temp_start=samples[0]["temp"], temp_max=max(x["temp"] for x in samples), temp_last_window=st.mean(half),
                mhz_min=min((x["mhz"] for x in samples if x["mhz"]), default=None),
                throttled=sorted({str(x["throttled"]) for x in samples}),
                fan_max=max((x["fan_rpm"] for x in samples if x["fan_rpm"] is not None), default=None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--models", default="n1a,n1a_int8k4"); ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--cool-to", type=float, default=48); ap.add_argument("--cool-max", type=float, default=600)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    base = out / f"pi_sustained_{time.strftime('%Y%m%d_%H%M%S')}"
    res = dict(model=Path("/proc/device-tree/model").read_text().strip("\x00"), platform=platform.platform(), ort=ort.__version__,
               start=time.strftime("%F %T"), minutes=a.minutes, threads=a.threads, runs={})
    with open(f"{base}_clips.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["model", "t_s", "ms"])
        for key in a.models.split(","):
            print(f"[{time.strftime('%T')}] {key}: {a.minutes:g} min at {a.threads} threads", flush=True)
            cool(a.cool_to, a.cool_max)
            clips, samples = run(key, a.threads, a.minutes)
            wr.writerows((key, f"{t:.3f}", f"{c:.2f}") for t, c in clips); f.flush()
            res["runs"][key] = dict(summary=summarise(clips, samples, a.minutes), samples=samples)
            res["end"] = time.strftime("%F %T"); Path(f"{base}.json").write_text(json.dumps(res, indent=1))
    md = [f"# Sustained load, {a.minutes:g} min per model, {a.threads} threads", f"{res['model']} | {res['platform']} | ORT {res['ort']}", "",
          "| model | clips | median ms | p95 ms | max ms | first window ms | last window ms | change | start C | max C | min MHz | max fan rpm | throttled |",
          "|:--|" + "--:|" * 12]
    for k, r in res["runs"].items():
        s = r["summary"]
        md.append(f"| {k} | {s['clips']} | {s['median_ms']:.0f} | {s['p95_ms']:.0f} | {s['max_ms']:.0f} | {s['first_window_ms']:.0f} | "
                  f"{s['last_window_ms']:.0f} | {s['slowdown_pct']:+.1f}% | {s['temp_start']:.1f} | {s['temp_max']:.1f} | {s['mhz_min']} | "
                  f"{s['fan_max']} | {', '.join(s['throttled'])} |")
    Path(f"{base}.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); print("saved", f"{base}.json", flush=True)


if __name__ == "__main__":
    main()
