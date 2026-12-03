#!/usr/bin/env python3
"""CAM_Dense Raspberry Pi 5 benchmark (2026-11-20; final model N1A 2026-11-21; INT8 body added 2026-12-02): whole-model ONNX (fp32, trained RWF seed-42 weights), ONNX Runtime CPU.
Models: CAM_Dense N1A (CAM + dense EfficientNetV2-B2, path-swap + adversary training; RWF s42), CAM-GDT (Ghost encoder), EfficientNetV2-B2 teacher (its frame
difference is inside the graph). Every graph takes the normalised RGB clip 1 x 16 x 3 x 224 x 224.
Per model, in its own process: latency at 1 / 2 / 4 threads (median of timed passes, --rounds interleaved rounds),
peak RAM, max |logit - desktop PyTorch logit| on the fixed input ref_input.npy (correctness), SoC temperature/throttling.
    python bench_onnx_pi.py [--quick] [--models cam_dense,cam_gdt,teacher]
 -> results/pi_bench_camdense_<date>_<time>.json / .md"""
import argparse, json, os, platform, statistics, subprocess, sys, time
try:
    import resource
except ImportError:          # Windows (desktop check): no RAM numbers
    resource = None
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE / "results"
MODELS = {"n1a": ("CAM_Dense N1A (final)", "camdense_N1A_fp32.onnx"),
          "cam_gdt": ("CAM-GDT (Ghost)", "camdense_CAM_GDT_fp32.onnx"),
          "teacher": ("EfficientNetV2-B2 teacher", "camdense_B2_fp32.onnx")}
if (HERE / "models" / "camdense_N1A_f8_fp32.onnx").exists():   # 8-frame fallback
    MODELS["n1a_f8"] = ("CAM_Dense N1A, 8 frames", "camdense_N1A_f8_fp32.onnx")
# 2026-12-02: ONNX Runtime static INT8 (QDQ) of the N1A encoder; compensation stage fp32. Calibration: 200 RWF train clips.
#   ref_logits[n1a_int8*] = desktop ONNX Runtime INT8 output (x86); diff_vs_fp32 = vs the desktop PyTorch fp32 logits.
# 2026-12-02b: mixed precision -- encoder INT8 except the k most INT8-sensitive groups (train-clip sensitivity, int8_sens.py)
for _k, _f, _d in (("n1a_int8k4", "camdense_N1A_int8k4.onnx", "N1A INT8 mixed k4"),
                   ("n1a_int8k6", "camdense_N1A_int8k6.onnx", "N1A INT8 mixed k6")):
    if (HERE / "models" / _f).exists():
        MODELS[_k] = (_d, _f)
# 2026-12-02c: the three retrained baselines (RWF s42 weights, fp32). Own input per model in ref_inputs/<key>.npz
#   (SepConvLSTM-M: 16 frames + 15 differences; KianNet: 16 differences of 17 frames; Kang: 16 frames).
for _k, _f, _d in (("islam", "SepConvLSTM-M_fp32.onnx", "SepConvLSTM-M (Islam et al.)"),
                   ("kang", "Kang_et_al_fp32.onnx", "Kang et al."),
                   ("kiannet", "KianNet_fp32.onnx", "KianNet")):
    if (HERE / "models" / _f).exists():
        MODELS[_k] = (_d, _f)
TAG = "@@RESULT@@"


def health():
    out = {}
    for k, cmd in (("temp", ["vcgencmd", "measure_temp"]), ("throttled", ["vcgencmd", "get_throttled"]),
                   ("arm_clock", ["vcgencmd", "measure_clock", "arm"])):
        try:
            out[k] = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            out[k] = None
    return out


def soc_temp():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except Exception:
        return None


def child(key, threads, passes, warmup, cap, min_passes):
    import numpy as np, onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else 0.0
    s = ort.InferenceSession(str(HERE / "models" / MODELS[key][1]), so, providers=["CPUExecutionProvider"])
    own = HERE / "ref_inputs" / f"{key}.npz"
    if own.exists():
        z = np.load(own); feed = {i.name: z[i.name] for i in s.get_inputs()}
    else:
        feed = {s.get_inputs()[0].name: np.load(HERE / "ref_input.npy")}
    out = s.run(None, feed)[0].reshape(1, -1)
    refs = json.loads((HERE / "ref_logits.json").read_text())
    ref = np.array(refs[key], np.float32).reshape(1, -1)
    fp32 = np.array(refs["n1a"], np.float32).reshape(1, -1) if key.startswith("n1a_int8") else ref
    for _ in range(warmup):
        s.run(None, feed)
    ts, t_end = [], time.perf_counter() + cap
    while len(ts) < passes and (time.perf_counter() < t_end or len(ts) < min_passes):
        t = time.perf_counter(); s.run(None, feed); ts.append(1000 * (time.perf_counter() - t))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else 0.0
    print(TAG + json.dumps(dict(ms=statistics.median(ts), p90=sorted(ts)[int(0.9 * (len(ts) - 1))], n=len(ts),
                                peak_mb=peak, added_mb=peak - rss0, max_logit_diff=float(abs(out - ref).max()),
                                diff_vs_fp32=float(abs(out - fp32).max()),
                                file_mb=os.path.getsize(HERE / "models" / MODELS[key][1]) / 2**20,
                                ort=ort.__version__)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--threads", default="1,2,4"); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cool-above", type=float, default=70.0)
    ap.add_argument("--_child", nargs=6)
    a = ap.parse_args()
    if a._child:
        k, th, p, w, c, mp = a._child; return child(k, int(th), int(p), int(w), float(c), int(mp))
    passes, warmup, cap, mp, rounds = (5, 1, 20, 2, 1) if a.quick else (20, 3, 60, 5, a.rounds)
    keys = a.models.split(","); ths = [int(t) for t in a.threads.split(",")]
    RES.mkdir(exist_ok=True); stamp = time.strftime("%Y%m%d_%H%M%S")
    res = dict(host=platform.node(), machine=platform.machine(), platform=platform.platform(), python=platform.python_version(),
               model=(Path("/proc/device-tree/model").read_text().strip("\x00") if Path("/proc/device-tree/model").exists() else None),
               start=time.strftime("%F %T"), health_start=health(), quick=a.quick, rounds=rounds, cells={})
    for r in range(rounds):
        for k in keys:
            for th in ths:
                while (tc := soc_temp()) is not None and tc > a.cool_above:
                    print(f"  waiting: SoC {tc:.1f} C > {a.cool_above} C", flush=True); time.sleep(15)
                h = health()
                pr = subprocess.run([sys.executable, __file__, "--_child", k, str(th), str(passes), str(warmup), str(cap), str(mp)],
                                    capture_output=True, text=True)
                line = [l for l in pr.stdout.splitlines() if l.startswith(TAG)]
                cell = json.loads(line[0][len(TAG):]) if line else {"error": (pr.stderr or pr.stdout)[-800:]}
                cell.update(round=r, health=h)
                res["cells"].setdefault(f"{k}@{th}", []).append(cell)
                print(f"round {r + 1}/{rounds} {MODELS[k][0]:28s} {th} thr: " +
                      (f"{cell['ms']:.0f} ms (p90 {cell['p90']:.0f}, n {cell['n']}) peak {cell['peak_mb']:.0f} MB "
                       f"logit diff {cell['max_logit_diff']:.4f}" if "ms" in cell else "ERROR " + cell["error"][-300:]), flush=True)
    res["end"] = time.strftime("%F %T"); res["health_end"] = health()
    summ = {}
    for key, cells in res["cells"].items():
        ok = [c for c in cells if "ms" in c]
        if ok:
            summ[key] = dict(ms=statistics.median(c["ms"] for c in ok), peak_mb=max(c["peak_mb"] for c in ok),
                             max_logit_diff=max(c["max_logit_diff"] for c in ok), rounds_ok=len(ok))
    res["summary"] = summ
    base = RES / f"pi_bench_camdense_{stamp}"
    (base.with_suffix(".json")).write_text(json.dumps(res, indent=1))
    md = [f"# CAM_Dense Pi benchmark {stamp}", f"{res['model']} | {res['platform']}", "",
          "| model | " + " | ".join(f"{t} thr ms" for t in ths) + " | peak MB | max logit diff |", "|:--|" + "--:|" * (len(ths) + 2)]
    for k in keys:
        cs = [summ.get(f"{k}@{t}") for t in ths]
        md.append(f"| {MODELS[k][0]} | " + " | ".join(f"{c['ms']:.0f}" if c else "err" for c in cs) + " | " +
                  (f"{max(c['peak_mb'] for c in cs if c):.0f} | {max(c['max_logit_diff'] for c in cs if c):.4f} |" if any(cs) else "- | - |"))
    (base.with_suffix(".md")).write_text("\n".join(md) + "\n"); print("\n".join(md)); print("saved", base.with_suffix(".json"))


if __name__ == "__main__":
    main()
