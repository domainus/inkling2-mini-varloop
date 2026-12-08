"""Export oQ4e and oQ8e OptiQ checkpoints from Inkling-2-Mini-Heretic-VarLoop-NVFP4."""
import json
import shutil
import time
from pathlib import Path
from omlx.oq import quantize_oq_streaming

SRC = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-NVFP4"
IMATRIX_CACHE = str(Path("results/varloop_oq_imatrix.safetensors").resolve())

TARGETS = [
    ("oQ4e", "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e", 4, True),
    ("oQ8e", "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ8e", 8, True),
]


def dir_size_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9


def main():
    Path("results").mkdir(exist_ok=True)
    for label, out_dir, level, enhanced in TARGETS:
        out_path = Path(out_dir)
        if out_path.exists():
            print(f"[{label}] Cleaning existing {out_path}")
            shutil.rmtree(out_path)
        print(f"\n=== Quantizing {label} -> {out_dir} (level={level}, enhanced={enhanced}) ===")
        t0 = time.perf_counter()
        last_print = [0.0]

        def cb(phase, pct, *args):
            now = time.perf_counter()
            if now - last_print[0] >= 5.0 or pct >= 99.0:
                detail = args[0] if args else ""
                print(f"  [{label}] {phase:16s} {pct:5.1f}%  {detail}", flush=True)
                last_print[0] = now

        quantize_oq_streaming(
            model_path=SRC,
            output_path=out_dir,
            oq_level=level,
            group_size=64,
            progress_callback=cb,
            text_only=False,
            dtype="bfloat16",
            preserve_mtp=True,
            enhanced=enhanced,
            imatrix_cache_path=IMATRIX_CACHE,
            imatrix_reuse_cache=True,
            imatrix_num_samples=64,
            imatrix_seq_length=512,
        )
        # Preserve varloop_info if present in source
        for extra in ["varloop_info.json", "varloop_training_config.json"]:
            sp = Path(SRC) / extra
            if sp.exists():
                shutil.copy2(sp, out_path / extra)
        dt = time.perf_counter() - t0
        sz = dir_size_gb(out_path)
        mtp_ok = (out_path / "mtp.safetensors").exists()
        print(f"[{label}] DONE in {dt:.1f}s | size={sz:.2f} GB | mtp.safetensors={mtp_ok}")


if __name__ == "__main__":
    main()
