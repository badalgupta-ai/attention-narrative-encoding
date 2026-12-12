"""Download and reduce every English listener (resumable).

    python scripts/reduce_all.py <cache_dir>
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attnenc import data as D  # noqa: E402


def main(cache: Path) -> None:
    out, tmp = cache / "subjects", cache / "tmp"
    out.mkdir(parents=True, exist_ok=True)
    red = D.Reducer(cache / "atlas")
    subs = D.english_subjects().participant_id.tolist()
    log = open(cache / "reduce_log.jsonl", "a")
    # prefetch the next subject's files while the current one is reduced
    pool = ThreadPoolExecutor(max_workers=2)

    def prefetch(sub):
        if (out / f"{sub}.npz").exists():
            return
        for k in D.bold_keys(sub):
            D.fetch(f"{D.S3}/{k}", tmp / Path(k).name)

    fut = pool.submit(prefetch, subs[0])
    for i, sub in enumerate(subs):
        t0 = time.time()
        fut.result()
        if i + 1 < len(subs):
            fut = pool.submit(prefetch, subs[i + 1])
        try:
            res = D.process_subject(sub, red, out, tmp)
        except Exception as e:  # keep going; failures are logged and retried on rerun
            res = {"sub": sub, "status": f"error: {e!r}"}
        res["seconds"] = round(time.time() - t0, 1)
        log.write(json.dumps(res) + "\n")
        log.flush()
        print(i + 1, len(subs), res, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
