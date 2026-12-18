"""Check original list partition, clip and group exclusivity, labels and media."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from itertools import combinations
import csv
import hashlib
import json
import os
import cv2
import soundfile as sf
import numpy as np
from omg_holdout import OUT, TEST, LISTS, MEDIA, ORIG, SEED, SIZE, NAMES, sha, frame_path, prefix, read_split

def require(condition, why):
    if not condition:
        raise ValueError(str(why))

def media_check(item):
    split, clip = item
    files = {p.name for p in clip.frames}
    require(len(files) == len(clip.frames) and files <= set(os.listdir(clip.frames[0].parent)), clip.name)
    if split == "test":
        for p in clip.frames:
            data = p.read_bytes()
            require(data == (MEDIA["train"] / p.relative_to(TEST)).read_bytes(), p)
            jpg = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            require(jpg is not None and jpg.size > 0, p)
        require(clip.audio.read_bytes() == (MEDIA["train"] / clip.audio.relative_to(TEST)).read_bytes(), clip.audio)
    samples, rate = sf.read(clip.audio, dtype="float32", always_2d=True)
    require(rate > 0 and samples.size > 0 and np.isfinite(samples).all(), clip.audio)
    return hashlib.sha256(samples.tobytes()).hexdigest()

def verify():
    cv2.setNumThreads(1)
    report = {"seed": SEED, "original_sha256": {s:sha(p) for s,p in ORIG.items()}, "splits": {}}
    with (OUT/"clips.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    manifest = {row["clip"]:row for row in rows}
    require(len(manifest) == len(rows) == 2180, "manifest size or duplicates")
    sets = {}
    for split in LISTS:
        clips = read_split(split)
        keys = {c.name for c in clips}
        require(keys == {k for k,v in manifest.items() if v["split"] == split}, split)
        for c in clips:
            r = manifest[c.name]
            require(c.label == int(r["label"]) and len(c.frames) == int(r["frames"]) and
                    np.allclose(c.target,[float(r["arousal"]),float(r["valence"])],atol=2e-5)
                    and np.isfinite(c.landmarks).all(), c.name)
        with ThreadPoolExecutor(8) as pool:
            audio = set(pool.map(media_check, ((split,c) for c in clips)))
        sets[split] = {"clips": keys, "folders": {k.split("/")[0] for k in keys},
                       "prefixes": {prefix(k) for k in keys}, "pcm_hashes":audio}
        report["splits"][split] = {
            "list_sha256":sha(LISTS[split]), "clips":len(keys),
            "prefixes":len(sets[split]["prefixes"]), "folders":len(sets[split]["folders"]),
            "frames":sum(len(c.frames) for c in clips),
            "emotion_counts":dict(Counter(NAMES["omg"][c.label] for c in clips))}
        require(len(report["splits"][split]["emotion_counts"]) == 7, split)
        print(split,report["splits"][split],flush=True)
        del clips
    require(len(sets["test"]["clips"]) == SIZE, "test size")
    test_rows = [r for r in rows if r["split"] == "test"]
    group_sizes = Counter(prefix(r["clip"]) for r in test_rows)
    require(len(group_sizes) >= 16 and max(group_sizes.values()) <= .15 * SIZE, "source concentration")
    for emotion in NAMES["omg"]:
        require(len({prefix(r["clip"]) for r in test_rows if r["emotion"] == emotion}) >= 2, emotion)
    require(sha(ORIG["validation"]) == sha(LISTS["validation"]), "validation modified")
    with ORIG["train"].open("rb") as orig, LISTS["train"].open("rb") as a, LISTS["test"].open("rb") as b:
        for line in orig:
            key = frame_path(line).rsplit("/",1)[0]
            dest = b if key in sets["test"]["clips"] else a
            require(dest.readline() == line, key)
        require(not a.read(1) and not b.read(1), "extra frames")
    report["overlap"] = {}
    for u,v in combinations(sets,2):
        overlap = {k:len(sets[u][k] & sets[v][k]) for k in sets[u]}
        report["overlap"][u+"/"+v] = overlap
        print(u,v,overlap,flush=True)
        require(not overlap["clips"] and not overlap["folders"],overlap)
        if v == "test":
            require(not overlap["prefixes"] and not overlap["pcm_hashes"],overlap)
    require(sum(len(files) for _,_,files in os.walk(TEST/"frames"))==report["splits"]["test"]["frames"],"extra frames")
    require(sum(len(files) for _,_,files in os.walk(TEST/"wave"))==SIZE,"extra WAV")
    report["checks"] = ["original train partition byte exact", "original validation byte exact",
                        "all frame paths and labels checked", "all WAV decoded and PCM hashed",
                        "all test JPG decoded", "test JPG and WAV byte-identical to originals"]
    (OUT/"audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("PASS",flush=True)

if __name__ == "__main__":
    verify()
