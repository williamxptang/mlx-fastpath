"""Fetch the tiny test models of test_completion.py / test_speculative.py into an HF-layout cache with aria2c.
usage: python3 -I fetch-test-models.py CACHE_DIR"""
import json, os, subprocess, sys, urllib.request
CACHE = sys.argv[1]
WANT = {"ggml-org-dev/test-model-stories260K": None, "ggml-org-dev/tinygemma3-GGUF": None,
        "ggml-org-dev/tinyLFM3-Omni-for-testing-gguf": None, "ggml-org-dev/small-test": None,
        "ggml-org-dev/stories15M_MOE": ["stories15M_MOE-F16.gguf"]}
def api(path):
    with urllib.request.urlopen("https://huggingface.co/api/models/" + path, timeout=30) as r:
        return json.load(r)
for repo, only in WANT.items():
    commit = api(repo)["sha"]
    root = os.path.join(CACHE, "models--" + repo.replace("/", "--"))
    for d in ("blobs", "refs", os.path.join("snapshots", commit)):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    open(os.path.join(root, "refs", "main"), "w").write(commit)
    for f in api(f"{repo}/tree/{commit}"):
        name = f["path"]
        if not name.endswith(".gguf") or (only and name not in only):
            continue
        oid = (f.get("lfs") or {}).get("oid") or f["oid"]
        blob = os.path.join(root, "blobs", oid)
        if not os.path.exists(blob):
            url = f"https://huggingface.co/{repo}/resolve/{commit}/{name}"
            subprocess.run(["aria2c", "-x", "16", "-s", "16", "-k", "1M", "--file-allocation=none", "-q",
                            "--checksum=sha-256=" + oid, "-d", os.path.dirname(blob), "-o", oid, url], check=True)
        link = os.path.join(root, "snapshots", commit, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join("..", "..", "blobs", oid), link)
        print(repo, name, os.path.getsize(blob))
