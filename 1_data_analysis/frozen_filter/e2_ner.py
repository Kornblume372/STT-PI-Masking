"""Pinned Korean NER. Only the model download command uses the network."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent
# cache/ and temp/ go under PII_OUT (default: this folder). The pinned model files are read from
# PII_MASK_NER_MODEL if set, else from e2_model/ next to this file ("e2_ner.py download" fills it).
ORCH = Path(os.environ.get("PII_OUT", OUT))
MODEL = Path(os.environ.get("PII_MASK_NER_MODEL", OUT / "e2_model"))
REPO = "Leo97/KoELECTRA-small-v3-modu-ner"
REVISION = "bb9d562674e260712d9779f140ff5564a9e44d36"
FILES = {
    "config.json": "433b9d9d6272e0820a62062b13be5d631891d5a509ecb8ae9c782cccfe740a78",
    "model.safetensors": "c7613112988b28df5db3a98e3317521d0eaeeb2e173144e1bd061b2d50286c48",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "tokenizer.json": "d5c7a9a8996aca4fee55a3664381b012bd7dbb3e190061b2591c02502b7171b6",
    "tokenizer_config.json": "4ba179ceb2f3ec5c263ba31328f80abb779d1c2bcbba716697c871fbecb44b84",
    "vocab.txt": "6e886927dfcecd22029b1ba80c10a1374740259c1067fc3a28d964b7ae2d55a7",
}
LABELS = {
    "PS+LC": ("PS", "PER", "LC", "LOC", "AF_ADDR"),
    "PS+LC+DT": ("PS", "PER", "LC", "LOC", "AF_ADDR", "DT"),
    "PS+LC+QT": ("PS", "PER", "LC", "LOC", "AF_ADDR", "QT"),
    "PS+LC+DT+QT+TI": ("PS", "PER", "LC", "LOC", "AF_ADDR", "DT", "QT", "TI"),
}


def verify_files(download=False):
    for name, expected in FILES.items():
        path = MODEL / name
        if not path.is_file() and download:
            MODEL.mkdir(exist_ok=True, parents=True)
            part = path.with_suffix(path.suffix + ".part")
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
            with urllib.request.urlopen(url) as response, part.open("wb") as target:
                shutil.copyfileobj(response, target)
            if hashlib.sha256(part.read_bytes()).hexdigest() != expected:
                raise ValueError(f"download hash mismatch: {name}")
            part.replace(path)
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or unexpected {name}. Use e2_ner.py download for a new installation.")


def infer_entities(texts):
    """Yield one list of (start, end, predicted label) per input transcript."""
    for key, rel in {"HF_HOME": "cache/hf", "TORCH_HOME": "cache/torch",
                     "TORCHINDUCTOR_CACHE_DIR": "cache/torchinductor", "MPLCONFIGDIR": "cache/mpl",
                     "TEMP": "temp", "TMP": "temp", "TMPDIR": "temp"}.items():
        path = ORCH / rel
        path.mkdir(exist_ok=True, parents=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    verify_files()
    import torch
    from transformers import pipeline
    torch.set_num_threads(2)
    nlp = pipeline("token-classification", model=str(MODEL), device=-1,
                   aggregation_strategy="simple")
    # Duplicate spoken responses may be reused within a run. No annotation enters the model.
    texts = list(texts)
    unique = sorted({text for text in texts if text.strip()}, key=lambda text: (len(text), text))
    results = {}
    for text, entities in zip(unique, nlp(unique, batch_size=32, num_workers=0), strict=True):
        results[text] = [(int(x["start"]), int(x["end"]), x["entity_group"].upper()) for x in entities]
    for text in texts:
        yield results.get(text, [])


def select_spans(entities, labels="PS+LC"):
    return [(s, e, "NER_" + g) for s, e, g in entities if g.startswith(LABELS[labels])]


def dev_cache():
    sys.path.insert(0, str(OUT.parent / "feature_ranking"))
    from W5_inventory import DATA, dev_rows
    rows = list(dev_rows(DATA / "tr2/stt/stt_results.csv"))
    output = ORCH / "e2_spans_dev.jsonl"
    part = output.with_suffix(".part")
    with part.open("w", encoding="utf-8") as stream:
        for r, spans in zip(rows, infer_entities(r["hyp"] for r in rows), strict=True):
            record = {"utt": r["utt"], "engine": r["engine"], "spans": spans}
            print(json.dumps(record, ensure_ascii=False), file=stream)
    part.replace(output)
    print(f"{len(rows)} development transcripts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["download", "dev-cache"])
    command = parser.parse_args().command
    if command == "download":
        verify_files(download=True)
    else:
        dev_cache()
