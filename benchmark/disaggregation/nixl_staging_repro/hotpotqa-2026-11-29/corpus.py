"""Freeze HotpotQA validation questions on their unabridged distractor contexts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

from jinja2 import Environment
import pyarrow.parquet as pq
from tokenizers import Tokenizer


DATASET_REV = "1908d6afbbead072334abe2965f91bd2709910ab"
SOURCE_FILE = "distractor/validation-00000-of-00001.parquet"
DATASET_SHA = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
QWEN_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
CONFIG_SHA = "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"
RANGES = {"short": (256, 768), "long_a": (1408, 1727), "long_b": (1728, 2048)}
INSTRUCTION = (
    "Use the supplied Wikipedia passages to answer the question. "
    "Explain your answer in two or three sentences and cite the relevant passage titles."
)


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected input digest for {path.name}")
    return data


def key(*parts):
    text = ":".join(str(s) for s in ("hotpot-fixed-v1", *parts))
    return hashlib.sha256(text.encode()).hexdigest()


def render_user(row):
    titles = row["context"]["title"]
    texts = [" ".join(s.strip() for s in sentences).strip()
             for sentences in row["context"]["sentences"]]
    sections = [title + "\n" + text for title, text in zip(titles, texts, strict=True)]
    prompt = INSTRUCTION + "\n\n" + "\n\n".join(sections) + "\n\nQuestion: " + row["question"].strip()
    return prompt, titles, texts


def prepare(dataset, tokenizer, config, output):
    checked(dataset, DATASET_SHA)
    table = pq.read_table(dataset)
    rows = table.to_pylist()
    tok = Tokenizer.from_str(checked(tokenizer, TOKENIZER_SHA).decode())
    template = Environment().from_string(json.loads(checked(config, CONFIG_SHA))["chat_template"])
    selected = {name: [] for name in RANGES}
    seen_questions, seen_titles, seen_passages = set(), set(), set()
    for idx in sorted(range(len(rows)), key=lambda i: key("select", rows[i]["id"])):
        row = rows[idx]
        user, titles, passages = render_user(row)
        normalized_titles = {t.casefold().strip() for t in titles}
        normalized_texts = {t.casefold().strip() for t in passages}
        question = row["question"].casefold().strip()
        if (len(normalized_titles) != 10 or len(normalized_texts) != 10 or "" in normalized_texts
                or normalized_titles & seen_titles or normalized_texts & seen_passages
                or question in seen_questions):
            continue
        chat = template.render(messages=[{"role": "user", "content": user}],
                               add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(chat, add_special_tokens=False).ids
        bucket = next((s for s, (lo, hi) in RANGES.items() if lo <= len(ids) <= hi), None)
        if bucket is None or len(selected[bucket]) == 34:
            continue
        selected[bucket].append((idx, ids))
        seen_titles.update(normalized_titles)
        seen_passages.update(normalized_texts)
        seen_questions.add(question)
        if all(len(group) == 34 for group in selected.values()):
            break
    if any(len(group) != 34 for group in selected.values()):
        raise ValueError(f"Insufficient independent inputs: { {k: len(v) for k, v in selected.items()} }")

    records = {"warmup_requests": [], "requests": []}
    audit = []
    for wave in range(34):
        phase = "warmup_requests" if wave < 2 else "requests"
        for bucket in sorted(RANGES, key=lambda name: key("order", wave, name)):
            idx, ids = selected[bucket][wave]
            row = rows[idx]
            req_id = len(records[phase]) + (1001 if wave < 2 else 1)
            stratum = "long" if bucket.startswith("long") else "short"
            cap = 96 if wave % 2 == 0 else 128
            records[phase].append(dict(id=req_id, input_ids=ids, stratum=stratum,
                                       input_length=len(ids), max_new_tokens=cap))
            audit.append(dict(
                phase=phase, id=req_id, stratum=stratum, selection_bucket=bucket,
                source_row_zero_based=idx, source_id=row["id"], question_type=row["type"],
                level=row["level"], passage_count=len(row["context"]["title"]),
                input_ids_sha256=hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest(),
                input_length=len(ids), max_new_tokens=cap,
            ))
    plan = json.dumps(records, separators=(",", ":")) + "\n"
    output.mkdir(parents=True, exist_ok=True)
    (output / "plan.json").write_text(plan)
    manifest = dict(
        source=f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/{DATASET_REV}",
        paper="https://aclanthology.org/D18-1259/", source_file=SOURCE_FILE,
        source_sha256=DATASET_SHA, source_rows=len(rows),
        creators="Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan Salakhutdinov, Christopher D. Manning",
        license="CC BY-SA 4.0 as recorded on the dataset card",
        tokenizer=f"https://huggingface.co/Qwen/Qwen3-0.6B/tree/{QWEN_REV}",
        tokenizer_sha256=TOKENIZER_SHA, tokenizer_config_sha256=CONFIG_SHA,
        task="English multi-hop question answering with explanation and passage-title citations. Questions and ten full passages per example come from public HotpotQA validation, distractor configuration, in source order. The question is unmodified. The request contains no gold answer, supporting-fact labels, padding or truncation.",
        scope="Single-turn retrieval-augmented QA with documents already supplied. Retrieval and external reference lookup are outside the timed path.",
        user_instruction=INSTRUCTION, thinking=False, temperature=0, ignore_eos=False,
        selection="Order rows by SHA-256('hotpot-fixed-v1:select:' + source ID), then take up to 34 in each bucket. Questions, normalized titles and complete passages never repeat. Intermix one input from each of three length buckets per triplet. Reserve the first two triplets solely for warmup. Alternate caps by triplet for balanced cap counts in each bucket.",
        ranges=RANGES, measured_per_bucket=32, warmup_per_bucket=2, distinct_questions=len(seen_questions),
        distinct_passages=len(seen_passages), plan_sha256=hashlib.sha256(plan.encode()).hexdigest(),
        measured_output_caps=dict(Counter(r["max_new_tokens"] for r in records["requests"])),
        requests=[row for row in audit if row["phase"] == "requests"],
        warmup_requests=[row for row in audit if row["phase"] == "warmup_requests"],
    )
    (output / "corpus-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "tokenizer", "config", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    prepare(args.dataset, args.tokenizer, args.config, args.output)
