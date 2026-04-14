#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import torch
import transformers


DEFAULT_MODEL_ID = "yrshi/AutoRefine-Qwen2.5-3B-Base"
DEFAULT_RETRIEVAL_URL = "http://127.0.0.1:8000/retrieve"
DEFAULT_INPUT = Path("./Loong/loong_set1_balanced99.jsonl")
DEFAULT_OUTPUT = Path("./Loong/outputs/loong_exper99_predictions.jsonl")

CURR_EOS = {151645, 151643}  # for Qwen2.5 series models
SEARCH_STOP_SEQUENCES = [
    "</search>",
    " </search>",
    "</search>\n",
    " </search>\n",
    "</search>\n\n",
    " </search>\n\n",
]


class StopOnSequence(transformers.StoppingCriteria):
    def __init__(self, target_sequences: List[str], tokenizer: transformers.PreTrainedTokenizerBase):
        self.target_ids = [tokenizer.encode(seq, add_special_tokens=False) for seq in target_sequences]
        self.target_lens = [len(ids) for ids in self.target_ids]

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs: Any) -> bool:
        if input_ids.shape[1] < min(self.target_lens):
            return False
        for token_ids, token_len in zip(self.target_ids, self.target_lens):
            target = torch.as_tensor(token_ids, device=input_ids.device)
            if torch.equal(input_ids[0, -token_len:], target):
                return True
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AutoRefine on selected Loong 99 subset.")
    parser.add_argument("--input_path", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output_path", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--retrieval_url", type=str, default=DEFAULT_RETRIEVAL_URL)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--max_search_turns", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0, help="0 means run all records")
    parser.add_argument("--save_trajectory", action="store_true")
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def get_query(text: str) -> Optional[str]:
    matches = re.findall(r"<search>(.*?)</search>", text, flags=re.DOTALL)
    return matches[-1].strip() if matches else None


def extract_answer(text: str) -> str:
    answer_match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL)
    if answer_match:
        return answer_match.group(1).strip()
    return ""


def format_retrieval_docs(results: List[Dict[str, Any]]) -> str:
    chunks: List[str] = []
    for idx, doc_item in enumerate(results):
        content = doc_item.get("document", {}).get("contents", "")
        if not content:
            continue
        lines = content.split("\n")
        title = lines[0].strip() if lines else ""
        body = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
        chunks.append(f"Doc {idx + 1}(Title: {title}) {body}".strip())
    return "\n".join(chunks)


def retrieve(query: str, retrieval_url: str, topk: int) -> str:
    payload = {
        "queries": [query],
        "topk": topk,
        "return_scores": True,
    }
    response = requests.post(retrieval_url, json=payload, timeout=120)
    response.raise_for_status()
    result = response.json().get("result", [])
    if not result:
        return ""
    return format_retrieval_docs(result[0])


def build_prompt(example: Dict[str, Any]) -> str:
    if isinstance(example.get("prompt"), str) and example["prompt"].strip():
        base = example["prompt"].strip()
    elif isinstance(example.get("instruction"), str) and example["instruction"].strip():
        base = example["instruction"].strip()
    elif isinstance(example.get("question"), str) and example["question"].strip():
        base = example["question"].strip()
    else:
        base = json.dumps(example, ensure_ascii=False)

    system_hint = (
        "You are a helpful assistant excel at answering questions with multi-turn search engine calling. "
        "To answer questions, first reason using <think></think>. "
        "If knowledge is missing, issue <search> query </search>. "
        "After each search result, refine key information in <refine></refine>. "
        "When sufficient, provide concise final answer in <answer></answer>.\n\n"
    )
    return f"{system_hint}{base}\n"


def run_one(
    example: Dict[str, Any],
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    device: torch.device,
    stopping_criteria: transformers.StoppingCriteriaList,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    prompt = build_prompt(example)
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )

    history_parts: List[str] = []
    last_text = ""

    for _ in range(args.max_search_turns + 1):
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        attention_mask = torch.ones_like(input_ids)

        generation_kwargs: Dict[str, Any] = {
            "attention_mask": attention_mask,
            "max_new_tokens": args.max_new_tokens,
            "stopping_criteria": stopping_criteria,
            "pad_token_id": tokenizer.eos_token_id,
            "do_sample": args.temperature > 0,
        }
        if args.temperature > 0:
            generation_kwargs["temperature"] = args.temperature

        with torch.no_grad():
            outputs = model.generate(input_ids, **generation_kwargs)

        generated_tokens = outputs[0][input_ids.shape[1] :]
        output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        history_parts.append(output_text)
        last_text = output_text

        if outputs[0][-1].item() in CURR_EOS:
            break

        full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        query = get_query(full_text)
        if not query:
            break

        docs = retrieve(query, args.retrieval_url, args.topk)
        search_text = f"\n\n{output_text}<documents>{docs}</documents>\n\n"
        history_parts.append(search_text)
        prompt += search_text

    trajectory = "".join(history_parts)
    final_answer = extract_answer(last_text)

    record: Dict[str, Any] = {
        "id": example.get("id"),
        "selected_index": example.get("selected_index"),
        "type": example.get("type"),
        "final_answer": final_answer,
    }
    if args.save_trajectory:
        record["trajectory"] = trajectory
    return record


def main() -> None:
    args = parse_args()
    if not args.input_path.exists():
        raise FileNotFoundError(f"Input file not found: {args.input_path}")

    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_id)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    stopping_criteria = transformers.StoppingCriteriaList([StopOnSequence(SEARCH_STOP_SEQUENCES, tokenizer)])

    rows = list(iter_jsonl(args.input_path))
    if args.limit > 0:
        rows = rows[: args.limit]

    success = 0
    failed = 0

    with args.output_path.open("w", encoding="utf-8") as out_f:
        for idx, row in enumerate(rows, start=1):
            try:
                pred = run_one(row, model, tokenizer, device, stopping_criteria, args)
                out_f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                success += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                err_record = {
                    "id": row.get("id"),
                    "selected_index": row.get("selected_index"),
                    "type": row.get("type"),
                    "error": str(exc),
                }
                out_f.write(json.dumps(err_record, ensure_ascii=False) + "\n")
            if idx % 5 == 0 or idx == len(rows):
                print(f"progress: {idx}/{len(rows)} success={success} failed={failed}")

    print(f"done: total={len(rows)} success={success} failed={failed} output={args.output_path}")


if __name__ == "__main__":
    main()
