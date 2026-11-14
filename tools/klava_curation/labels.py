"""Execute the repository's actual pure label functions without loading CUDA.

AST extraction removes only Dataset/collate and imports; function bodies are
unmodified. This is a label-contract check, not a claim to run model training.
"""
from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path
import sys


def load_contract(repo):
    path = Path(repo) / "src/kava/data/vlm.py"
    tree = ast.parse(path.read_text())
    names = {"tokenizer_image_token", "_common_prefix_len", "_render", "last_query_index", "encode_vlm_conversation",
             "wrap_image", "strip_markers", "_prepend_image", "caption_messages", "_normalize_tool_calls",
             "conversation_messages", "row_to_messages", "row_image_paths", "input_images", "invalid_images",
             "unpad_boxes", "has_tool_calls", "loop_samples", "_scale_box", "current_tool_schema", "scale_tool_schema",
             "row_tools", "scale_boxes"}
    constants = {"IGNORE_INDEX", "IMAGE_TOKEN_INDEX", "IMAGE_PLACEHOLDER", "VISION_START", "VISION_END", "TOOL_DECLARE",
                 "BOX_SCALE", "SYS_VLM", "CAPTION_INSTRUCTIONS", "MAX_IMAGES_PER_ROW", "PADDED_BOX_SOURCES",
                 "PADDED_BOX_FRAME", "_BOX", "_SPECIAL_LITERALS"}
    body = [node for node in tree.body if
            (isinstance(node, ast.FunctionDef) and node.name in names) or
            (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets))]
    if {n.name for n in body if isinstance(n, ast.FunctionDef)} != names:
        raise ValueError("loader_contract_changed")
    from .tool_support import load_tooling
    # The loader imports TOOL_SCHEMAS from kava.tooling; here it comes from the same repository copy.
    ns = {"json": json, "re": re, "TOOL_SCHEMAS": load_tooling(repo).TOOL_SCHEMAS}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return ns


def check(ns, tokenizer, row, stage, max_len, vision_tokens, require_think):
    from .data import structural
    errors = structural(row, stage)
    if errors:
        return {"passed": False, "errors": errors}
    if ns["invalid_images"](row) or (stage == 1 and len(row.get("images") or []) > 1):
        return {"passed": False, "errors": ["invalid_input_images"]}
    msgs = ns["row_to_messages"](row, "align" if stage == 1 else "instruct")
    if not msgs:
        return {"passed": False, "errors": ["loader_drops_messages"]}
    paths = ns["row_image_paths"](row, "align" if stage == 1 else "instruct")
    if len(paths) > ns["MAX_IMAGES_PER_ROW"]:
        return {"passed": False, "errors": ["too_many_images"]}
    tools = ns["row_tools"](row) if stage != 1 else None
    cuts = ns["loop_samples"](row) if stage != 1 else [None]
    # The loader's samples: one per earlier question loop with think, then the whole conversation (loop_samples).
    samples = []
    for cut in cuts:
        sample = msgs if cut is None else msgs[:cut + 1]
        enc = ns["encode_vlm_conversation"](tokenizer, sample, max_len=None, expect_image=bool(paths), tools=tools,
                                            supervise_last_only=cut is not None)
        if enc is None:
            return {"passed": False, "errors": ["loader_drops_row" if cut is None else "loader_drops_loop_sample"]}
        samples.append((cut, sample, enc))
    full = samples[-1][2]
    # Every image marker must have exactly one image (original, then observations).
    markers = full["input_ids"].count(ns["IMAGE_TOKEN_INDEX"])
    if markers != len(paths):
        errors.append("image_marker_count_mismatch")
    # Budget image expansion as well as the pre-expansion text sequence, for every sample.
    expanded = max(len(e["input_ids"]) + e["input_ids"].count(ns["IMAGE_TOKEN_INDEX"]) * (vision_tokens - 1)
                   for _, _, e in samples)
    if expanded > max_len:
        errors.append("context_would_truncate")
    if any(-200 in [t for t, l in zip(e["input_ids"], e["labels"]) if l != -100] for _, _, e in samples):
        errors.append("image_token_is_training_label")

    def spans(sample):
        """Rendered text of the sample and, per assistant message, (start, end) of its turn in that text."""
        rendered = tokenizer.apply_chat_template(sample, tokenize=False, add_generation_prompt=False,
                                                 skip_think=False, enable_thinking=False, tools=tools)
        turns, cursor = {}, 0
        for j, message in enumerate(sample):
            if message["role"] != "assistant":
                continue
            begin = rendered.index("[|assistant|]\n", cursor)
            end = rendered.index("[|endofturn|]", begin)
            turns[j], cursor = (begin, end), end
        return rendered, turns

    def covered(rendered, enc, start, end, want):
        a = ns["tokenizer_image_token"](rendered[:start], tokenizer)
        b = ns["tokenizer_image_token"](rendered[:end], tokenizer)
        lo = ns["_common_prefix_len"](a, enc["input_ids"])
        hi = ns["_common_prefix_len"](b, enc["input_ids"])
        labels = enc["labels"][lo:hi]
        return hi > lo and all((x != -100) if want else (x == -100) for x in labels)

    thinks = {j for j, m in enumerate(msgs) if m["role"] == "assistant" and m.get("reasoning_content")}
    calls = {(j, k) for j, m in enumerate(msgs) if m["role"] == "assistant" for k in range(len(m.get("tool_calls") or []))}
    think_ok, call_ok, results_masked = set(), set(), True
    last = max((j for j, m in enumerate(msgs) if m["role"] == "assistant"), default=None)
    answer_ok = last_think_ok = False
    for cut, sample, enc in samples:
        rendered, turns = spans(sample)
        query = ns["last_query_index"](sample)
        for j, (begin, end) in turns.items():
            message = sample[j]
            region = rendered[begin:end]
            if j > query and message.get("reasoning_content"):
                at = region.find("<think>\n" + message["reasoning_content"].strip())
                if at >= 0 and covered(rendered, enc, begin + at + 8, begin + at + 8 + len(message["reasoning_content"].strip()), True):
                    think_ok.add(j)
                    last_think_ok = last_think_ok or (cut is None and j == last)
            content = (message.get("content") or "").strip()
            if cut is None and j == last:
                at = region.rfind(content) if content else -1
                answer_ok = at >= 0 and covered(rendered, enc, begin + at, begin + at + len(content), True)
            cursor = 0
            for k, _ in enumerate(message.get("tool_calls") or []):
                at = region.find("<tool_call>", cursor)
                stop = region.find("</tool_call>", at) + len("</tool_call>")
                if at >= 0 and covered(rendered, enc, begin + at, begin + stop, True):
                    call_ok.add((j, k))
                cursor = stop
        cursor = 0
        while True:
            at = rendered.find("<tool_result>", cursor)
            if at < 0:
                break
            stop = rendered.find("</tool_result>", at) + len("</tool_result>")
            results_masked &= covered(rendered, enc, at, stop, False)
            cursor = stop
    if not answer_ok:
        errors.append("last_answer_not_fully_supervised")
    if (require_think or (last is not None and msgs[last].get("reasoning_content"))) and not last_think_ok:
        errors.append("last_think_not_fully_supervised")
    if thinks - think_ok - ({last} if last is not None else set()):
        errors.append("tool_turn_think_not_supervised")
    if calls - call_ok:
        errors.append("tool_calls_not_fully_supervised")
    if calls and not results_masked:
        errors.append("tool_result_is_training_label")
    supervised = [t for t, l in zip(full["input_ids"], full["labels"]) if l != -100]
    supervised_text = tokenizer.decode([t for t in supervised if t >= 0])
    return {"passed": not errors, "errors": errors, "input_tokens": len(full["input_ids"]),
            "expanded_tokens_upper_bound": expanded, "supervised_tokens": len(supervised),
            "last_answer_supervised": answer_ok, "last_think_supervised": last_think_ok,
            "tool_call_count": len(calls), "tool_calls_supervised": not (calls - call_ok),
            "tool_results_masked": results_masked, "tool_turn_thinks": len(think_ok - {last}),
            "samples": len(samples), "supervised_text": supervised_text}


def klava_tokenizer(name, repo_root):
    """The tokenizer the loader trains with: the base tokenizer and the repository's KLaVA chat template."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    tokenizer.chat_template = (Path(repo_root) / "src/kava/data/klava_chat_template.jinja").read_text()
    return tokenizer


def main():
    os.environ.update(USE_TORCH="0", USE_TF="0", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    stream = '--stream' in sys.argv
    requests = (json.loads(line) for line in sys.stdin) if stream else [json.load(sys.stdin)]
    tokenizer, ns, contract = None, None, None
    for args in requests:
        requested = (args['tokenizer'], args['repo_root'])
        if contract is None:
            tokenizer = klava_tokenizer(args["tokenizer"], args["repo_root"])
            ns, contract = load_contract(args["repo_root"]), requested
        elif requested != contract:
            raise ValueError('label_worker_contract_changed')
        results = [check(ns, tokenizer, item["row"], item["stage"], args["max_len"],
                         args["vision_tokens"], item.get("require_think", False)) for item in args["items"]]
        print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
