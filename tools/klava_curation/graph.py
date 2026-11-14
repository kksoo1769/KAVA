"""One parent LangGraph and two batch subgraphs own every model transition."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import json
import re
import unicodedata
import os
from pathlib import Path
import sqlite3
import subprocess
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send, interrupt
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langchain_core.runnables import RunnableConfig
from langsmith import tracing_context
from pydantic import ValidationError

from .contracts import (Audit, Config, Diagnosis, Draft, Interpretation, NextTurn, Review,
                        Selection, Quantity, Readiness, PreparationInput, CRITERIA_VERSION)
from .data import (canonical, digest, encode, evaluation_path, inventory, object_hash, observation_images, pick_recipe, recipes_for,
                   truth_rows,
                   save, unused_images, model_source, boxes_preserved, source_image)
from . import model_registry
from .memory import inject as memory_notes
from .journal import Journal, Paused
from .annotations import (annotation_for, cited_url_mismatches, expression_literals, numbers, photo_index_problems,
                          scene_text_mismatches, truth_numbers, ungrounded_numbers, with_grid_cells, without_list_markers,
                          without_prefix_quotes, without_result_urls)
from .backends import ModelBackend
from .efficiency import draft_effort, token_plan
from .tool_support import capabilities, load_tooling, validate_row_receipts, make_context
from .approvals import ApprovalRegistry
from .failures import ItemCallFailure
from .search_budget import SearchBudgetExhausted


TOOL_TURN_RULES = ("web_search는 이미지에 없는 외부 정보(정의·배경·최신 발표·기관 정보 등)가 필요할 때만 한 대화에서 최대 2번 쓴다. "
    "검색어는 이미지에서 확인한 대상으로 구체적으로 쓰고, 답에는 검색 결과의 출처(URL 또는 기관명)를 밝히며, "
    "이미지에서 읽은 값과 검색으로 얻은 정보를 구분한다. 검색 결과에 없는 내용은 지어내지 않는다. "
    "zoom_in의 bbox는 질문에 필요한 부분(행·열 제목·범례 포함)만 담도록 좁게 잡고 원본 면적의 70%를 넘기지 않는다. "
    "bbox 좌표는 원본 기준 0~1 비율을 소수 셋째 자리(0.001 단위)까지 쓴다. 학습할 때 0~1000 정수로 바뀌므로 둘째 자리에서 반올림하지 않는다. "
    "사람 질문에 '[이미지 #1]' 같은 이미지 참조 표기를 쓰지 않는다. "
    "한 대화의 이미지는 입력과 확대본을 합쳐 최대 3장이다(입력 1장이면 zoom_in 최대 2번, 2장이면 1번, 3장이면 쓰지 않는다). 호출 id는 call_1, call_2처럼 1부터 차례로 쓴다. 도구를 부르는 "
    "assistant 턴에서 사용자에게 보일 짧은 진행 문장(value, 예: '표의 합계 행을 확대해서 확인하겠습니다.')은 써도 되고 비워 두어도 된다. "
    "think는 진행 문장이 있든 없든 쓸 수 있으며, 왜 그 도구와 영역이 필요한지 이미지에서 확인한 사실만으로 짧게 적는다.")


# A synthesis draft stops at its first tool call: everything after it would be written without the real result
# (execute_tools discarded it), and the continuation writes the next turn after seeing that result.
DRAFT_TOOL_STOP = ("도구를 부르면 그 assistant 턴에서 멈춘다. tool 결과 턴과 그 뒤의 답은 쓰지 않는다. "
    "호스트가 도구를 실행한 뒤, 실제 결과를 보고 다음 턴을 이어 쓰게 한다. 도구가 필요 없으면 최종 답까지 쓴다.")

# A synthesis continuation returns only the next assistant turn (NextTurn); the host keeps its fixed conversation.
CONTINUATION_INSTRUCTIONS = ("fixed_conversations는 호스트가 확정한 대화이며, tool 턴에는 실제 실행 결과가 들어 있다. "
    "이 대화를 다시 쓰지 말고, 그 뒤에 올 assistant 턴 하나만 반환하라. 그 턴은 다음 도구 호출(그 턴에서 멈추고 결과를 기다린다)이거나 "
    "최종 답변이다. 새 사람 질문, tool 결과, 캡션은 쓰지 마라. 호출 id는 fixed_conversations의 마지막 호출 다음 번호(call_1, call_2 순서)를 쓴다. "
    "최종 답변과 think는 학생에게 제공된 이미지와 실제 도구 결과만 근거로 작성하라. 도구 결과에 질문에 필요한 정보가 없으면, "
    "허용된 횟수 안에서 한 번 더 호출하거나, 확인한 사실과 확인하지 못한 부분을 구분해 밝히는 최종 답변을 쓴다. "
    "web_search 결과를 인용할 때는 공식 기관과 통계 출처를 우선하고, 질문의 기준 시점과 결과의 시점이 다르면 그 차이를 밝힌다.")
CONTINUATION_FEEDBACK_RULE = ("feedback은 이 작업의 앞선 회차가 받은 검사·검수 지적이다. 최종 답변, think, 다음 호출에 관한 지적은 이번 턴에 반영하라. "
    "다만 실제 도구 결과나 이미지와 어긋나는 제안은 따르지 마라. previous_revision_final_turn은 앞선 회차의 최종 턴이며, "
    "그 회차의 도구 결과를 근거로 쓴 것이므로 참고만 하고 이번 회차의 실제 결과로 다시 확인하라.")
REJECTED_CALL_RULE = ("rejected_call은 호스트가 실행 전에 거절한 호출과 그 이유다. 이 호출은 대화에 남지 않는다. "
    "같은 id로 고친 호출을 다시 쓰거나, 도구 없이 답할 수 있으면 최종 답변을 쓴다.")
# The host contract of one conversation (execute_tools): calls in total, web searches, images with the crops.
MAX_TOOL_CALLS, MAX_WEB_SEARCHES, MAX_ROW_IMAGES = 8, 2, 3
TOOL_CALLS_LEFT_RULE = ("tool_calls_left는 이 대화에서 앞으로 더 부를 수 있는 호출 수다. calls는 모든 도구를 합친 수이고, "
    "도구 이름에 붙은 수는 calls를 넘지 않게 이미 계산된 그 도구의 수다. 0이 된 도구는 available_tool_schemas에서 빠지며, "
    "부르면 호스트가 거절한다. 남은 호출이 없으면 이미 받은 결과로 최종 답변을 쓴다.")
# A call over the conversation's budget never runs; the writer is told why when it comes back (execute_tools).
BUDGET_REFUSALS = {"zoom_in_over_image_budget": f"이 대화의 이미지는 입력과 확대본을 합쳐 {MAX_ROW_IMAGES}장까지라 zoom_in을 더 실행할 수 없다.",
                   "web_search_more_than_twice": f"web_search는 한 대화에서 {MAX_WEB_SEARCHES}번까지다.",
                   "too_many_tool_calls": f"한 대화의 도구 호출은 모두 합쳐 {MAX_TOOL_CALLS}번까지다."}
# Search bookkeeping the host keeps in the receipt; the training tool turn leaves it out (src/kava/tooling.observation_text).
HOST_SEARCH_FIELDS = ("search_observed_at", "search_cache_reused")
NUMBER_HINT = (": 이 수치는 정답 주석(또는 질문)에도 도구 결과에도 없다. 주석의 값은 표기 그대로 인용하고, 계산한 값은 calculate 등 "
    "도구로 구한 뒤 그 결과를 그대로 쓰거나 반올림해 쓴다(반올림했으면 답에 밝힌다)")


UNIT_CONSTANTS = ("100", "1000", "10000", "1000000", "100000000", "1000000000000", "12", "24", "60", "365")  # 백만·억·조 included


# Quoted source text (one line, bounded); a straight apostrophe inside or after a word ("it's", "'24") is not a quote.
QUOTED = re.compile(r"""“[^”\n]{0,200}”|‘[^’\n]{0,200}’|「[^」\n]{0,200}」|『[^』\n]{0,200}』|«[^»\n]{0,200}»|"[^"\n]{0,200}"|(?<![\w'])'[^'\n]{1,200}'(?!\w)""")
HANGUL = re.compile(r"[\u3131-\u318e\uac00-\ud7a3]")
OTHER_SCRIPT = re.compile(r"[A-Za-z\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
IDENTIFIER = re.compile(r"^[a-z]+(?:_[a-z0-9]+)+[^\w]*$")  # tool and field names such as zoom_in
LATIN_ONLY = re.compile(r"^[^\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]*[A-Za-z][^\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]*$")


def reasoning_led_by(text, english=False):
    """Think led by the row's language: Korean (English terms, formulas and quotes mixed in) or, for rows whose
    question is English, English (Korean labels mixed in).

    A run of consecutive words in the other script (a legend list, an unquoted line read from the image) weighs at
    most two words, so citing source text does not outweigh the reasoning around it; prose in the other script has
    many runs.
    """
    mostly_quoted = sum(len(m.group()) for m in QUOTED.finditer(text)) * 2 > len(text.strip())
    stripped = QUOTED.sub(" ", text)
    lead, other, raw, run = 0, 0, 0, 0
    for word in stripped.split():
        if IDENTIFIER.match(word) or not (HANGUL.search(word) or OTHER_SCRIPT.search(word)):
            continue  # tool names, numbers and formulas count for neither
        if (bool(LATIN_ONLY.match(word)) and not HANGUL.search(word)) if english else bool(HANGUL.search(word)):
            lead, run = lead + 1, 0
        else:
            run, raw = run + 1, raw + 1
            other += run <= 2
            if run > 8:
                return False  # an unquoted passage in the other language: quote the source text or write it out
    if mostly_quoted and lead < 4:
        return False  # citations may support the reasoning but not carry it
    if lead == 0:
        return not OTHER_SCRIPT.search(text) and not HANGUL.search(text)  # numbers and formulas only
    # A short think (a tool-call turn) passes when it contains the row's language at all.
    return lead + raw <= 4 or lead / (lead + other) >= 0.5


PLACEHOLDER = re.compile(r"<image>|Picture\s*\d+\s*:|\[\s*이미지\s*#?\s*\d*\s*\]")
LEADING_PLACEHOLDERS = re.compile(r"^(?:\s*(?:Picture\s*\d+\s*:\s*)?<image>[ \t]*\n?)+")
# The lookbehind keeps a long whitespace run linear: a match never needs to start inside one.
TRAILING_PLACEHOLDERS = re.compile(r"(?<!\s)(?:\s*<image>)+\s*\Z")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


def english_question(text):
    """A question led by English (image placeholders and quoted text aside): its answer turn reasons in English.

    Words weigh as in reasoning_led_by(english=True): a run of consecutive Korean, Chinese or Japanese words (an unquoted
    label read from the image) weighs at most two, so the label does not make an English question Korean ("... the
    difference between the 수도권 and 지방 groups in the table ..." is English). English leads with at least two
    English words and more English weight than other-script weight; a run of more than eight other-script words is
    a passage, not a label. A Korean question with English terms ("Table 3의 revenue와 cost를 비교하세요") stays Korean."""
    text = QUOTED.sub(" ", PLACEHOLDER.sub(" ", text))
    lead = other = run = 0
    for word in text.split():
        if HANGUL.search(word) or CJK.search(word):
            run += 1
            other += run <= 2
            if run > 8:
                return False
        elif LATIN_ONLY.match(word) and re.search(r"[A-Za-z]{2,}", word):
            lead, run = lead + 1, 0
    return lead >= 2 and lead > other


def text_job(job):
    """A synthesis job whose student gets text only (SynthesisRecipe.modality "text"): its candidate image is kept for
    claims and provenance, but no model sees it and the row is exported without it."""
    return (job.get("task_recipe") or {}).get("modality") == "text"


def quoted_lines(text):
    """Text compared line by line for a verbatim quote: line ends and trailing spaces normalized, blank lines dropped."""
    return "\n".join(line.rstrip() for line in str(text).replace("\r\n", "\n").split("\n") if line.strip())


# Arguments of the pure host tools that carry values the writer read (checked like calculate's operands).
TOOL_OPERANDS = {"statistics": ("values",), "convert_unit": ("value",), "date_calc": ("date", "end_date")}


def tool_operands(call):
    args = call.get("arguments") or {}
    values = []
    for key in TOOL_OPERANDS[call["name"]]:
        value = args.get(key)
        values += value if isinstance(value, list) else [value] if value is not None else []
    return " ; ".join(str(v) for v in values)


# The result fields of the pure host tools that may be cited: never an echo of the call's own operands (the date
# given, the value converted, the values sorted), which would make any operand the writer chose look grounded.
TOOL_RESULT_FIELDS = {"date_calc": ("days", "result"), "convert_unit": ("result",),
                      "statistics": ("count", "sum", "mean", "median", "min", "max", "range", "stdev_sample",
                                     "stdev_population"),
                      "count_text": ("characters", "characters_without_spaces", "words", "lines")}


def pure_tool_values(receipts):
    """The results a pure host tool returned (TOOL_RESULT_FIELDS), as citable strings."""
    found = []
    for receipt in receipts:
        fields = TOOL_RESULT_FIELDS.get(receipt["request"]["name"])
        output = receipt.get("output")
        if fields and isinstance(output, dict):
            found += [str(output[k]) for k in fields if isinstance(output.get(k), (int, str)) and not isinstance(output.get(k), bool)]
    return found


def count_text_quotes(truth, conversations, calls):
    """Why a count_text call does not count a text the row holds, or "": its text must be quoted verbatim from a
    question (a text job) or from the scene-text annotation (an image job), so its count is the count asked for."""
    squash = lambda text: " ".join(unicodedata.normalize("NFC", str(text)).split())
    for call in calls:
        if call["name"] != "count_text":
            continue
        text = squash((call.get("arguments") or {}).get("text", ""))
        if (truth or {}).get("kind") == "scene_text":
            source = squash(" ".join(str(l.get("text", "")) for l in truth.get("lines") or [] if isinstance(l, dict)))
            where = "장면 글자 주석에 있는 글자를 표기와 띄어쓰기 그대로 넣는다"
        else:
            source = squash(" ".join(t["value"] for t in conversations if t["speaker"] == "human"))
            where = "질문에 적은 글을 글자와 띄어쓰기 그대로 넣는다"
        if not text or text not in source:
            return where
    return ""


def offered_schemas(config, support, job):
    """The tool schemas a new job's row declares, in one order (tool_support.capabilities, i.e. tooling.TOOL_SCHEMAS):
    the run's supported adapters, without zoom_in for a text job. A row declares the same list whether or not it calls
    a tool, so the declaration never tells the student whether to call one."""
    wanted = set(config.required_tool_adapters)
    names = [k for k, v in support.items() if k in wanted and v["supported"]]
    schemas = [support[k]["schema"] for k in names]
    return [t for t in schemas if not (text_job(job) and t["function"]["name"] == "zoom_in")]


def receipt_image(job):
    """The image hash a job's tool receipts must name: none for a text job, whose tools register no image."""
    return None if text_job(job) else job.get("image_sha256")


def job_images(job):
    """(path, sha) of every input image the student sees, in order: the primary, then companions."""
    if text_job(job):
        return []
    images = [(job["image"], job["image_sha256"])] if job.get("image") else []
    return images + [(e["image"], e["image_sha256"]) for e in job.get("extra_images", [])]


ORIGINAL_DRAFT_OBJECTIVE = "원본의 의미와 근거를 보존하면서 오류를 고치고 필요한 추론을 보강한다."
ORIGINAL_REVIEW_OBJECTIVE = "원본의 의미·근거 보존 및 오류 복구"
# A think job's original passed the audit: its questions and answers stay, and only the reasoning is added.
THINK_DRAFT_OBJECTIVE = "원본 질문과 답은 원본 검수를 통과했으므로 그대로 두고, 마지막 답을 이미지 근거로 뒷받침하는 학습용 think를 작성한다."
THINK_REVIEW_OBJECTIVE = ("operation이 think다. 원본 질문과 답은 원본 검수를 통과했으므로 그대로 두어야 한다. 후보가 원본 질문과 답을 바꾸지 않고 "
                          "마지막 답을 이미지 근거로 뒷받침하는 think를 더했는지 검수하라. 원본 질문이나 답을 고치거나 지우라고 요구하지 마라. "
                          "원본 답이 이미지와 명백히 어긋나 think로 뒷받침할 수 없으면 그 근거를 적어 exclude하라.")


def original_objective(job, reviewer=False):
    """The objective an original row's job is drafted and reviewed against."""
    if job.get("operation") == "think" and job.get("sources") and all(
            (s.get("row") or {}).get("conversations") for s in job["sources"]):
        return THINK_REVIEW_OBJECTIVE if reviewer else THINK_DRAFT_OBJECTIVE
    return ORIGINAL_REVIEW_OBJECTIVE if reviewer else ORIGINAL_DRAFT_OBJECTIVE


def fixed_turn_key(turn):
    """How a fixed turn re-sent in a continuation is compared. The host keeps its own copy, so only what the model must
    not change counts: human and assistant text, think and calls. zoom_in's default image 1 is dropped, and arguments
    arrive already decoded to dicts (ToolCall.decode_wire_arguments) and compare as values, so 0 and 0.0 are the same.
    A tool turn counts by position and call id only, because the model cannot copy long results exactly; a blank name
    or one equal to the speaker is formatting."""
    if turn.get("speaker") == "tool":
        return {"speaker": "tool", "tool_call_id": turn.get("tool_call_id")}
    calls = []
    for call in turn.get("tool_calls") or []:
        args = call.get("arguments")
        if isinstance(args, dict) and call.get("name") == "zoom_in" and args.get("image", 1) == 1:
            args = {k: v for k, v in args.items() if k != "image"}
        if isinstance(args, dict):
            # The call's own id or name repeated inside its arguments is a copying slip, not a change.
            args = {k: v for k, v in args.items() if not (k == "id" and v == call.get("id"))
                    and not (k == "name" and v == call.get("name"))}
        calls.append((call.get("id"), call.get("name"), args))
    # A name or call id on a human or assistant turn is formatting: only tool turns carry them in the row.
    return {k: v for k, v in turn.items() if k not in ("tool_calls", "name", "tool_call_id")} | {"tool_calls": calls}


def renumbered_calls(conversations, executed):
    """Number the calls not yet run call_1, call_2, ... in conversation order after the `executed` ones, which come
    first and keep their ids (an id is a reference, not content; the row check requires this numbering). Tool turns
    of calls not yet run are placeholders that execute_tools drops, so they are left as written.
    Returns the conversation and the renamed ids as [old, new] pairs."""
    renamed, k, turns = [], 0, []
    for turn in conversations:
        if not turn.get("tool_calls"):
            turns.append(turn)
            continue
        calls = []
        for call in turn["tool_calls"]:
            k += 1
            if k <= executed or call["id"] == f"call_{k}":
                calls.append(call)
            else:
                renamed.append([call["id"], f"call_{k}"])
                calls.append({**call, "id": f"call_{k}"})
        turns.append({**turn, "tool_calls": calls})
    return turns, renamed


def finer_zoom_box(bbox, key, max_area):
    """A zoom box written on the 0.01 grid, widened outward by a deterministic 0.001-0.009 on each side.

    The student is trained on 0-1000 integer boxes (kava.data.vlm.BOX_SCALE); writers round ratios to two decimals
    whatever they are told (nearly all boxes, even after an explicit instruction), so every trained box would be
    a multiple of 10. The widened box still holds the whole region the writer chose; it is the box that runs, so the
    call, its receipt and the zoomed image agree. Boxes already finer, at the image edge only, or that would pass
    max_area stay as written."""
    if not (isinstance(bbox, list) and len(bbox) == 4 and all(type(v) in (int, float) for v in bbox)):
        return bbox
    if not all(abs(v * 100 - round(v * 100)) < 1e-6 for v in bbox):
        return bbox
    digest_bytes = hashlib.sha256(key.encode()).digest()
    step = [(digest_bytes[i] % 9 + 1) / 1000 for i in range(4)]
    x1, y1, x2, y2 = bbox
    box = [round(max(0.0, x1 - step[0]), 3), round(max(0.0, y1 - step[1]), 3),
           round(min(1.0, x2 + step[2]), 3), round(min(1.0, y2 + step[3]), 3)]
    if box == [float(v) for v in bbox] or (box[2] - box[0]) * (box[3] - box[1]) > max_area:
        return bbox
    return box


def zoom_box_values(calls, written=None):
    """Zoom box values a row may quote as coordinates: the boxes that ran and, for a box the host widened
    (finer_zoom_box), the box the writer wrote. `written` is the host's record of those (call id -> written box, kept
    by execute_tools), which check() always passes. Without a record, a box of the shape finer_zoom_box leaves (no
    side on the 0.01 grid except at the image edge) counts as widened from its grid snap. Grid values for every box let
    small whole numbers pass as coordinates by coincidence ("2단어" via y1 0.027 of a box never widened)."""
    values = []
    for call in calls:
        if call["name"] != "zoom_in":
            continue
        box = [v for v in call["arguments"].get("bbox", []) if type(v) in (int, float)]
        values += box
        if written is not None:
            values += [v for v in written.get(call.get("id")) or [] if type(v) in (int, float)]
            continue
        on_grid = [abs(v * 100 - round(v * 100)) < 1e-6 for v in box]
        if len(box) == 4 and not all(on_grid) and all(not g or v == edge for g, v, edge in zip(on_grid, box, (0, 0, 1, 1))):
            values += [round(math.ceil(v * 100 - 1e-9) / 100, 2) for v in box[:2]] + \
                      [round(math.floor(v * 100 + 1e-9) / 100, 2) for v in box[2:]]
    return values


def zoom_sizes(receipts):
    """Pixel sizes the zoom_in calls returned. They are in the tool turn, so quoting one ("a 54x80 crop") is observed,
    not claimed."""
    return [r["output"][k] for r in receipts if r["request"]["name"] == "zoom_in" and isinstance(r.get("output"), dict)
            for k in ("width", "height") if type(r["output"].get(k)) is int]


def tool_calls_left(job, receipts):
    """Calls the host contract still allows after these receipts (execute_tools refuses more): in total and per tool.
    A continuation is told the count instead of working it out: writers asked for a third zoom_in after two had run,
    and their rows were held."""
    used = [r["request"]["name"] for r in receipts]
    calls = max(0, MAX_TOOL_CALLS - len(used))
    zooms = MAX_ROW_IMAGES - 1 - len(job.get("extra_images", [])) - used.count("zoom_in")
    return {"calls": calls, "zoom_in": max(0, min(calls, zooms)),
            "web_search": max(0, min(calls, MAX_WEB_SEARCHES - used.count("web_search")))}


def judged_observations(receipts):
    """Tool results as the reviewer and the supervisor see them: what ran and returned, without the search bookkeeping
    the training tool turn also leaves out. Shown those fields, reviewers asked for the search time in the answer; a
    note saying they are not needed instead was misread as saying they are in the tool turn."""
    return [{"name": r["request"]["name"], "call_id": r["request"]["call_id"], "arguments": r["request"]["arguments"],
             "output": {k: v for k, v in r["output"].items() if k not in HOST_SEARCH_FIELDS}
             if r["request"]["name"] == "web_search" and isinstance(r["output"], dict) else r["output"]} for r in receipts]


def final_turn(conversations):
    """The last assistant answer (no call) of a conversation, or None."""
    for turn in reversed(conversations or []):
        if turn.get("speaker") == "gpt" and not turn.get("tool_calls"):
            return {k: turn.get(k) for k in ("value", "think")}
        if turn.get("speaker") == "human":
            return None
    return None


HEX8 = re.compile(r"[0-9a-f]{8}")
HEX64 = re.compile(r"[0-9a-f]{64}")
# A cited search result URL or tool call ("web_search:call_1") is not an image or text source.
NOT_A_SOURCE = re.compile(r"^(?:https?://|[a-z_]+:call_\d+$)")


def repaired_source_ids(cited, offered):
    """A synthesis draft copies 64-hex source ids by hand and mangles them: a character run mistyped, 10-40 characters
    dropped or repeated, only the end kept, the other kind prefix, or a URL or tool call cited as a source. An id whose
    whole 64-hex body is one offered id's body is that id whatever its kind prefix
    (image: or reuse:; the hex is the image's sha256). Otherwise, within the same kind prefix, it is the one offered id
    it is close to (ratio >= 0.9), else the one sharing its first 8 hex characters, else the one sharing its last 8.
    URLs and tool calls are dropped. When two offered ids match at a step, the id stays as written (and is held)."""
    from difflib import SequenceMatcher
    fixed = []
    for value in cited:
        if value in offered:
            fixed.append(value)
            continue
        if NOT_A_SOURCE.match(str(value)):
            continue
        kind, _, body = str(value).partition(":")
        if HEX64.fullmatch(body):
            twins = [o for o in offered if o.partition(":")[2] == body]
            if twins:
                fixed.append(twins[0] if len(twins) == 1 else value)
                continue
        same = [o for o in offered if o.split(":", 1)[0] == kind]
        match = [o for o in same if SequenceMatcher(None, value, o).ratio() >= 0.9]
        if not match and HEX8.fullmatch(body[:8]):
            match = [o for o in same if o.split(":", 1)[1][:8] == body[:8]]
        if not match and HEX8.fullmatch(body[-8:]):
            match = [o for o in same if o.split(":", 1)[1][-8:] == body[-8:]]
        fixed.append(match[0] if len(match) == 1 else value)
    return list(dict.fromkeys(fixed))


# Host bookkeeping in a previous candidate that a writer has no use for: journal and thread ids, receipt hashes and
# paths, search bookkeeping. Writers copied it back (mangled source ids spliced in such hex; a search time written
# into an answer).
CANDIDATE_HOST_FIELDS = ("call_id", "thread_id", "generation_threads", "zoom_boxes_written")
RECEIPT_HOST_FIELDS = frozenset({"receipt_sha256", "request_hash", "receipt_path", "crop_path", "crop_sha256",
                                 "source_sha256", "source_image_hashes", "search_observed_at", "search_cache_reused"})


def writer_copy(candidate):
    """previous_candidate as the writer sees it: the candidate without host bookkeeping (tool calls, results and
    receipts' requests and outputs stay)."""
    if not candidate:
        return candidate

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in RECEIPT_HOST_FIELDS}
        return [strip(v) for v in value] if isinstance(value, list) else value
    value = {k: v for k, v in candidate.items() if k not in CANDIDATE_HOST_FIELDS}
    if "tool_receipts" in value:
        value["tool_receipts"] = strip(value["tool_receipts"])
    return value


def writer_feedback(reasons, job, previous):
    """Feedback as the writer reads it: a host code the writer cannot act on from its name alone is spelled out. The
    held reason keeps the bare code, so counts and requeue selections stay the same."""
    out = []
    for reason in reasons:  # an original's audit feedback holds one list of reasons per source row
        if not isinstance(reason, str):
            pass
        elif reason == "invalid_combination_provenance":
            unknown = [v for v in (previous or {}).get("source_ids") or [] if v not in job["source_ids"]]
            reason += (": source_ids에는 제공된 source_ids 가운데 실제로 쓴 것만 한 글자도 바꾸지 말고 그대로 복사한다. "
                       "URL이나 도구 호출 id는 출처가 아니다. 제공된 source_ids: " + json.dumps(job["source_ids"]) +
                       ". 받아들이지 않은 값: " + json.dumps(unknown, ensure_ascii=False))
        out.append(reason)
    return out


def calculation_values(expression, truth):
    """Ground-truth values a calculate expression aggregates: each number literal (parsed as src/kava/tooling.calculate
    parses it; a repeated value counts every time) that, normalized as the number_not_in_ground_truth check normalizes
    it, is a number of the host ground truth, except a literal divisor (an average's count). A constant or a header
    number that also appears in the ground truth still counts; the reviewer checks the recipe's conditions. 0 when the
    expression does not parse or there is no ground truth."""
    import ast
    expression = str(expression).replace("^", "**")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError):
        return 0
    known = truth_numbers(truth) if truth else set()
    divisors = {id(n.right) for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div)}
    literals = [numbers(ast.get_source_segment(expression, n) or "") for n in ast.walk(tree)
                if isinstance(n, ast.Constant) and type(n.value) in (int, float) and id(n) not in divisors]
    return sum(1 for v in literals if len(v) == 1 and next(iter(v)) in known)


def text_budget(images, max_len, vision_tokens):
    """Tokens left for questions, thinks and answers once `images` images are expanded, with a margin for the template."""
    return max(300, int((max_len - images * vision_tokens) * 0.85) // 100 * 100)


def synthesis_guidance(job, max_len=4096, vision_tokens=784):
    """Recipe and host ground truth for a synthesis job; empty for original repairs."""
    value = {}
    if job.get("task_recipe"):
        recipe = job["task_recipe"]
        value["task_recipe"] = {"id": recipe["id"], "instruction": recipe["instruction"],
            "required_tools": recipe["required_tools"], "forbid_tools": recipe["forbid_tools"]}
        if job.get("require_think"):
            # The loader trains a row without tool calls as one sample whose template renders only the last think,
            # so "think in every answer" means: the final answer, plus each tool-call turn (trained per turn).
            value["think_placement"] = ("require_think에서 think를 넣는 자리는 마지막 assistant 답과, 도구를 부르는 assistant 턴이다. "
                "도구 호출 없는 중간 assistant 답(여러 턴 대화의 앞선 답)의 think는 비워 둔다: 도구 없는 행은 마지막 think만 학습되고, "
                "호스트 형식 검사도 중간 답의 think를 받지 않는다. 중간 답에 think가 없는 것은 결함이 아니다.")
    if job.get("extra_images"):
        count = 1 + len(job["extra_images"])
        budget = "{:,}토큰".format(text_budget(count, max_len, vision_tokens))
        if count < 3:
            budget += "(zoom_in으로 확대본을 받으면 약 {:,}토큰)".format(text_budget(count + 1, max_len, vision_tokens))
        value["input_images"] = ("학생은 입력 이미지 " + str(count) + "장을 순서대로 받는다(제공된 이미지 순서와 같다). "
            "학생 입력에는 이미지가 'Picture 1:', 'Picture 2:'(, 'Picture 3:') 순서로 붙는다. 질문과 답은 '첫 번째 이미지(Picture 1)'처럼 순서로 가리킨다. "
            "입력 이미지들은 호스트가 주제와 관계없이 고른 것이라 서로 무관할 수 있다. 공통 주제나 연관성을 지어내지 말고, "
            "각 이미지에서 실제로 확인되는 사실로 자연스럽게 답할 수 있는 질문을 만든다. 모든 입력 이미지가 대화에 쓰여야 하며, "
            "질문이 하나면 그 질문이, 여러 턴이면 마지막 질문이 둘 이상의 이미지에서 확인한 사실을 함께 써야 답할 수 있게 만든다"
            "(예: 각 이미지의 값이나 대상을 비교하기, 조건에 맞는 이미지 고르기, 각 이미지의 핵심을 나란히 정리하기). "
            "zoom_in을 쓸 수 있으면 image에 이미지 번호를 지정한다. host_ground_truth는 이미지 순서대로의 목록이며, 주석이 없는 이미지는 null이다. "
            "모든 입력 이미지는 호스트가 확인한 실제 원본 파일이며, 경로 차이로 범위 위반을 판단하지 않는다. "
            "답의 줄머리에 'Picture 1:' 형식을 쓰지 말고 '첫 번째 이미지'처럼 문장으로 가리킨다. "
            "학습 길이 상한 때문에 질문·think·답을 대화 전체에서 합쳐 약 " + budget + " 이내로 쓰되, 필요한 만큼만 간결하게 쓴다.")
    if text_job(job):
        value["text_only"] = TEXT_ONLY_RULE
        if job.get("source_text"):
            value["source_text"] = job["source_text"]
            value["source_text_rule"] = SOURCE_TEXT_RULE
            if value.get("ground_truth_rules"):
                # The image rules (values seen in the image, estimates for unprinted chart values) do not apply: the
                # student reads the quoted text table.
                value["ground_truth_rules"] = TEXT_TRUTH_RULE
        if job.get("text_topic"):
            value["text_topic"] = job["text_topic"]
            value["text_topic_rule"] = TEXT_TOPIC_RULE
    if job.get("reused"):
        value["reused_image"] = {"existing_tasks": job.get("existing_tasks", []),
            "rule": "이 이미지는 이미 학습 데이터에 있고 existing_tasks가 그 질문들이다. 같은 질문이나 같은 능력을 다시 묻지 말고, "
                    "다른 영역·다른 능력(도구 사용, 위치 지정, 계산, 구조화, 비교 등)을 요구하는 새 과제를 만든다."}
    if job.get("ground_truth"):
        value["host_ground_truth"] = job["ground_truth"]
        value["ground_truth_rules"] = ("host_ground_truth는 원천 데이터의 정답 주석으로, 답의 정확성을 확인하는 근거다. 학생은 이미지와 "
            "실제 도구 결과만 본다. 이미지(또는 확대본)에서 실제로 보이지 않는 값을 학생 답이나 think에 쓰지 마라. "
            "values_printed_on_chart가 false면 계열 값은 차트에 인쇄되지 않았으므로 눈금으로 읽을 수 있는 범위에서만 다루고 "
            "추정임을 밝혀라. 질문·think·답·계산식에 쓰는 모든 수치는 주석에 있는 값(표기 형식 그대로)이거나 "
            "calculate 결과여야 한다. 질문에 주석에 없는 수치를 전제로 넣지 마라. 단위 환산·백분율 상수(100 등)와 "
            "zoom_in 영역 좌표는 예외다. kind가 scene_text(간판·문서·영상 자막 등 장면 글자)면 lines·words가 이미지 속 "
            "글자와 정규화 좌표 bbox([x1,y1,x2,y2], 0–1)다. 글자는 주석 표기 그대로 인용하되 이미지와 다르게 보이면 그 글자는 다루지 않고, 작은 글자를 확대할 때는 "
            "그 글자의 bbox를 여유 있게 감싸는 영역으로 zoom_in을 부른다. bbox 좌표와 image_size는 근거 수치가 아니므로 "
            "질문·think·답에 쓰지 않는다. 읽을 수 없는 글자(unreadable_words)는 추측하지 않는다. "
            "kind가 photo_objects(COCO 사진)면 objects는 물체 종류(영어 이름)와 정규화 bbox, captions는 영어 설명이다. 답은 한국어로 쓰고, "
            "작은 물체를 확인할 때는 그 bbox를 여유 있게 감싸 zoom_in을 부른다. 주석은 일부 물체를 빠뜨릴 수 있으니 이미지에서 분명히 보이는 것만 말한다. "
            "개수는 object_counts와 이미지가 모두 맞을 때만 정확한 수로 답하고, crowd_categories에 있는 종류(무리로만 표시됨)는 정확한 수를 말하지 않는다. "
            "dataset이 visual_genome이면 objects(이름·속성·bbox)와 regions(영역 설명 문장·bbox), gqa면 objects(이름·속성·관계·bbox)가 근거다. "
            "이 둘은 같은 물체에 상자가 여러 개 붙어 있어 개수 근거가 아니므로 정확한 개수를 묻거나 답하지 않고, 속성·위치·관계·영역 설명을 다룬다.")
        if (job.get("task_recipe") or {}).get("truth_filter") == "located_target":
            # Positions the host computed from the boxes, so a location answer has a checkable ground truth.
            value["host_ground_truth"] = with_grid_cells(job["ground_truth"])
            value["ground_truth_rules"] += (" cell은 호스트가 bbox 중심으로 계산한 위치다. 이미지를 가로·세로로 셋씩 나눈 칸 가운데 "
                "중심이 놓인 칸을 '위·가운데·아래'와 '왼쪽·가운데·오른쪽'의 조합으로 적었다. 위치를 말할 때는 cell과 이미지가 모두 맞는 대상만 고른다.")
    return value


TEXT_ONLY_RULE = ("이 행의 학생은 이미지 없이 텍스트만 받는다. 이미지·그림·사진·차트의 모양(막대 색, 위치 등)을 언급하지 말고, "
    "질문과 대화에 주어진 글만으로 답할 수 있게 쓴다. zoom_in은 쓸 수 없다. 제공된 도구 가운데 과제에 맞는 도구를 고르고, "
    "도구가 필요 없는 질문에는 도구를 부르지 않고 바로 답한다.")
SOURCE_TEXT_RULE = ("source_text는 원천 표(또는 차트의 값)를 텍스트로 옮긴 것이다. 첫 질문에 source_text를 글자와 줄바꿈 그대로 한 번 넣고 "
    "('다음 표를 보고 …'처럼 표를 가리킨다), 질문은 그 표만으로 답할 수 있게 쓴다. 표의 값을 바꾸거나 빼거나 다시 쓰지 않는다. "
    "질문·think·답·도구 인자에 쓰는 수치는 표에 있는 값(표기 그대로)이거나 도구 결과여야 한다.")
TEXT_TRUTH_RULE = ("host_ground_truth는 source_text로 옮긴 표의 원천 주석이다. 학생은 이미지 없이 질문에 넣은 source_text만 본다. "
    "질문·think·답·도구 인자에 쓰는 모든 수치는 표에 있는 값(표기 그대로)이거나 도구 결과여야 하고, 질문에 표에 없는 수치를 전제로 넣지 않는다. "
    "단위 환산·백분율 상수(100 등)는 예외다. 차트에서 옮긴 표도 값이 표에 적혀 있으므로 추정이라고 쓰지 않는다.")
TEXT_TOPIC_RULE = ("text_topic은 이 질문의 소재다. 레시피 지시에 맞는 범위에서 이 소재로 자연스러운 실생활 질문을 만든다. "
    "질문에 필요한 모든 값과 조건을 질문 안에 적고, 확인할 수 없는 사실(최신 가격, 현재 날짜 등)을 전제하지 않는다.")
# Subjects for made-up text questions (SynthesisRecipe.text_source "none"), drawn per job for variety.
TEXT_TOPICS = ("쇼핑과 할인", "가계부와 생활비", "예금·적금 이자", "여행 일정", "출장 경비", "요리 분량과 재료", "운동 기록",
    "건강 검진 수치", "학교 성적", "수업 시간표", "업무 보고서", "프로젝트 일정", "부동산 면적과 가격", "이사와 짐",
    "날씨와 기온", "교통과 이동 거리", "자동차 연비", "택배와 무게", "글쓰기 분량", "자기소개서", "공문과 안내문",
    "과학 상식", "역사 연표", "기념일과 행사", "농사와 원예", "반려동물 돌봄", "에너지 사용량", "통계 조사 결과",
    "스포츠 경기 기록", "독서 계획")


def truth_text(truth):
    """A table or chart ground truth as the text table a text-only question quotes (TRUTH_FILTERS text_renderable)."""
    lines = [str(truth.get("title") or "").strip()]
    unit = str(truth.get("unit") or "").strip()
    if unit:
        lines.append("(단위: " + unit + ")")
    rows = truth_rows(truth)
    widths = len(rows[0])
    cell = lambda v: str(v).replace("|", "/").replace("\n", " ").strip()
    lines.append("| " + " | ".join(cell(v) for v in rows[0]) + " |")
    lines.append("|" + "---|" * widths)
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows[1:]]
    return "\n".join(line for line in lines if line)


WRITING_NOTES_RULE = ("이 레시피의 앞선 시도에서 반복된 보류 원인을 줄이기 위한 작성 지침이다. 레시피 지시와 기준을 바꾸지 않으며, "
                      "둘이 어긋나면 레시피 지시를 따른다.")


def writer_guidance(job):
    """Writing notes for this job's recipe: the recipe's own writer_notes, then those the improvement loop adopted (or
    is trying). Writers only: the reviewer and the supervisor judge against the recipe instruction itself, so a note
    cannot move the bar."""
    notes = [*((job.get("task_recipe") or {}).get("writer_notes") or []),
             *((job.get("writer_guidance") or {}).get("notes") or [])]
    return {"recipe_writing_notes": {"notes": notes, "rule": WRITING_NOTES_RULE}} if notes else {}


def merge(left, right):
    return {**left, **right}


class State(TypedDict, total=False):
    inventory: dict
    preflight: dict
    cache: dict
    diagnosis: dict
    selection: dict
    readiness: dict
    preparation_input: dict
    preparation_round: int
    plan: dict
    audit_jobs: list
    audits: Annotated[dict, merge]
    audit_summary: dict
    jobs: list
    outcomes: Annotated[dict, merge]
    approved: list
    held: list
    interpretation: dict
    status: str


class AuditState(TypedDict, total=False):
    job: dict
    style: bool
    task_context: dict
    audits: Annotated[dict, merge]


class AuditOutput(TypedDict):
    audits: Annotated[dict, merge]


class BatchOutput(TypedDict):
    outcomes: Annotated[dict, merge]


class BatchState(TypedDict, total=False):
    job: dict
    selection: dict
    task_context: dict
    style: bool
    revision: int
    draft: dict
    label_check: dict
    review: dict
    errors: list
    terminal_failure: bool
    failure: dict
    tool_pending: bool
    tool_round: int
    # This revision's feedback and the previous revision's final turn, for the continuation that writes the answer.
    feedback: list
    previous_final: dict | None
    # A call the host refused before running it, returned to the next continuation once per revision.
    tool_retries: int
    rejected_call: dict | None
    outcomes: Annotated[dict, merge]


def audit_data(job, rows, task_context):
    """The audit request of one audit job: its rows as the judge sees them, the run's task context and, when a row names
    another path of the attached image, the host's evidence that it is the same file (compare_judges.py sends the same)."""
    data = {"rows": [model_source(r) for r in rows], "task_context": task_context}
    # Rows of one image content share this call; a row's own image field may name another path of the same
    # file (a COCO image that GQA or Visual Genome also ships), which the judge must not read as a mismatch.
    # Only a different file name is marked: alias directories of the same name were never misread.
    aliased = [r["row_id"] for r in rows if job.get("image_sha256") and isinstance((r.get("row") or {}).get("image"), str)
               and Path(r["row"]["image"]).name != Path(job["image"]).name]
    if aliased:
        data["host_image_evidence"] = {"attached_image": job["image"], "image_sha256": job["image_sha256"],
            "rows_with_another_path": aliased,
            "note": "첨부 이미지 한 장이 모든 행의 이미지다. rows_with_another_path에 있는 행의 image 경로는 파일 이름이 첨부 파일과 다르지만, 호스트가 sha256으로 확인한 같은 파일의 다른 경로다. 경로나 파일 이름의 차이는 원본의 오류가 아니다."}
    return data


# Failure codes of a combined audit call whose answer came back without a usable structure (local_backend.FAILURE_CODES):
# its rows are judged again one by one.
UNUSABLE_COMBINED_AUDIT = {"max_tokens_truncated", "structured_output_missing"}


class Engine:
    def __init__(self, config: Config, work, backend=None, label_checker=None, journal=None):
        self.config, self.work = config, Path(work).resolve()
        root = Path(config.repo_root).resolve()
        if root != Path(__file__).resolve().parents[2]:
            # A run executes the code under its own repo_root (its frozen copy); refuse any other code.
            raise ValueError("repo_root_is_not_the_running_code:" + str(Path(__file__).resolve().parents[2]))
        if self.work.is_relative_to(root) or self.work.is_relative_to(Path(config.data_root).resolve()):
            raise ValueError("work must be outside repository and original datasets")
        self.work.mkdir(parents=True, exist_ok=True)
        self.backend = backend or ModelBackend(config, self.work)
        # Operating memory snapshot ({group: [notes]}, memory.py) a batch carries into its calls; None without memory.
        self.memory = None
        self.label_worker = None
        if label_checker is None and config.persistent_workers:
            from .workers import LabelWorker
            self.label_worker = LabelWorker(config)
        self.label_checker = label_checker or self.label_worker or self.labels
        code = {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py")) if not p.name.startswith("test_")}
        baseline_bytes = Path(config.efficiency_baseline_report).read_bytes() if config.efficiency_baseline_report else None
        self.efficiency_baseline = json.loads(baseline_bytes) if baseline_bytes else None
        self.efficiency_baseline_sha256 = hashlib.sha256(baseline_bytes).hexdigest() if baseline_bytes else None
        if self.efficiency_baseline is not None:
            token_plan(self.efficiency_baseline, 0, 0)  # Fail before any inference if calibration is incomplete.
        # The role -> model mapping and each referenced model's identity: a run never switches models silently, while
        # endpoints, time limits and unrelated registry entries stay runtime settings.
        binding = {"config": config.model_dump(), "code": code,
                   "model_registry": model_registry.of(config).binding(config),
                   "efficiency_baseline_sha256": self.efficiency_baseline_sha256,
                   "loader_sha256": digest(root / "src/kava/data/vlm.py"),
                   "criteria": CRITERIA_VERSION, "live": self.backend.live}
        tooling_path = root / "src/kava/tooling.py"
        binding["tooling_sha256"] = digest(tooling_path) if tooling_path.exists() else None
        # The chat template decides what the label check (and training) supervises, like the loader itself.
        template_path = root / "src/kava/data/klava_chat_template.jinja"
        binding["template_sha256"] = digest(template_path) if template_path.exists() else None
        binding["tool_service_proofs"] = {name: digest(service.verification_file) if service.verification_file and
            Path(service.verification_file).is_file() else None for name,service in config.tool_services.items()}
        self.owns_journal = journal is None
        self.journal = journal or Journal(self.work, binding, config)
        self.approvals = ApprovalRegistry(config, self.work, self.backend.live)
        self.graph_db = sqlite3.connect(self.work / "graph.sqlite", check_same_thread=False)
        self.graph_db.execute("PRAGMA journal_mode=WAL")
        self.graph_db.execute("PRAGMA synchronous=FULL")
        self.saver = SqliteSaver(self.graph_db, serde=JsonPlusSerializer(allowed_msgpack_modules=[]))
        self.graph = self.build()
        self.invoke_config = {"configurable": {"thread_id": "klava-curation"},
                              "max_concurrency": config.concurrency, "recursion_limit": 500}

    def labels(self, items):
        request = {"repo_root": self.config.repo_root, "tokenizer": self.config.tokenizer,
                   "max_len": self.config.max_len, "vision_tokens": self.config.vision_tokens, "items": items}
        result = subprocess.run([self.config.label_python, "-m", "tools.klava_curation.labels"],
            input=encode(request), text=True, capture_output=True, cwd=self.config.repo_root, timeout=120)
        if result.returncode:
            raise Paused("runtime_error", "label_checker_failed:" + result.stderr[-2000:])
        return json.loads(result.stdout)

    def call(self, role, key, data, schema, config, images=(), style=False, effort_policy=None):
        for path, expected in images:
            if digest(path) != expected:
                raise Paused("runtime_error", "immutable_image_changed:" + path)
        data = memory_notes(data, role, self.memory)
        payload = {"text": encode(data), "images": list(dict.fromkeys(p for p, _ in images))}
        return self.journal.invoke(self.backend, config, role, key, payload, schema, style, effort_policy)

    @staticmethod
    def worker_context(state, new=False):
        context = state.get("task_context", {})
        if new:
            return context
        # A selected synthesis objective must not make unrelated valid originals
        # fail review or change their language, task, or source directory.
        return {"scope": "기존 원본의 개별 과제·언어·의미와 근거를 보존하며 정확성·자연스러움·필요한 추론을 검수한다. 신규 합성 목표나 신규 이미지 디렉터리 제한을 기존 원본에 적용하지 않는다.",
                "student_contract": context.get("host_capabilities", {}).get("stages", {})}

    @staticmethod
    def source_evidence(job):
        if not job.get("new") or not job.get("source_alias"):
            return {}
        alias, resolved = Path(job["source_alias"]), Path(job["image"])
        if alias.resolve(strict=True) != resolved.resolve(strict=True):
            raise Paused("runtime_error", "source_alias_target_changed")
        return {"logical_source_path": str(alias), "resolved_image_path": str(resolved),
                "same_file_verified_by_host": True, "image_sha256": job["image_sha256"],
                "note": "두 경로는 호스트가 동일 파일로 확인한 별칭과 실제 경로다. 문자열 차이만으로 원본 범위 위반으로 판정하지 않는다."}

    def require_annotation_indexes(self):
        """Every start and resume, before any model call: photo recipes need readable photo indexes."""
        problems = photo_index_problems(self.config)
        if problems:
            raise Paused("runtime_error", ",".join(problems))

    def preflight(self, state):
        result = self.backend.preflight()
        save(self.work / "preflight.json", result)
        # The Korean style guide always reaches the writing and judging roles (instructions.STYLE_ROLES); the run-wide
        # switch that adds it to every other role stays off.
        cache = {"style_enabled": False}
        save(self.work / "cache.json", cache)
        return {"preflight": result, "cache": cache, "status": "running"}

    def inspect(self, state):
        path = self.work / "inventory.json"
        inv = json.loads(path.read_text()) if path.exists() else inventory(self.config, self.work)
        expected = [str(Path(m.path).resolve()) for m in self.config.manifests]
        if [m["path"] for m in inv["summary"]["manifests"]] != expected:
            raise Paused("runtime_error", "inventory_manifest_binding_changed")
        for manifest in inv["summary"]["manifests"]:
            if digest(manifest["path"]) != manifest["sha256"]:
                raise Paused("runtime_error", "original_manifest_changed")
        if len(inv["rows"]) > self.config.original_limit:
            raise Paused("runtime_error", "inventory_exceeds_original_limit")
        labels = self.label_checker([{"row": r["row"], "stage": r["stage"]} for r in inv["rows"]])
        for r, check in zip(inv["rows"], labels, strict=True):
            r["label_check"] = check
        inv["summary"]["pilot_supervised_tokens"] = sum(c.get("supervised_tokens", 0) for c in labels)
        epochs = {m["path"]: m["epochs"] for m in inv["summary"]["manifests"]}
        inv["summary"]["pilot_training_token_exposures"] = sum(r["label_check"].get("supervised_tokens", 0) * epochs[r["manifest"]] for r in inv["rows"])
        inv["summary"]["pilot_token_scope"] = "exact loader/tokenizer on selected pilot rows; not corpus extrapolation"
        save(self.work / "inspected.json", inv)
        return {"inventory": inv}

    def diagnose(self, state, config: RunnableConfig):
        data = {"contract": {"stages": {"1": "image caption alignment", "2": "image/text conversations"},
                             "last_assistant_think_supervised": True, "max_len": self.config.max_len},
                "statistics": state["inventory"]["summary"],
                "capability_goals": self.config.capability_goals,
                "audit_instruction": self.config.audit_instruction,
                "selected_goal": (self.config.full_selection or self.config.selection).objective if (self.config.full_selection or self.config.selection) else None,
                "host_tool_capabilities": capabilities(self.config.repo_root, self.config.tool_services),
                "evaluation_failures": self.config.evaluation_failures,
                "examples": [{"manifest": r["manifest"], "line": r["line"], "row": r["row"],
                              "structural_errors": r["structural_errors"]} for r in state["inventory"]["rows"]]}
        planning = self.planning_input(state)
        if planning is not None:
            # Synthesis is planned inside the harness from the whole training data, the audit and earlier synthesis:
            # the diagnosis names the gaps, plans the recipes and proposes what the catalog
            # and the tools cannot cover.
            data.update(planning)
            data["recipes"] = [{"id": r.id, "weight": r.weight, "instruction": r.instruction[:200], "images": r.images,
                                "kinds": list(r.kinds), "truth_filter": r.truth_filter, "required_tools": list(r.required_tools),
                                "forbid_tools": r.forbid_tools, "min_turns": r.min_turns} for r in self.config.synthesis_recipes]
        diagnosis, _ = self.call("diagnose", "composition", data, Diagnosis, config)
        requested = set(self.config.capability_goals)
        covered = [g['goal'] for g in diagnosis['goal_coverage']]
        if requested and (len(covered) != len(set(covered)) or set(covered) != requested):
            raise Paused('runtime_error','diagnosis_must_cover_each_requested_capability')
        save(self.work / "recommendations.json", diagnosis)
        self.apply_recipe_plan(diagnosis)
        return {"diagnosis": diagnosis}

    def planning_input(self, state):
        """What the diagnosis plans synthesis from (full mode only)."""
        return None

    def apply_recipe_plan(self, diagnosis):
        """The diagnosis's recipe plan as the run's starting recipe weights (full mode only)."""

    def select(self, state):
        if self.config.selection:
            selection = self.config.selection.model_dump()
        else:
            value = interrupt({"status": "awaiting_user", "kind": "objective_selection",
                "recommendations": state["diagnosis"], "schema": Selection.model_json_schema(),
                "message": "추천을 선택하거나 목표를 입력하세요. 이미 위임한 경우 실제 사용자 위임 문구를 기록하세요."})
            selection = Selection.model_validate(value).model_dump()
        if selection["max_attempts"] is not None and selection["max_attempts"] > self.config.new_image_limit:
            raise ValueError("selection_exceeds_new_image_limit")
        self.journal.artifact("selection", "user_selection", selection)
        save(self.work / "selection.json", selection)
        return {"selection": selection}

    def prepare(self, state, config: RunnableConfig):
        catalog = self.host_capabilities(state)
        value, _ = self.call("prepare", ["task-readiness", state.get("preparation_round", 0)], {
            "selection": state["selection"], "diagnosis": state["diagnosis"], "host_capabilities": catalog,
            "additional_user_information": state.get("preparation_input", {}),
            "known_constraints": {"max_len": self.config.max_len, "max_revisions": self.config.max_revisions},
        }, Readiness, config)
        ids = {r["id"] for r in value["requirements"]}
        if len(ids) != len(value["requirements"]) or not set(value["missing_information"]) <= ids:
            raise Paused("runtime_error", "readiness_missing_field_ids_invalid")
        blockers = []
        if set(value["input_modes"]) - set(catalog["input_modes"]):
            blockers.append("요청한 입력 방식 중 호스트가 지원하지 않는 것이 있습니다: " + ", ".join(sorted(set(value["input_modes"]) - set(catalog["input_modes"]))))
        if any(not r["exists"] for r in catalog["source_roots"] + catalog["text_sources"]):
            blockers.append("지정된 필수 원본 경로가 존재하지 않습니다.")
        for name in self.config.required_tool_adapters:
            if not catalog["tool_adapters"][name]["supported"]:
                blockers.append("필수 도구 데이터 어댑터 미지원: " + name)
        value["implementation_tasks"] = [{"adapter": name, "missing": catalog["tool_adapters"][name].get("missing", []),
            "next_action": "서비스 검증(예: runner --verify-search) 또는 필요한 구현을 마친 뒤, 이 작업 경로는 폐기하고 새 작업 경로에서 prepare-synthesis부터 다시 시작한다(바인딩이 바뀌어 같은 경로로 재개할 수 없다)."}
            for name in self.config.required_tool_adapters if not catalog["tool_adapters"][name]["supported"]]
        value.update(host_capabilities=catalog, host_blockers=blockers,
                     ready=value["recommendation"] == "ready" and not value["missing_information"] and not blockers)
        self.journal.artifact("readiness:" + str(state.get("preparation_round", 0)), "task_readiness", value)
        save(self.work / "readiness.json", value)
        return {"readiness": value}

    def host_capabilities(self, state):
        credentials = {provider: {"environment_variable": name, "present": bool(os.environ.get(name)),
                                  "authentication_verified": False}
                       for provider, name in self.config.credential_env.items()}
        zoom = "zoom_in_trace" in self.config.required_tool_adapters
        catalog = {"input_modes": ["image", "text"], "max_images_per_row": 3,
            "stages": {"1": "image caption", "2": "text/image human-assistant conversations; final think supported" +
                       ("; tool-call turns may carry think, with or without short visible text; zoom_in returns the crop as an "
                        "additional image observation; a row holds at most 3 images in total: one input image + up to 2 "
                        "crops, two related input images (Picture 1, Picture 2) + at most 1 crop, or three related input images and no crop" if zoom else "")},
            "structured_tool_call_export": False, "web_search_host_adapter": False,
            "credentials": credentials, "original_rows": len(state["inventory"]["rows"]),
            "text_sources": [{"path": p, "exists": Path(p).is_file()} for p in self.config.text_sources],
            "source_roots": [{"path": p, "exists": Path(p).is_dir()} for p in state["selection"].get("source_roots", [])],
            "scope": {"original_limit": self.config.original_limit, "new_image_limit": self.config.new_image_limit,
                      "new_image_files_generated": 0, "model_training": False}}
        catalog["tool_adapters"] = capabilities(self.config.repo_root,self.config.tool_services)
        catalog["structured_tool_call_export"] = True
        catalog["supported_tool_trace_adapters"] = [k for k, v in catalog["tool_adapters"].items() if v["supported"]]
        if catalog["tool_adapters"]["web_search_trace"]["supported"]:
            catalog["input_modes"] += ["web_grounded_qa","web_tool_trace"]
            catalog["web_search_host_adapter"] = True
        for name,service in self.config.tool_services.items():
            if service.credential_env:
                catalog["credentials"][name] = {"environment_variable":service.credential_env,
                    "present":bool(os.environ.get(service.credential_env)),
                    "authentication_verified":catalog["tool_adapters"][name]["supported"]}
        return catalog

    def readiness_gate(self, state):
        if state["readiness"]["ready"]:
            return Command(goto="plan")
        value = interrupt({"status": "awaiting_user", "kind": "task_requirements",
            "readiness": state["readiness"], "schema": PreparationInput.model_json_schema(),
            "message": "누락된 작업 조건을 알려 주세요. API 키 값은 대화에 입력하지 말고 호스트 환경에 설정하세요. 미지원 도구는 확인 답변만으로 활성화되지 않습니다."})
        reply = PreparationInput.model_validate(value).model_dump()
        allowed = set(state["readiness"]["missing_information"])
        if set(reply["answers"]) - allowed:
            raise ValueError("answer_only_requested_requirement_ids")
        selection = dict(state["selection"])
        if reply["revised_objective"]:
            selection.update(objective=reply["revised_objective"], user_instruction=reply["user_instruction"], basis="explicit_user_request")
        index = state.get("preparation_round", 0) + 1
        if index > 3:
            raise Paused("runtime_error", "readiness_round_limit_requires_new_plan")
        self.journal.artifact("preparation_input:" + str(index), "user_requirement_response", reply)
        return Command(goto="prepare", update={"preparation_input": reply, "selection": selection, "preparation_round": index})

    def plan(self, state, config: RunnableConfig):
        groups = defaultdict(list)
        for row in state["inventory"]["rows"]:
            groups[row.get("image_sha256") or row["row_id"]].append(row)
        audit_jobs = [{"id": key, "rows": rows, "image": rows[0].get("image"),
                       "image_sha256": rows[0].get("image_sha256")} for key, rows in groups.items()]
        candidates = unused_images(self.config, self.work, self.config.new_image_limit,
                                   state["selection"].get("source_roots", [])) if self.config.new_image_limit else []
        quantity, _ = self.call("quantity", "quantity-recommendation", {
            "objective": state["selection"]["objective"], "statistics": state["inventory"]["summary"],
            "diagnosis": state["diagnosis"], "verified_candidate_count": len(candidates),
            "task_readiness": state["readiness"],
            "pilot_limit": self.config.new_image_limit, "candidate_paths": [s["image"] for s in candidates],
            "verified_source_aliases": [self.source_evidence({**s, "new": True}) for s in candidates],
            "call_limit": self.config.max_calls, "model_seconds": self.config.model_seconds,
        }, Quantity, config)
        selection = dict(state["selection"])
        recommended = min(quantity["pilot_approved_target"], len(candidates), self.config.new_image_limit)
        if selection["approved_target"] is None:
            selection["approved_target"] = recommended
        if selection["max_attempts"] is None:
            selection["max_attempts"] = min(max(quantity["pilot_max_attempts"], selection["approved_target"]), self.config.new_image_limit)
        Selection.model_validate(selection)
        save(self.work / "quantity-recommendation.json", quantity)
        save(self.work / "resolved-selection.json", selection)
        # Calls already made are included; enforce an aggregate cap only when set.
        worst = 6 + len(audit_jobs) + (len(audit_jobs) + selection["max_attempts"]) * (2 * (1 + self.config.max_revisions))
        plan = {"original_rows": len(state["inventory"]["rows"]), "image_batches": len(audit_jobs),
                "approved_new_target": selection["approved_target"],
                "max_new_attempts": selection["max_attempts"], "max_revisions": self.config.max_revisions,
                "concurrency": self.config.concurrency, "max_calls": self.config.max_calls,
                "model_seconds": self.config.model_seconds, "worst_case_calls": worst,
                "may_stop_before_target": self.config.max_calls is not None and worst > self.config.max_calls,
                "billing_bound": "not a price guarantee", "quantity_recommendation": quantity,
                "new_candidates": candidates[:selection["max_attempts"]]}
        plan["writer_effort_policy"] = self.config.writer_effort_policy
        if self.config.efficiency_baseline_report:
            plan["token_plan"] = token_plan(self.efficiency_baseline, plan["original_rows"], len(plan["new_candidates"]), self.config.planning_token_budget)
            plan["token_plan"]["baseline_sha256"] = self.efficiency_baseline_sha256
            save(self.work / "token-plan.json", plan["token_plan"])
        elif self.config.planning_token_budget:
            raise Paused("runtime_error", "token_plan_requires_measured_baseline_report")
        save(self.work / "plan.json", plan)
        self.journal.artifact("plan", "plan", plan)
        return {"plan": plan, "audit_jobs": audit_jobs, "selection": selection}

    def audit(self, state, config: RunnableConfig):
        job = state["job"]
        rows = job["rows"]
        if job.get("image_sha256") and digest(job["image"]) != job["image_sha256"]:
            raise Paused("runtime_error", "immutable_image_changed:" + job["image"])
        reused, pending = {}, []
        for row in rows:
            if row.get("requeue") == "reaudit":
                # The earlier hold has no judgment; never reuse its imported quarantine.
                pending.append(row)
                continue
            if row.get("requeue") == "repair" and row.get("requeue_assessment"):
                prior = row["requeue_assessment"]
                reused[row["row_id"]] = prior
                self.journal.event("audit", "approval_reused", {"kind": "requeue", "row_id": row["row_id"],
                    "call_id": prior.get("call_id"), "receipt_work": prior.get("receipt_work")})
                continue
            prior = None if row.get("evaluation_overlap") or evaluation_path(row.get("image")) else self.approvals.audit(row)
            if prior is None and not row.get("evaluation_overlap") and not evaluation_path(row.get("image")):
                journal = getattr(self.journal, "parent", self.journal)
                imported = journal.get_artifact("imported-audit:" + row["row_id"], "imported_original_judgment")
                if imported:
                    value = imported
                    if (value["row_sha256"] == row["row_sha256"]
                            and value["image_sha256"] == row.get("image_sha256") and value["stage"] == row["stage"]):
                        prior = value["assessment"]
            if prior:
                reused[row["row_id"]] = prior
                self.journal.event("audit", "approval_reused", {"kind": "source", "row_id": row["row_id"],
                    "key": prior.get("approval_reuse", {}).get("key", "imported-audit:" + row["row_id"])})
            else:
                pending.append(row)
        rows = pending
        failed = {}
        images = [(job["image"], job["image_sha256"])] if job.get("image_sha256") else []
        if not rows:
            value, receipt = {"assessments": []}, {}
        elif job.get("image") and not images:
            # Missing image cannot receive an evidence-based semantic pass.
            value = {"assessments": [{"row_id": r["row_id"], "decision": "exclude",
                     "reasons": ["image_unreadable"], "taxonomy": {"task": "unknown", "language": "other",
                         "difficulty": "basic", "visual_type": "other", "dialogue": "single", "reasoning_needed": False}}
                     for r in rows]}
            receipt = {"call_id": None, "thread_id": None}
        else:
            try:
                value, receipt = self.call("audit", job["id"], audit_data(job, rows, self.worker_context(state)), Audit,
                                           config, images, state["style"])
            except ItemCallFailure as exc:
                # A resumed batch meets its recorded failure again as `previous_effect_requires_reconciliation`: it is
                # classified by the error the call recorded, so the rows take the same path as on the first run.
                reason = getattr(exc, "previous_error", None) or str(exc)
                code = reason.split(":", 1)[1] if reason.startswith("model_turn_failed:") else None
                # A rejected request repeats for each row of the image; sending the rows alone would only trip the
                # breaker. Only an answer without a usable structure goes out again row by row.
                if len(rows) > 1 and (exc.status == "completed" or code in UNUSABLE_COMBINED_AUDIT):
                    # A combined judgment came back but unusable (invalid output, no structured output): each row is
                    # judged again alone below. An unknown outcome (timeout, lost connection) still holds the group.
                    self.journal.event("audit", "audit_combined_unusable", {"job": job["id"], "rows": len(rows), "reason": str(exc)})
                    value, receipt = {"assessments": []}, {}
                else:
                    failed = self.failed_audits(rows, exc)
                    value, receipt, rows = {"assessments": []}, {}, []
        # Each row judged exactly once under its own id keeps its judgment, so a combined call that left a row out,
        # judged one twice or mistyped an id no longer loses all its rows. A partial output can shift judgments by one
        # row next to the row it left out (kept judgments quoted the missing neighbour's text), so the rows next to
        # every missing or repeated row are judged again too, and the kept judgments never enter the shared approval
        # registry (partial_call).
        received = [a["row_id"] for a in value["assessments"]]
        counts, order = Counter(received), [r["row_id"] for r in rows]
        bad = [i for i, row_id in enumerate(order) if counts[row_id] != 1]
        near = {order[j] for i in bad for j in (i - 1, i + 1) if 0 <= j < len(order)} if received else set()
        # Judgments for row ids the call did not send also make the answer partial, as do missing or repeated rows.
        unknown = set(received) - set(order)
        judged = [({**a, "partial_call": True} if bad or unknown else a, receipt) for a in value["assessments"]
                  if a["row_id"] in order and counts[a["row_id"]] == 1 and a["row_id"] not in near]
        missing = [r for r in rows if counts[r["row_id"]] != 1 or r["row_id"] in near]
        if received and (bad or unknown):
            self.journal.event("audit", "audit_rows_partly_judged", {
                "call_id": receipt.get("call_id"), "rows": len(order), "kept": len(judged),
                "neighbours": sorted(near - {order[i] for i in bad}),
                "missing": sorted(set(order) - set(received)), "repeated": sorted(k for k, n in counts.items() if n > 1),
                "unknown": sorted(unknown)})
            if unknown and not missing and self.config.failure_policy != "continue":
                # Every row judged once plus invented ids: nothing to judge again. A mistyped id leaves its row
                # missing, which is judged again below like any other partial answer.
                raise Paused("runtime_error", "audit_did_not_judge_each_row_once")
        if missing and len(rows) > 1:
            # The rows a combined judgment did not keep (or every row of an unusable one) are judged again, each on
            # its own call and in parallel.
            self.journal.event("audit", "audit_rejudged_alone", {"job": job["id"], "rows": [r["row_id"] for r in missing]})

            def alone(r):
                try:
                    return r, self.call("audit", [job["id"], "row", r["row_id"]], audit_data(job, [r], self.worker_context(state)),
                                        Audit, config, images, state["style"]), None
                except ItemCallFailure as exc:
                    return r, None, exc
            with ThreadPoolExecutor(max_workers=min(4, len(missing))) as pool:
                outcomes = list(pool.map(alone, missing))
            for r, answer, exc in outcomes:
                if exc is not None:
                    failed.update(self.failed_audits([r], exc))
                    continue
                single, single_receipt = answer
                if [a["row_id"] for a in single["assessments"]] == [r["row_id"]]:
                    judged.append((single["assessments"][0], single_receipt))
                elif self.config.failure_policy == "continue":
                    exc = ItemCallFailure(single_receipt.get("call_id"), "audit", "completed", "audit_did_not_judge_each_row_once")
                    failed.update(self.failed_audits([r], exc))
                else:
                    raise Paused("runtime_error", "audit_did_not_judge_each_row_once")
        elif missing:
            if self.config.failure_policy == "continue":
                exc = ItemCallFailure(receipt.get("call_id"), "audit", "completed", "audit_did_not_judge_each_row_once")
                failed.update(self.failed_audits(missing, exc))
            else:
                raise Paused("runtime_error", "audit_did_not_judge_each_row_once")
        assessments = {a["row_id"]: {**a, "call_id": rec.get("call_id"), "thread_id": rec.get("thread_id")} for a, rec in judged}
        assessments.update(reused)
        assessments.update(failed)
        for r in job["rows"]:
            a = assessments[r["row_id"]]
            if a.get("audit_completed") is False:
                # Imported holds must remain visible in this batch's ledger as
                # well, so another transfer cannot lose their quarantine.
                self.journal.artifact("audit:" + r["row_id"], "original_judgment", a)
                self.journal.artifact("failure:audit:" + r["row_id"], "item_failure", a)
                continue
            try:
                validate_row_receipts(self.config.repo_root, r["row"],
                    [*self.config.tool_receipt_roots, *a.get("approval_reuse", {}).get("receipt_roots", [])], r.get("image_sha256"))
            except (ValueError, OSError, KeyError, TypeError):
                a.update(decision="exclude", reasons=[*a["reasons"], "unverified_tool_execution"])
            if (r["structural_errors"] or not r["label_check"]["passed"]) and a["decision"] == "pass":
                a["decision"] = "repair"
                a["reasons"] += r["structural_errors"] + r["label_check"]["errors"]
            self.journal.artifact("audit:" + r["row_id"], "original_judgment", a)
        return {"audits": assessments}

    def failed_audits(self, rows, failure):
        assessments = {}
        for row in rows:
            value = {"row_id": row["row_id"], "decision": "exclude", "reasons": ["audit_unavailable", str(failure)],
                "taxonomy": {"task": "unreviewed", "language": "other", "difficulty": "basic", "visual_type": "other",
                    "dialogue": "single", "reasoning_needed": False}, "audit_completed": False,
                "call_id": failure.call_id, "thread_id": None, "failure": failure.record()}
            assessments[row["row_id"]] = value
            self.journal.artifact("audit:" + row["row_id"], "original_judgment", value)
            self.journal.artifact("failure:audit:" + row["row_id"], "item_failure", value)
        return assessments

    def candidate_failure(self, state, failure, revision=None):
        record = failure.record()
        self.journal.artifact(f"failure:{state['job']['id']}:{state.get('revision', -1)}:{failure.role}", "item_failure", record)
        return {"draft": state.get("draft", {}), "revision": state.get("revision", -1) if revision is None else revision,
            "errors": [*state.get("errors", []), "model_call_failed:" + str(failure)], "terminal_failure": True,
            "failure": record, "label_check": state.get("label_check", {"passed": False, "errors": ["model_call_failed"]}),
            "review": {"decision": "exclude", "reasons": ["unverified_candidate_cannot_be_approved"]}}

    def aggregate(self, state):
        rows = state["inventory"]["rows"]
        if set(state["audits"]) != {r["row_id"] for r in rows}:
            raise Paused("runtime_error", "pilot_census_incomplete")
        counts = Counter(a["decision"] for a in state["audits"].values())
        taxonomy = {key: dict(Counter(a["taxonomy"][key] for a in state["audits"].values()
                                    if a.get("audit_completed") is not False))
                    for key in ("task", "language", "difficulty", "visual_type", "dialogue", "reasoning_needed")}
        jobs, outcomes = [], {}
        for group in state["audit_jobs"]:
            eligible = [r for r in group["rows"] if state["audits"][r["row_id"]]["decision"] != "exclude" and not r.get("evaluation_overlap") and not evaluation_path(r.get("image"))]
            verified = [r for r in eligible if state["audits"][r["row_id"]]["decision"] == "pass"]
            base = {"id": object_hash(["original", group["id"]])[:24], "image": group.get("image"),
                    "image_sha256": group.get("image_sha256"), "family": group["rows"][0].get("family"),
                    "new": False}
            if not eligible:
                outcomes[base["id"]] = {"job": {**base, "sources": group["rows"], "operation": "exclude"},
                    "status": "held", "reasons": ["excluded_or_evaluation_overlap", *sorted({reason for row in group["rows"]
                        for reason in state["audits"][row["row_id"]]["reasons"]})]}
                continue
            # Every repair judgment needs its own recovery outcome, even when
            # another row on this image passes or is combined.
            repairs = [r for r in eligible if state["audits"][r["row_id"]]["decision"] == "repair"]
            for row in repairs:
                require = state["audits"][row["row_id"]]["taxonomy"]["reasoning_needed"]
                jobs.append({**base, "id": object_hash([base["id"], "repair", row["row_id"]])[:24],
                    "operation": "repair", "sources": [row], "source_ids": [row["row_id"]],
                    "source_taxonomies": [state["audits"][row["row_id"]]["taxonomy"]],
                    "require_think": require, "stage": 2 if require else row["stage"],
                    "feedback": [state["audits"][row["row_id"]]["reasons"]]})
            if not verified:
                continue
            require = any(state["audits"][r["row_id"]]["taxonomy"]["reasoning_needed"] for r in verified)
            if len(verified) >= 2:
                operation, sources = "combine", verified
            elif len(verified) == 1 and (not require or verified[0]["label_check"].get("last_think_supervised")):
                row = verified[0]
                job = {**base, "sources": verified, "operation": "unchanged", "require_think": require}
                outcomes[base["id"]] = {"job": job, "status": "approved", "stage": row["stage"],
                    "row": row["row"], "label_check": row["label_check"], "independent_review": state["audits"][row["row_id"]],
                    "taxonomy": state["audits"][row["row_id"]]["taxonomy"]}
                continue
            else:
                operation, sources = "think", verified
            jobs.append({**base, "operation": operation, "sources": sources,
                         "source_taxonomies": [state["audits"][r["row_id"]]["taxonomy"] for r in sources],
                         "source_ids": [r["row_id"] for r in sources], "require_think": require,
                         "stage": 2 if require or operation == "combine" else sources[0]["stage"],
                         "feedback": [state["audits"][r["row_id"]]["reasons"] for r in sources]})
        new_inputs = state["plan"]["new_candidates"]
        text = []
        for p in self.config.text_sources:
            path = Path(p).resolve(strict=True)
            if not path.is_relative_to(Path(self.config.data_root).resolve()):
                raise ValueError("text_evidence_outside_data_root")
            if path.stat().st_size > 64000:
                raise ValueError("text_evidence_too_large")
            text.append({"source_id": "text:" + digest(path), "path": str(path), "sha256": digest(path), "text": path.read_text()})
        for source in new_inputs:
            identity = object_hash(["new", source["source_id"]])[:24]
            source = dict(source)
            decided = "task_recipe" in source  # FullEngine fixed the recipe (possibly none) for this candidate
            chosen_recipe = source.pop("task_recipe", None)
            companions = source.pop("companions", [])
            job = {"id": identity, **source,
                   "new": True, "operation": "synthesize", "sources": text,
                   "source_ids": [source["source_id"], *[t["source_id"] for t in text]],
                   "require_think": state["selection"]["require_think"] and state['selection'].get('stage', 2) == 2,
                   "stage": state['selection'].get('stage', 2), "feedback": []}
            # 알려진 원천(AI-Hub 표·차트)의 정답 주석은 작성·검수의 확인 근거로만 쓴다.
            truth = annotation_for(source["image"], self.config.annotation_index_dir) if source.get("image") else None
            if companions:
                # Two input images: the companion is a second user image with its own ground truth.
                job["extra_images"] = [{"image": c["image"], "image_sha256": c["image_sha256"], "source_id": c["source_id"],
                                        "family": c.get("family") or "path:" + c["image"]} for c in companions]
                job["source_ids"] = [source["source_id"], *[c["source_id"] for c in companions], *job["source_ids"][1:]]
                truths = [truth, *[annotation_for(c["image"], self.config.annotation_index_dir) for c in companions]]
                if any(truths):
                    job["ground_truth"] = truths  # in image order; a missing annotation stays None
            elif truth:
                job["ground_truth"] = truth
            fitting = recipes_for(self.config.synthesis_recipes, truth.get("kind") if truth else None, truth,
                                  source.get("reused", False), source.get("existing_tasks", ()))
            recipe = chosen_recipe if decided else pick_recipe(fitting, identity)
            if recipe and recipe.get("images", 1) > 1 and (not companions or job["stage"] == 1):
                # No paired image (or a caption stage): fall back to a single-image recipe.
                recipe = pick_recipe([r for r in fitting if r["images"] == 1], identity)
            if recipe:
                job["task_recipe"] = recipe
                if recipe.get("modality") == "text":
                    if recipe.get("text_source") == "truth":
                        job["source_text"] = truth_text(truth)
                    else:
                        job.pop("ground_truth", None)  # recipes_for offered a candidate without truth; keep it so
                        job["text_topic"] = TEXT_TOPICS[int(identity, 16) % len(TEXT_TOPICS)]
            if self.config.required_tool_adapters:
                job["offered_tools"] = sorted(self.config.required_tool_adapters)
            jobs.append(job)
        pending_jobs = []
        for job in jobs:
            prior = self.reuse_outcome(job, state["selection"])
            if prior:
                outcomes[job["id"]] = prior
            else:
                pending_jobs.append(job)
        jobs = pending_jobs
        summary = {"scope": "all selected pilot rows; no corpus-wide semantic verification claimed",
                   "rows_judged": len(state["audits"]), "decisions": dict(counts), "taxonomy": taxonomy,
                   "unreviewed_rows": sum(a.get("audit_completed") is False for a in state["audits"].values()),
                   "new_inputs_available": len(new_inputs), "approved_new_target": state["selection"]["approved_target"]}
        save(self.work / "audit.json", {"summary": summary, "rows": state["audits"]})
        save(self.work / "jobs.json", jobs)
        return {"audit_summary": summary, "jobs": jobs, "outcomes": outcomes}

    def reuse_outcome(self, job, selection):
        key = self.approvals.job_key(job, selection)
        value = self.approvals.get(key)
        if not value:
            return None
        result = value["result"]
        row = dict(result["row"])
        if job.get("image"):
            if digest(job["image"]) != job["image_sha256"]:
                raise Paused("runtime_error", "immutable_image_changed:" + job["image"])
            if not text_job(job):
                row["image"] = source_image(job)
        if job.get("extra_images"):
            for extra in job["extra_images"]:
                if digest(extra["image"]) != extra["image_sha256"]:
                    raise Paused("runtime_error", "immutable_image_changed:" + extra["image"])
            row["images"] = [job["image"], *[e["image"] for e in job["extra_images"]]]
        elif "images" in row:
            return None  # a two-image outcome cannot be reused for a single-image job
        check = self.label_checker([{"row": row, "stage": job["stage"], "require_think": job["require_think"]}])[0]
        try:
            validate_row_receipts(self.config.repo_root, row,
                [*self.config.tool_receipt_roots, *value["receipt_roots"]], receipt_image(job))
        except (ValueError, OSError, KeyError, TypeError):
            return None
        if not check["passed"]:
            return None
        reuse = {**self.approvals.reuse_info(key, value), "origin_job_id": result["job"]["id"]}
        self.journal.event("aggregate", "approval_reused", {"kind": "outcome", "job_id": job["id"], "key": key})
        return {**result, "job": job, "row": row, "label_check": check, "approval_reuse": reuse}

    def receipt_roots(self, result):
        return [str(self.work / "tool-executions"), *self.config.tool_receipt_roots,
            *result.get("approval_reuse", {}).get("receipt_roots", []),
            *result.get("independent_review", {}).get("approval_reuse", {}).get("receipt_roots", [])]

    def approval_summary(self):
        journal = getattr(self.journal, "parent", self.journal)
        counts = Counter()
        for (payload,) in journal.read_rows("SELECT payload FROM events WHERE kind='approval_reused'"):
            counts[json.loads(payload)["kind"]] += 1
        return {"registry": str(self.approvals.path), "reused_source_judgments": counts["source"],
                "reused_final_outcomes": counts["outcome"], "scope": "compatible final approvals; current local checks still required"}

    def draft(self, state, config: RunnableConfig):
        job = state["job"]
        revision = state.get("revision", -1) + 1
        feedback = writer_feedback(state.get("review", {}).get("reasons", job["feedback"]) + state.get("errors", []), job,
                                   state.get("draft"))
        data = {"operation": job["operation"], "stage": job["stage"],
                "task_context": self.worker_context(state, job["new"]),
                "host_source_evidence": self.source_evidence(job),
                "objective": state["selection"]["objective"] if job["new"] else original_objective(job),
                "require_think": job["require_think"], "sources": [model_source(r) for r in job["sources"]], "source_ids": job["source_ids"],
                "feedback": feedback, "previous_candidate": writer_copy(state.get("draft"))}
        data.update(synthesis_guidance(job, self.config.max_len, self.config.vision_tokens))
        data.update(writer_guidance(job))
        if job["new"] and self.config.required_tool_adapters:
            # Offered even when a recipe forbids calls: the student must learn when NOT to call.
            support = capabilities(self.config.repo_root,self.config.tool_services)
            data["available_tool_schemas"] = offered_schemas(self.config, support, job)
            zoom = ("" if text_job(job) else "zoom_in은 원본 기준 bbox 영역의 확대 이미지를 다음 차례에 실제로 보여 준다. 학생이 원본만으로 확실히 확인할 수 없는 작거나 먼 물체의 세부, 작은 글자·셀·축·범례가 있을 때만 호출하고, 대상과 판단에 필요한 주변 맥락(기준 물체, 질문에 필요한 행·열 제목, 범례)을 함께 담도록 bbox를 정하라. 확대 이미지에서 실제로 보이는 내용만 근거로 삼아라. ")
            data["tool_trace_instructions"] = "가용 도구의 실제 호출 인자를 tool_calls(id,name,arguments)로 작성하라. 도구 결과는 호스트가 실제 실행 결과로 교체한다. 최종 답변은 실제 결과와 일치해야 한다. " + DRAFT_TOOL_STOP + " 사용하지 않은 도구 실행을 주장하지 마라. " + zoom + TOOL_TURN_RULES
        data["output_encoding"] = "tool_calls의 arguments는 해당 함수 인자를 담은 JSON 객체 문자열로 작성한다. tools 정의는 출력하지 않고 호스트가 공급한다."
        images = job_images(job)
        try:
            policy = draft_effort(self.config.writer_effort_policy, job, revision, model_registry.of(self.config).pair("draft")[1])
            value, receipt = self.call("draft", [job["id"], revision], data, Draft, config, images, state["style"], policy)
            value["call_id"], value["thread_id"] = receipt["call_id"], receipt["thread_id"]
            if value.get("stage") == 2:
                value["caption"] = ""  # stage 2 rows are conversations only; a stray caption is not data
            # Tool definitions are host-owned; never the teacher's copy. Original rows keep only their own tools.
            source_tools = [t for r in job.get("sources", []) for t in r.get("row", {}).get("tools", []) if isinstance(t, dict)]
            value["tools"] = data.get("available_tool_schemas") or ([] if job["new"] else source_tools)
            errors = []
        except ValidationError as exc:
            value, errors = {}, ["invalid_draft_schema:" + str(exc)]
        except ItemCallFailure as exc:
            return self.candidate_failure(state, exc, revision)
        self.journal.artifact(f"draft:{job['id']}:{revision}", "candidate", value)
        return {"draft": value, "revision": revision, "errors": errors, "review": {}, "terminal_failure": False,
                "tool_round": 0, "tool_pending": False, "feedback": feedback, "tool_retries": 0, "rejected_call": None,
                "previous_final": final_turn((state.get("draft") or {}).get("conversations"))}

    def continue_draft(self, state, config: RunnableConfig):
        """After real tool results, the writer adds the next assistant turn: another call or the final answer.

        A synthesis job's writer returns only that turn (NextTurn) and sees this revision's feedback, the previous
        revision's final turn and a call the host refused: the continuation writes the answer the review judges, so
        feedback that only reached the first draft never reached the answer.
        """
        job, draft = state['job'], state['draft']
        if not job['new']:
            return self.continue_original(state, config)
        prefix = draft['conversations']
        left = tool_calls_left(job, draft.get('tool_receipts', []))
        # A tool with no call left is not offered: its call would only be refused.
        offered = [t for t in draft['tools'] if left.get(t.get("function", t).get("name"), left["calls"]) > 0]
        data = {"operation": job['operation'], "stage": job['stage'], "require_think": job['require_think'],
            "objective": state['selection']['objective'], "source_ids": job['source_ids'],
            "sources": [model_source(r) for r in job['sources']],
            **synthesis_guidance(job, self.config.max_len, self.config.vision_tokens), **writer_guidance(job),
            "fixed_conversations": prefix, "available_tool_schemas": offered,
            "tool_calls_left": left, "tool_calls_left_rule": TOOL_CALLS_LEFT_RULE,
            "output_encoding": "tool_calls.arguments는 JSON 객체 문자열이다.", "tool_turn_rules": TOOL_TURN_RULES,
            "instructions": CONTINUATION_INSTRUCTIONS}
        if state.get('feedback'):
            data.update(feedback=state['feedback'], feedback_rule=CONTINUATION_FEEDBACK_RULE)
            if state.get('previous_final'):
                data['previous_revision_final_turn'] = state['previous_final']
        if state.get('rejected_call'):
            data.update(rejected_call=state['rejected_call'], rejected_call_rule=REJECTED_CALL_RULE)
        images = job_images(job)
        # zoom_in 결과는 학생에게 확대 이미지로 다시 보이므로 작성자도 같은 이미지를 본다.
        images += observation_images(draft.get('tool_receipts', []))
        key = ['continue', job['id'], state['revision'], state['tool_round']]
        if state.get('tool_retries'):
            key.append('retry-' + str(state['tool_retries']))  # a new request, not a replay of the refused one
        try:
            value, receipt = self.call('draft', key, data, NextTurn, config, images, state['style'])
        except ItemCallFailure as exc:
            return self.candidate_failure(state, exc)
        except ValidationError:
            return {'errors': ['invalid_tool_continuation'], 'tool_pending': False, 'rejected_call': None}
        turn = {"speaker": "gpt", "value": value["value"], "think": value["think"], "tool_calls": value["tool_calls"],
                "name": None, "tool_call_id": None}
        candidate = {**draft, "conversations": prefix + [turn], "evidence": value["evidence"],
            "call_id": receipt['call_id'], "thread_id": receipt['thread_id'],
            "generation_threads": [*draft.get('generation_threads', [draft['thread_id']]), receipt['thread_id']]}
        return {'draft': candidate, 'tool_pending': bool(turn['tool_calls']), 'rejected_call': None}

    def continue_original(self, state, config: RunnableConfig):
        """A repair's continuation re-sends the whole Draft: it also restores the original's later turns."""
        job, draft = state['job'], state['draft']
        data = {"operation": job['operation'], "stage": job['stage'], "source_ids": job['source_ids'],
            "require_think": job['require_think'], "objective": state['selection']['objective'] if job['new'] else '원본 의미 보존',
            "sources": [model_source(r) for r in job['sources']],
            **synthesis_guidance(job, self.config.max_len, self.config.vision_tokens),
            "fixed_conversations": draft['conversations'], "available_tool_schemas": draft['tools'],
            "output_encoding": "tool_calls.arguments는 JSON 객체 문자열이다.", "tool_turn_rules": TOOL_TURN_RULES,
            "instructions": "fixed_conversations를 그대로 보존한 전체 Draft를 반환하라. 실제 tool 결과를 읽고 다음 호출 또는 최종 답변을 추가하라. 새로운 tool 결과를 작성하지 마라. 호출을 추가하면 그 assistant 턴에서 멈추고 결과를 기다려라. 최종 답변과 think는 학생에게 제공된 이미지와 실제 결과만 근거로 작성하라."}
        images = job_images(job)
        # zoom_in 결과는 학생에게 확대 이미지로 다시 보이므로 작성자도 같은 이미지를 본다.
        images += observation_images(draft.get('tool_receipts', []))
        try:
            value, receipt = self.call('draft', ['continue', job['id'], state['revision'], state['tool_round']],
                data, Draft, config, images, state['style'])
        except ItemCallFailure as exc:
            return self.candidate_failure(state, exc)
        except ValidationError:
            return {'errors': ['invalid_tool_continuation'], 'tool_pending': False}
        if value.get('stage') == 2:
            value['caption'] = ""  # as in draft(): stage 2 rows are conversations only
        prefix = draft['conversations']
        # The model re-sends the fixed turns with copying slips (see fixed_turn_key); the host's own copy of the
        # prefix is kept below, and the real tool results are what the reviewer sees.
        if value['stage'] != draft['stage'] or len(value['conversations']) < len(prefix) or any(
                fixed_turn_key(a) != fixed_turn_key(b) for a, b in zip(prefix, value['conversations'])):
            return {'errors': ['tool_continuation_changed_observations_or_invented_results'], 'tool_pending': False}
        # A synthesis continuation adds one assistant turn: the next call (run by the host before anything else is
        # written) or the final answer; anything after it (an invented result, a new question) is discarded. A repair
        # also restores the original's later turns (follow-up questions and answers) up to its next call.
        new_turns = value['conversations'][len(prefix):]
        if not new_turns or new_turns[0]['speaker'] != 'gpt':
            return {'errors': ['tool_continuation_without_new_turn'], 'tool_pending': False}
        added = []
        for turn in new_turns if not job['new'] else new_turns[:1]:
            if turn['speaker'] == 'tool':
                break  # a result the host did not run: it and everything written after it are discarded
            added.append(turn)
            if turn.get('tool_calls'):
                break  # the host runs this call; the next turn is written after its real result
        dropped = len(new_turns) - len(added)
        if dropped:
            self.journal.event('continue_draft', 'unobserved_turns_discarded', {'job_id': job['id'],
                'revision': state['revision'], 'tool_round': state['tool_round'], 'discarded_turns': dropped})
        value['conversations'] = prefix + added
        value.update(call_id=receipt['call_id'], thread_id=receipt['thread_id'],
            tool_receipts=draft['tool_receipts'], tools=draft['tools'],
            generation_threads=[*draft.get('generation_threads', [draft['thread_id']]), receipt['thread_id']])
        return {'draft': value, 'tool_pending': any(t.get('tool_calls') for t in value['conversations'][len(prefix):])}

    def execute_tools(self, state):
        draft = state["draft"]
        previous = draft.get('tool_receipts', [])
        if state["job"]["new"] and draft.get("conversations"):
            numbered, renamed = renumbered_calls(draft["conversations"], len(previous))
            if renamed:
                self.journal.event("execute_tools", "tool_call_ids_renumbered", {"job_id": state["job"]["id"],
                    "revision": state["revision"], "tool_round": state.get("tool_round", 0), "renamed": renamed})
                draft = {**draft, "conversations": numbered}
            max_area, position, refined, turns = load_tooling(self.config.repo_root).MAX_ZOOM_AREA, 0, [], []
            written = dict(draft.get("zoom_boxes_written") or {})
            for turn in draft["conversations"]:
                calls = []
                for call in turn.get("tool_calls") or []:
                    position += 1
                    args = call.get("arguments")
                    if position > len(previous) and call["name"] == "zoom_in" and isinstance(args, dict):
                        box = finer_zoom_box(args.get("bbox"), object_hash([state["job"]["id"], state["revision"], call["id"],
                                                                            "zoom-box"]), max_area)
                        if box is not args.get("bbox"):
                            refined.append({"call_id": call["id"], "written": args.get("bbox"), "run": box})
                            written[call["id"]] = args.get("bbox")  # quotable as written (zoom_box_values)
                            call = {**call, "arguments": {**args, "bbox": box}}
                    calls.append(call)
                turns.append({**turn, "tool_calls": calls} if turn.get("tool_calls") else turn)
            if refined:
                self.journal.event("execute_tools", "zoom_box_refined", {"job_id": state["job"]["id"],
                    "revision": state["revision"], "boxes": refined})
                draft = {**draft, "conversations": turns, "zoom_boxes_written": written}
        done = {r['request']['call_id'] for r in previous}
        calls = [c for t in draft.get("conversations", []) for c in t.get("tool_calls", []) if c['id'] not in done]
        if not calls:
            if any(t["speaker"] == "tool" and t.get("tool_call_id") not in done for t in draft.get("conversations", [])):
                # A result the host never ran, with no call to run instead: nothing real can replace it.
                return {'errors': [*state["errors"], 'tool_result_without_host_call'], 'tool_pending': False}
            return {'tool_pending': False}
        job = state["job"]
        support = capabilities(self.config.repo_root,self.config.tool_services)
        source_names = {t.get("function", t).get("name") for r in job.get("sources", [])
                        for t in r.get("row", {}).get("tools", []) if isinstance(t, dict)}
        allowed = ({t["function"]["name"]: t for t in offered_schemas(self.config, support, job)} if job["new"] else
                   {v["schema"]["function"]["name"]: v["schema"] for v in support.values()
                    if v["supported"] and v["schema"]["function"]["name"] in source_names})
        if job.get("task_recipe", {}).get("forbid_tools"):
            allowed = {}
        zooms = sum(1 for c in calls if c["name"] == "zoom_in") + sum(1 for r in previous if r["request"]["name"] == "zoom_in")
        searches = sum(1 for c in calls if c["name"] == "web_search") + sum(1 for r in previous if r["request"]["name"] == "web_search")
        violations = [reason for reason, bad in (
            ("too_many_tool_calls", len(calls) + len(previous) > MAX_TOOL_CALLS),
            ("zoom_in_over_image_budget", zooms > MAX_ROW_IMAGES - 1 - len(job.get("extra_images", []))),
            ("web_search_more_than_twice", searches > MAX_WEB_SEARCHES),
            ("duplicate_tool_call_ids", len({c["id"] for c in calls}) != len(calls)),
            ("recipe_forbids_tools" if job.get("task_recipe", {}).get("forbid_tools") else "tool_not_offered",
             any(c["name"] not in allowed for c in calls))) if bad]
        conversation = draft.get("conversations", [])
        if (violations and set(violations) <= set(BUDGET_REFUSALS) and job["new"] and len(calls) == 1
                and conversation and calls[0] in (conversation[-1].get("tool_calls") or [])
                and state.get("tool_retries", 0) < 1):
            # A call over the conversation's budget goes back to the writer once within this revision, like a call
            # that failed to run (below): it never ran, so it is not data, and the writer answers from the results
            # it has, instead of spending a revision on it.
            call = calls[0]
            error = "tool_call_outside_host_contract:" + ",".join(violations) + ": " + " ".join(BUDGET_REFUSALS[v] for v in violations)
            self.journal.event("execute_tools", "tool_call_returned_to_writer", {"job_id": job["id"],
                "revision": state["revision"], "call": call, "error": error})
            written = {k: v for k, v in (draft.get("zoom_boxes_written") or {}).items() if k != call["id"]}
            return {"draft": {**draft, "conversations": conversation[:-1], "tool_receipts": list(previous),
                              "zoom_boxes_written": written},
                    "tool_pending": True, "tool_retries": state.get("tool_retries", 0) + 1,
                    "rejected_call": {"call": call, "error": error}}
        if violations:
            return {"errors": [*state["errors"], "tool_call_outside_host_contract:" + ",".join(violations)]}
        if job.get("task_recipe", {}).get("min_turns", 1) > 1 and any(
                t.get("tool_calls") and any(u["speaker"] == "human" for u in conversation[k + 1:])
                for k, t in enumerate(conversation)):
            # A continuation keeps one turn after a real result, so a later question would be cut: hold before running.
            return {"errors": [*state["errors"], "tool_call_before_last_question"], "tool_pending": False}
        tools = load_tooling(self.config.repo_root)
        work = self.work / "tool-executions" / job["id"] / str(state["revision"])
        adapters=[key for key,value in support.items() if value["supported"] and value["schema"]["function"]["name"] in allowed]
        registered = [(job["image"], job["image_sha256"])] if job.get("image") and not text_job(job) else []
        registered += [(e["image"], e["image_sha256"]) for e in job.get("extra_images", [])]
        names = ["image" if k == 0 else f"image_{k + 1}" for k in range(len(registered))]
        context = make_context(self.config, work, images={n: p for n, (p, _) in zip(names, registered)},
            image_hashes={n: h for n, (_, h) in zip(names, registered)}, adapters=adapters)
        turns, receipts = [], list(previous)
        for turn in draft["conversations"]:
            if turn["speaker"] == "tool":
                if turn.get('tool_call_id') in done:
                    turns.append(turn)
                continue
            turns.append(turn)
            pending = [c for c in turn.get('tool_calls', []) if c['id'] not in done]
            for call in pending:
                if call["name"] == "web_search":
                    from .search_budget import remaining
                    budget = self.config.tavily_budget_path or str(Path.home() / ".local/state/klava-curation/tavily-credits.sqlite")
                    if remaining(budget, self.config.tavily_credit_limit) < 1:
                        # Decided locally before any request: no receipt, no remote effect, no run-wide pause.
                        return {"errors": [*state["errors"], "web_search_budget_exhausted"]}
                self.journal.event("execute_tools", "tool_intent", {"job_id": job["id"], "revision": state["revision"], "call": call})
                try:
                    receipt = tools.execute_tool(context, call["name"], call["arguments"], call["id"])
                except Paused:
                    raise
                except SearchBudgetExhausted:
                    # The ledger's cap was reached at reservation (another job took the last credit since the check
                    # above): nothing was sent, so like that check this holds only this job.
                    return {"errors": [*state["errors"], "web_search_budget_exhausted"]}
                except tools.ToolUnavailable as exc:
                    if self.config.failure_policy == "continue":
                        return self.candidate_failure(state, ItemCallFailure(None, "tool", "uncertain", type(exc).__name__))
                    raise Paused("runtime_error", "tool_execution_requires_preparation_or_reconciliation:" + str(exc)) from exc
                except Exception as exc:
                    # Local deterministic tools report argument errors back for revision instead of ending the job.
                    local = getattr(tools, "LOCAL_TOOLS", {"calculate", "zoom_in"})
                    if call["name"] not in local and self.config.failure_policy == "continue":
                        return self.candidate_failure(state, ItemCallFailure(None, "tool", "uncertain", type(exc).__name__))
                    detail = str(exc)[:200] if call["name"] in local else ""
                    if job["new"] and len(pending) == 1 and state.get("tool_retries", 0) < 1:
                        # A synthesis writer gets the refused call back within this revision, once: the turn that made
                        # it is dropped (it never ran, so it is not data) and the continuation writes it again.
                        self.journal.event("execute_tools", "tool_call_returned_to_writer", {"job_id": job["id"],
                            "revision": state["revision"], "call": call, "error": type(exc).__name__ + ":" + detail})
                        # The dropped call's widened box never ran, so it is no longer quotable (zoom_box_values).
                        written = {k: v for k, v in (draft.get("zoom_boxes_written") or {}).items() if k != call["id"]}
                        return {"draft": {**draft, "conversations": turns[:-1], "tool_receipts": receipts,
                                          "zoom_boxes_written": written},
                                "tool_pending": True, "tool_retries": state.get("tool_retries", 0) + 1,
                                "rejected_call": {"call": call, "error": type(exc).__name__ + ": " + detail}}
                    return {"errors": [*state["errors"], "tool_execution_failed:" + type(exc).__name__ + (":" + detail if detail else "")]}
                receipts.append(receipt)
                result = tools.observation_text(call["name"], call["id"], receipt["output"])
                turns.append({"speaker": "tool", "value": result, "think": "", "name": call["name"], "tool_call_id": call["id"], "tool_calls": []})
                self.journal.event("execute_tools", "tool_completed", {"job_id": job["id"],
                    "receipt_path": receipt["receipt_path"], "receipt_sha256": receipt["receipt_sha256"]})
            if pending:
                # Future calls/answer were written without observing this result.
                # They are discarded; the next model turn consumes the host prefix.
                break
        value = {**draft, "conversations": turns, "tools": list(allowed.values()), "tool_receipts": receipts}
        self.journal.artifact(f"executed-tools:{job['id']}:{state['revision']}:{state.get('tool_round', 0)}", "host_tool_observations", value)
        return {"draft": value, "tool_pending": True, "tool_round": state.get('tool_round', 0) + 1}

    def check(self, state):
        job, draft = state["job"], state["draft"]
        errors = list(state["errors"])
        if draft:
            if job["new"] and text_job(job) and not job.get("source_text") and not draft["source_ids"]:
                # A made-up text question uses no source: the writer leaves source_ids empty, and the job's candidate
                # (a slot, never shown) is its provenance.
                draft = {**draft, "source_ids": list(job["source_ids"][:1])}
                self.journal.event("check", "made_up_text_source_filled", {"job_id": job["id"], "revision": state["revision"]})
            if job["new"] and set(draft["source_ids"]) - set(job["source_ids"]):
                fixed = repaired_source_ids(draft["source_ids"], job["source_ids"])
                if fixed != draft["source_ids"]:
                    self.journal.event("check", "source_id_typo_repaired", {"job_id": job["id"], "revision": state["revision"],
                                                                            "cited": draft["source_ids"], "repaired": fixed})
                    draft = {**draft, "source_ids": fixed}
            if not draft["source_ids"] or not set(draft["source_ids"]) <= set(job["source_ids"]):
                errors.append("invalid_combination_provenance")
            if job["operation"] == "combine" and len(set(draft["source_ids"])) < 2:
                errors.append("combination_requires_multiple_verified_sources")
            if draft["stage"] != job["stage"]:
                errors.append("model_cannot_change_stage")
            if draft["stage"] == 1 and draft["conversations"]:
                errors.append("stage1_cannot_contain_conversations")
            if draft["stage"] == 2:
                if draft["caption"]:
                    errors.append("stage2_cannot_contain_caption")
                # Tool rows are trained per assistant turn, so a tool-call turn may carry its own think.
                if any(t["think"] and not t.get("tool_calls") for t in draft["conversations"][:-1]):
                    errors.append("think_only_on_final_assistant")
                # The image placeholder that opens or closes an original question is kept by a repair (the loader strips
                # every literal <image> and re-injects one at the front); any other reference to images by marker is an artifact.
                first_question = next((i for i, t in enumerate(draft["conversations"]) if t["speaker"] == "human"), None)
                if any(re.search(r"\[\s*이미지\s*#?\s*\d*\s*\]|<image>|^\s*Picture\s*\d+\s*:",
                                 (TRAILING_PLACEHOLDERS.sub("", LEADING_PLACEHOLDERS.sub("", t["value"]))
                                  if i == first_question and not job["new"] else t["value"])
                                 + t["think"], re.M)
                       for i, t in enumerate(draft["conversations"]) if t["speaker"] != "tool"):
                    errors.append("image_reference_artifact_in_text")
                # An original row keeps its boxes as they are (a recovery may only delete them, e.g. with a question-answer
                # pair it judged wrong) and its thinks cite only original boxes: the host converts their frame
                # (data.PADDED_BOX_SOURCES), and a model cannot place a box precisely, so a new or moved box is never approved.
                if not job["new"] and len(job.get("sources", [])) == 1 and not boxes_preserved(
                        draft["conversations"], (job["sources"][0].get("row") or {}).get("conversations")):
                    errors.append("bbox_changed_in_repair")
                # Reasoning follows the question it answers: Korean-led (English only where needed), English when
                # that question is English.
                english, mismatch = False, None
                for t in draft["conversations"]:
                    if t["speaker"] == "human":
                        english = english_question(t["value"])
                    elif t["speaker"] != "tool" and t["think"].strip() and not reasoning_led_by(t["think"], english):
                        mismatch = english
                        break
                if mismatch is not None:
                    errors.append("think_not_english: 질문이 영어인 턴의 think는 영어로 쓴다" if mismatch else
                                  "think_not_korean: think는 한국어 문장을 중심으로 쓰고, 이미지 속 영어 글자는 따옴표로 감싸 인용한다")
                # One thinking mode per conversation: with require_think every tool-call turn thinks too.
                if job["new"] and job["require_think"] and any(t.get("tool_calls") and not t["think"].strip()
                                                                for t in draft["conversations"]):
                    errors.append("tool_turn_think_missing")
                # The last answer thinks too. The loader check reports an empty one only as
                # last_think_not_fully_supervised, which writers did not act on.
                # A refused call left as the last turn (execute_tools) is no answer: tool_turn_think_missing covers it.
                answers = [t for t in draft["conversations"] if t["speaker"] == "gpt"]
                if job["new"] and job["require_think"] and answers and not answers[-1].get("tool_calls") \
                        and not answers[-1]["think"].strip():
                    errors.append("last_think_missing: 이 행은 마지막 assistant 답에도 그 답을 이끈 think를 쓴다")
                # A tool-call turn may think with or without visible text: the chat template renders the think of a
                # call turn whose text is empty too.
                calls =[c for t in draft["conversations"] for c in t.get("tool_calls", [])]
                if [c["id"] for c in calls] != [f"call_{k}" for k in range(1, len(calls) + 1)]:
                    if job["new"] and calls:
                        errors.append("tool_call_ids_must_be_call_1_call_2")
                recipe = job.get("task_recipe")
                if recipe:
                    used = {c["name"] for c in calls}
                    if recipe["forbid_tools"] and calls:
                        errors.append("recipe_forbids_tools")
                    if set(recipe["required_tools"]) - used:
                        errors.append("recipe_required_tool_missing:" + ",".join(sorted(set(recipe["required_tools"]) - used)))
                    need = recipe.get("min_calculate_values")
                    last = next((c for c in reversed(calls) if c["name"] == "calculate"), None)
                    if need and last:
                        # Only a calculation that ran (an arithmetic error is a completed receipt without a result).
                        output = next((r.get("output") for r in draft.get("tool_receipts", [])
                                       if r["request"]["call_id"] == last["id"]), None)
                        found = calculation_values(last["arguments"].get("expression", ""), job.get("ground_truth")) \
                            if isinstance(output, dict) and "result" in output else 0
                        if found < need:
                            errors.append(f"recipe_calculate_values_missing:{found}<{need}: 답의 근거인 마지막 calculate 호출이 "
                                          f"성공해야 하고, 그 식 하나에 이미지에서 읽은 값을 {need}개 이상 넣어 한 번에 계산한다"
                                          "(calculate는 + - * / % **와 괄호만 받고, 나누는 개수·100 같은 상수·반올림 자리는 값으로 세지 않는다)")
                    questions = [k for k, t in enumerate(draft["conversations"]) if t["speaker"] == "human"]
                    if len(questions) < recipe.get("min_turns", 1):
                        errors.append("recipe_turns_missing")
                    elif recipe.get("min_turns", 1) > 1 and any(t.get("tool_calls") for t in draft["conversations"][:questions[-1]]) \
                            and "tool_call_before_last_question" not in errors:  # execute_tools may have held it already
                        errors.append("tool_call_before_last_question")
                elif job["new"] and self.config.required_tool_adapters and not calls:
                    errors.append("required_tool_not_used")
                result_urls = [h.get("url") for r in draft.get("tool_receipts", []) if r["request"]["name"] == "web_search"
                               and isinstance(r.get("output"), dict) and isinstance(r["output"].get("results"), list)
                               for h in r["output"]["results"] if isinstance(h, dict)]
                truth = job.get("ground_truth")
                if job.get("source_text") and draft["conversations"]:
                    # A text-only job quotes its table verbatim: the student has no other source for its values.
                    first = next((t["value"] for t in draft["conversations"] if t["speaker"] == "human"), "")
                    if quoted_lines(job["source_text"]) not in quoted_lines(first):
                        errors.append("source_text_not_quoted: 첫 질문에 source_text를 글자와 줄바꿈 그대로 한 번 넣는다")
                quotes = count_text_quotes(truth, draft["conversations"], calls)
                if quotes:
                    errors.append("count_text_text_not_quoted: count_text의 text에는 " + quotes)
                # A made-up text question has no ground truth: once it calls a tool, its answer and thinks may cite only
                # the question's numbers and the tool results (no number check on the question it made up).
                made_up = text_job(job) and not truth and bool(calls)
                if (truth or made_up) and draft["conversations"]:
                    # Every number the teacher writes (question, thinks, answer, tool operands) must come from the
                    # ground truth; only tool results (calculate and the other pure host tools) are added to what may
                    # be cited.
                    results = [r["output"].get("result") for r in draft.get("tool_receipts", [])
                               if r["request"]["name"] == "calculate" and isinstance(r.get("output"), dict)]
                    results += pure_tool_values(draft.get("tool_receipts", []))
                    # Real search results may be cited, but only their titles/contents and only verbatim.
                    web = [" ".join(str(h.get(k, "")) for k in ("title", "content")) for r in draft.get("tool_receipts", [])
                           if r["request"]["name"] == "web_search" and isinstance(r.get("output"), dict)
                           and isinstance(r["output"].get("results"), list) for h in r["output"]["results"] if isinstance(h, dict)]
                    # Region coordinates (as given and as percentages) and unit constants are not data claims.
                    # The host's record of widened boxes (execute_tools); none recorded means none was widened.
                    regions = zoom_box_values(calls, draft.get("zoom_boxes_written") or {})
                    extra = [str(v) for v in regions] + [str(round(v * 100, 6)) for v in regions] + list(UNIT_CONSTANTS) + \
                        [str(v) for v in zoom_sizes(draft.get("tool_receipts", []))]
                    places = {"question": [t["value"] for t in draft["conversations"] if t["speaker"] == "human"],
                              "answer": [t["value"] for t in draft["conversations"] if t["speaker"] == "gpt"],
                              "think": [t["think"] for t in draft["conversations"] if t.get("think")],
                              "calculation": [expression_literals(c["arguments"].get("expression", ""))
                                              for c in calls if c["name"] == "calculate"]
                                             + [tool_operands(c) for c in calls if c["name"] in TOOL_OPERANDS]}
                    # Image labels ("Picture 2") are references, not data.
                    places = {k: [re.sub(r"Picture\s*\d+", " ", t) for t in v] for k, v in places.items()}
                    # So are the markers of a numbered list ("1." "2." "3." for three images).
                    places = {k: [without_list_markers(t) for t in v] if k != "calculation" else v
                              for k, v in places.items()}
                    # A cited real result URL is a reference, not data: its digits are not checked as numbers.
                    places = {k: [without_result_urls(t, result_urls) for t in v] if k in ("answer", "think") else v
                              for k, v in places.items()}
                    for place, texts in places.items():
                        if made_up and place == "question":
                            continue
                        allowed = [*(r for r in results if r), *extra] if place != "question" else list(extra)
                        # "11.9047…": the exact leading digits of a calculate result, marked as cut.
                        cited = [without_prefix_quotes(t, [r for r in results if r]) for t in texts] \
                            if place in ("answer", "think") else texts
                        loose = ungrounded_numbers(" ".join(cited), truth, allowed, exact=web if place != "question" else (),
                                                   question=" ".join(places["question"]) if place != "question" else "",
                                                   results=[r for r in results if r] if place != "question" else ())
                        if place == "question":  # small counts/months in questions ("상위 10개", "12개월")
                            loose = [n for n in loose if not (n.isdigit() and int(n) <= 31)]
                        if loose:
                            errors.append(f"number_not_in_ground_truth:{place}:" + ",".join(loose[:8]) + NUMBER_HINT)
                        # Scene text: phone numbers, times and dates must appear exactly as written on the image.
                        # A calculate expression ("1921-1868", "300/1000") is arithmetic, not a quote (its numbers are
                        # checked above); a think may quote it, the answer states scene text as written.
                        if place == "calculation" or not truth:
                            continue
                        arithmetic = [re.sub(r"\s", "", str(c["arguments"].get("expression", ""))) for c in calls
                                      if c["name"] == "calculate"] if place == "think" else []
                        runs = scene_text_mismatches(" ".join(texts), truth, [*allowed, *(places["question"] if place != "question" else [])],
                                                     arithmetic)
                        if runs:
                            errors.append(f"text_not_in_scene_text:{place}:" + ",".join(runs[:8]))
                # A cited search result URL must be the real one: the writer's copy of long results is not compared
                # (fixed_turn_key), and it has cited a URL cut short in that copy.
                cut = cited_url_mismatches(
                    " ".join(t["value"] + " " + t["think"] for t in draft["conversations"] if t["speaker"] == "gpt"),
                    result_urls, " ".join(t["value"] for t in draft["conversations"] if t["speaker"] == "human")) if result_urls else []
                if cut:
                    errors.append("cited_url_not_in_search_results:" + ",".join(cut[:3]))
                # A call the host refused before running it (contract violation, call before the last question) has
                # no receipt by design; the writer is told the refusal reason, not that a run went missing.
                refused = any(e == "tool_call_before_last_question" or e.startswith("tool_call_outside_host_contract:")
                              for e in state["errors"])
                if calls and not refused:
                    receipts = draft.get("tool_receipts", [])
                    if len(receipts) != len(calls):
                        errors.append("actual_tool_execution_receipt_missing")
                    else:
                        tools = load_tooling(self.config.repo_root)
                        for call, receipt in zip(calls, receipts, strict=True):
                            try:
                                saved = tools.verify_receipt(receipt, self.work / "tool-executions")
                                if saved["request"]["name"] != call["name"] or saved["request"]["arguments"] != call["arguments"] or saved["request"]["call_id"] != call["id"]:
                                    errors.append("tool_receipt_request_mismatch")
                            except (ValueError, OSError, KeyError):
                                errors.append("tool_receipt_invalid")
            row = canonical(draft, job)
            label = self.label_checker([{"row": row, "stage": job["stage"], "require_think": job["require_think"]}])[0]
            # A refused call stays in the draft as its last turn (execute_tools), which the loader then drops: the same
            # defect, counted once.
            refused_call = any(e.startswith("tool_call_outside_host_contract") for e in errors)
            think_missing = any(e.startswith("last_think_missing") for e in errors)
            errors.extend(e for e in label["errors"] if not (refused_call and e == "loader_drops_messages")
                          and not (think_missing and e == "last_think_not_fully_supervised"))
        else:
            label = {"passed": False, "errors": errors}
        self.journal.artifact(f"check:{job['id']}:{state['revision']}", "structural_label_check", label)
        return {"errors": errors, "label_check": label, **({"draft": draft} if draft is not state["draft"] else {})}

    def review(self, state, config: RunnableConfig):
        job, draft = state["job"], state["draft"]
        candidate = canonical(draft, job)
        # The verified observations below already carry all tool evidence.
        # Receipt paths/hashes remain in the durable candidate and provenance.
        candidate.pop('tool_receipts', None)
        data = {"candidate": candidate, "stage": job["stage"], "sources": [model_source(r) for r in job["sources"]],
                "task_context": self.worker_context(state, job["new"]),
                "host_source_evidence": self.source_evidence(job),
                "objective": state["selection"]["objective"] if job["new"] else original_objective(job, reviewer=True),
                "operation": job["operation"], "require_think": job["require_think"], **synthesis_guidance(job, self.config.max_len, self.config.vision_tokens)}
        if draft.get("tool_receipts"):
            data["actual_tool_observations"] = judged_observations(draft["tool_receipts"])
        # Deliberately omit generation rationale, previous judgments and thread.
        images = job_images(job)
        images += observation_images(draft.get("tool_receipts", []))
        try:
            value, receipt = self.call("review", [job["id"], state["revision"]], data, Review, config, images, state["style"])
        except ValidationError as exc:
            return {"review": {"decision": "revise", "reasons": ["invalid_review_schema:" + str(exc)]}}
        except ItemCallFailure as exc:
            return self.candidate_failure(state, exc)
        if receipt["thread_id"] in draft.get('generation_threads', [draft['thread_id']]):
            raise Paused("runtime_error", "review_is_not_independent")
        if value["decision"] == "approve" and not (value["grounded"] and value["objective_met"]):
            value["decision"] = "revise"
            value["reasons"].append("approval_requires_grounding_and_objective")
        value.update(call_id=receipt["call_id"], thread_id=receipt["thread_id"])
        self.journal.artifact(f"review:{job['id']}:{state['revision']}", "independent_review", value)
        return {"review": value}

    def finish_job(self, state):
        approved = not state["errors"] and state["review"].get("decision") == "approve"
        result = {"job": state["job"], "status": "approved" if approved else "held",
                  "revision": state["revision"], "draft": state["draft"], "label_check": state["label_check"],
                  "independent_review": state["review"], "reasons": state["errors"] + state["review"].get("reasons", [])}
        if state.get("failure"):
            result["failure"] = state["failure"]
        journal = getattr(self.journal, 'parent', self.journal)
        for field in ('draft', 'independent_review'):
            proof = result.get(field, {})
            origin = journal.receipt_work(proof.get('call_id'))
            if origin:
                result[field] = {**proof, 'receipt_work': origin}
        if approved:
            result.update(stage=state["job"]["stage"], row=canonical(state["draft"], state["job"]), taxonomy=state["review"]["taxonomy"])
        self.journal.artifact("outcome:" + state["job"]["id"], "outcome", result)
        return {"outcomes": {state["job"]["id"]: result}}

    def allocate(self, state):
        outcomes = list(state["outcomes"].values())
        approved, held, identities, families = [], [], set(), set()
        new_count = 0
        for result in sorted(outcomes, key=lambda r: r["job"]["id"]):
            job = result["job"]
            if result["status"] != "approved":
                held.append(result)
                continue
            reason = None
            if job.get("image"):
                sha = digest(job["image"])
                if sha != job["image_sha256"]:
                    raise Paused("runtime_error", "image_changed_before_allocation")
                # all_rows_v1 judges every row of an image separately; the global allocation removes identical rows.
                shared = self.config.representative_policy == "all_rows_v1" and not job["new"]
                if not shared and (sha in identities or job["family"] in families):
                    reason = "duplicate_image_or_known_derivative_family"
            if job["new"] and new_count >= state["selection"]["approved_target"]:
                reason = "approved_target_reached"
            if reason:
                held.append({**result, "status": "held", "reasons": [reason]})
                continue
            if job.get("image") and not (self.config.representative_policy == "all_rows_v1" and not job["new"]):
                identities.add(job["image_sha256"])
                families.add(job["family"])
            new_count += bool(job["new"])
            approved.append(result)
        journal = getattr(self.journal, "parent", self.journal)
        for result in approved:
            self.approvals.remember(result, state["audits"], state["selection"], journal.work, self.receipt_roots(result))
        return {"approved": approved, "held": held}

    def interpret(self, state, config: RunnableConfig):
        data = {"original_statistics": state["inventory"]["summary"], "audit": state["audit_summary"],
                "selection": state["selection"], "approved": [{"operation": r["job"]["operation"], "stage": r["stage"],
                   "taxonomy": r["taxonomy"], "tokens": r["label_check"].get("supervised_tokens")} for r in state["approved"]],
                "held": [{"operation": r["job"]["operation"], "reasons": r.get("reasons", [])} for r in state["held"]]}
        value, _ = self.call("interpret", "final-composition", data, Interpretation, config)
        return {"interpretation": value}

    def finalize(self, state):
        shortage = state["selection"]["approved_target"] - sum(r["job"]["new"] for r in state["approved"])
        quality_held = any(r.get("reasons") != ["approved_target_reached"] for r in state["held"])
        return {"status": "quality_hold" if shortage or quality_held else "completed"}

    def build_batches(self):
        audit = StateGraph(AuditState, output_schema=AuditOutput)
        audit.add_node("judge_originals", self.audit)
        audit.add_edge(START, "judge_originals")
        audit.add_edge("judge_originals", END)
        batch = StateGraph(BatchState, output_schema=BatchOutput)
        for name, fn in [("write_candidate", self.draft), ("check_candidate", self.check),
                         ("execute_tools", self.execute_tools),
                         ("continue_draft", self.continue_draft),
                         ("independent_review", self.review), ("finish_candidate", self.finish_job)]:
            batch.add_node(name, fn)
        batch.add_edge(START, "write_candidate")
        batch.add_conditional_edges("write_candidate", lambda s: "finish_candidate" if s.get("terminal_failure") else "execute_tools")
        batch.add_conditional_edges("execute_tools", lambda s: "finish_candidate" if s.get("terminal_failure") else
            "continue_draft" if s.get('tool_pending') and not s['errors'] else "check_candidate")
        batch.add_conditional_edges("continue_draft", lambda s: "finish_candidate" if s.get('terminal_failure') else
            "execute_tools" if s.get('tool_pending') and not s['errors'] else "check_candidate")
        batch.add_conditional_edges("check_candidate", lambda s: "independent_review" if not s["errors"] else (
            "write_candidate" if s["revision"] < self.config.max_revisions else "finish_candidate"))
        batch.add_conditional_edges("independent_review", lambda s: "write_candidate" if
            s["review"]["decision"] == "revise" and s["revision"] < self.config.max_revisions else "finish_candidate")
        batch.add_edge("finish_candidate", END)
        return audit.compile(), batch.compile()

    def build(self):
        audit, batch = self.build_batches()
        graph = StateGraph(State)
        for name in ("preflight", "inspect", "diagnose", "select", "prepare", "readiness_gate", "plan", "aggregate", "allocate", "interpret", "finalize"):
            graph.add_node(name, getattr(self, name))
        graph.add_node("audit_batch", audit)
        graph.add_node("curation_batch", batch)
        chain = [START, "preflight", "inspect", "diagnose", "select", "prepare", "readiness_gate"]
        for left, right in zip(chain, chain[1:]):
            graph.add_edge(left, right)
        graph.add_conditional_edges("plan", lambda s: [Send("audit_batch", {"job": j, "style": s["cache"]["style_enabled"], "task_context": s["readiness"]}) for j in s["audit_jobs"]] or "aggregate")
        graph.add_edge("audit_batch", "aggregate")
        graph.add_conditional_edges("aggregate", lambda s: [Send("curation_batch", {"job": j, "selection": s["selection"], "style": s["cache"]["style_enabled"], "revision": -1, "task_context": s["readiness"]}) for j in s["jobs"]] or "allocate")
        graph.add_edge("curation_batch", "allocate")
        graph.add_edge("allocate", "interpret")
        graph.add_edge("interpret", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile(checkpointer=self.saver)

    def run(self, resume=None, stop_after_plan=False):
        saved = self.graph.get_state(self.invoke_config)
        if self.journal.pending() and self.config.failure_policy == "stop":
            raise Paused("runtime_error", "ambiguous_external_call_requires_reconciliation")
        if saved.values and not saved.next:
            if resume is not None:
                raise ValueError("finished_run_requires_new_explicit_plan_for_new_objective")
            return self.report()
        if resume is not None:
            # Validate before consuming the interrupt, so malformed input leaves
            # the same pending prompt resumable.
            if saved.next == ("select",):
                Selection.model_validate(resume)
            elif saved.next == ("readiness_gate",):
                PreparationInput.model_validate(resume)
                if set(resume.get("answers", {})) - set(saved.values["readiness"]["missing_information"]):
                    raise ValueError("answer_only_requested_requirement_ids")
            else:
                raise ValueError("user_input_not_pending")
            value = Command(resume=resume)
        else:
            value = None if saved.values else {"audits": {}, "outcomes": {}}
        try:
            self.require_annotation_indexes()
            with tracing_context(enabled=False):
                self.graph.invoke(value, self.invoke_config, durability="sync",
                                  interrupt_after=["plan"] if stop_after_plan else None)
        except Exception as exc:
            status = exc.status if isinstance(exc, Paused) else "runtime_error"
            save(self.work / "runtime-status.json", {"status": status, "reason": str(exc)})
            self.report(status=status, error=str(exc))
            raise
        save(self.work / "runtime-status.json", {"status": "settled"})
        return self.report()

    def report(self, status=None, error=None):
        snapshot = self.graph.get_state(self.invoke_config)
        state = dict(snapshot.values)
        pending = [i.value for task in snapshot.tasks for i in task.interrupts]
        actual_status = status or ("awaiting_user" if pending else ("planned" if snapshot.next and state.get("plan") and not state.get("audits") else state.get("status", "not_started")))
        report = {"status": actual_status, "live_model_run": self.backend.live, "error": error,
                  "next_nodes": list(snapshot.next), "pending_input": pending,
                  "state": state, "usage": self.journal.usage(),
                  "criteria_version": CRITERIA_VERSION,
                  "approval_reuse": self.approval_summary(),
                  "failures": self.journal.failure_summary(),
                  "limitations": ["모델 검수는 사람이 확정한 정답이나 학습 성능 평가가 아닙니다.",
                      "전체 매니페스트 구조 집계와 실증 표본의 의미 검수 범위를 구분합니다.",
                      "평가 분리는 설정된 평가 매니페스트와 알려진 파생 계열 범위입니다."]}
        save(self.work / "report.json", report)
        lines = ["# KLaVA 데이터 큐레이션 실행", "", f"상태: `{actual_status}`. 실제 모델 실행: `{self.backend.live}`.", "",
                 f"모델 호출: {report['usage']['total_calls']}회. 모델 실행 합계: {report['usage']['model_seconds']:.1f}초.", ""]
        if error:
            lines += [f"중단 사유: {error}", ""]
        if state.get("diagnosis"):
            lines += ["## 구성 진단", "", state["diagnosis"]["summary"], ""]
        for i, r in enumerate(state.get("approved", []), 1):
            lines += [f"## 승인 예시 {i}: {r['job']['operation']}", "", f"이미지: `{r['job'].get('image')}`", "",
                      "원본:", "```json", json.dumps(r["job"]["sources"], ensure_ascii=False, indent=2), "```", "",
                      "학습본:", "```json", json.dumps(r["row"], ensure_ascii=False, indent=2), "```", "",
                      "독립 판정:", "```json", json.dumps(r["independent_review"], ensure_ascii=False, indent=2), "```", "",
                      f"학습 대상 토큰: {r['label_check'].get('supervised_tokens')}, 마지막 추론 라벨: {r['label_check'].get('last_think_supervised')}", ""]
        if state.get("interpretation"):
            lines += ["## 최종 구성 해석", "", state["interpretation"]["summary"], ""]
        lines += ["## 범위와 한계", "", *["- " + s for s in report["limitations"]]]
        (self.work / "report.md").write_text("\n".join(lines) + "\n")
        return report

    def export(self, destination):
        snapshot = self.graph.get_state(self.invoke_config)
        state = snapshot.values
        if snapshot.next or state.get("status") not in ("completed", "quality_hold"):
            raise ValueError("only_finished_approved_results_can_be_exported")
        if not self.backend.live:
            raise ValueError("test_doubles_cannot_export_training_data")
        dest = Path(destination).resolve()
        if dest.is_relative_to(Path(self.config.data_root).resolve()) or dest.is_relative_to(Path(self.config.repo_root).resolve()):
            raise ValueError("export_must_be_separate_from_originals_and_repository")
        approved = state["approved"]
        # Recheck original manifests, images and labels at the export boundary.
        for m in state["inventory"]["summary"]["manifests"]:
            if digest(m["path"]) != m["sha256"]:
                raise ValueError("original_manifest_changed_before_export")
        checks = self.label_checker([{"row": r["row"], "stage": r["stage"],
                                     "require_think": r["job"].get("require_think", False)} for r in approved])
        seen, families, provenance = set(), set(), []
        outputs = {1: [], 2: []}
        for r, check in zip(approved, checks, strict=True):
            if not check["passed"]:
                raise ValueError("export_label_check_failed")
            job = r["job"]
            if job.get("image"):
                sha = digest(job["image"])
                if sha != job["image_sha256"] or sha in seen or job["family"] in families:
                    raise ValueError("export_image_changed_or_duplicate")
                seen.add(sha)
                families.add(job["family"])
            if job["operation"] != "unchanged" and r["independent_review"].get("decision") != "approve":
                raise ValueError("independent_approval_missing")
            validate_row_receipts(self.config.repo_root, r["row"],
                self.receipt_roots(r), receipt_image(job))
            from .full import relocate_observations
            outputs[r["stage"]].append(encode(relocate_observations(r["row"], dest / "observations", dest / "observations")))
            provenance.append({**r, "export_row_sha256": object_hash(r["row"]), "final_label_check": check})
        dest.mkdir(parents=True, exist_ok=True)
        for stage, lines in outputs.items():
            path = dest / f"stage{stage}.jsonl"
            content = "\n".join(lines) + ("\n" if lines else "")
            if path.exists() and path.read_text() != content:
                raise ValueError("refusing_to_overwrite_different_export")
            path.write_text(content)
        save(dest / "provenance.json", {"records": provenance, "selection": state["selection"],
             "usage": self.journal.usage(), "stage_sha256": {str(s): digest(dest / f"stage{s}.jsonl") for s in outputs}})
        return {"destination": str(dest), "stage1_rows": len(outputs[1]), "stage2_rows": len(outputs[2])}

    def close(self):
        if self.label_worker is not None:
            self.label_worker.close()
        if self.owns_journal and hasattr(self.backend, 'close'):
            self.backend.close()
        self.approvals.close()
        self.graph_db.close()
        if self.owns_journal:
            self.journal.close()
