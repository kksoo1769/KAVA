"""Host ground truth for AI-Hub chart/table/scene-text OCR and COCO / Visual Genome / GQA photos (read-only, no model calls).

Teacher and reviewer receive it as answer-checking evidence; the student sees only
the image and actual tool observations. Unknown sources return None.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sqlite3

TABLE_DATASET = "032.표_이미지-텍스트_쌍_데이터"
CHART_DATASET = "031.차트_이미지-텍스트_쌍_데이터"
OCR_DATASET = "033.다중_언어_OCR_데이터"
# Words the annotators could not read are labelled "xxx" (also "x", "xxxxx", "***"); they are not ground truth.
UNREADABLE = re.compile(r"x+|\*+")  # lowercase only: "X" and "XX" are real letters on signs
MAX_OCR_WORDS = 300


def exif_rotated(image):
    """True when the file carries an EXIF orientation other than upright.

    The student loader and zoom_in read raw pixels, while viewers (and the teacher) may apply the
    orientation; such photos would show the teacher a different frame than the student.
    """
    from PIL import Image
    try:
        with Image.open(image) as opened:
            return opened.getexif().get(0x0112, 1) not in (0, 1)
    except Exception:  # unreadable or a decompression bomb: never a candidate
        return True
SOURCE, LABEL = "01.원천데이터", "02.라벨링데이터"


class _Table(HTMLParser):
    """<td rowspan colspan> grid; merged cells repeat their text in every covered slot."""

    def __init__(self):
        super().__init__()
        self.rows, self.cell, self.spans = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th") and self.rows:
            values = dict(attrs)
            self.cell = []
            self.spans = (int(values.get("rowspan") or 1), int(values.get("colspan") or 1))

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.rows[-1].append((" ".join("".join(self.cell).split()), *self.spans))
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def table_grid(html):
    parser = _Table()
    parser.feed(html)
    grid, pending = [], {}
    for raw in parser.rows:
        row, col = [], 0
        cells = iter(raw)
        while True:
            while col in pending:
                text, left = pending[col]
                row.append(text)
                if left > 1:
                    pending[col] = (text, left - 1)
                else:
                    del pending[col]
                col += 1
            cell = next(cells, None)
            if cell is None:
                break
            text, rowspan, colspan = cell
            for _ in range(colspan):
                row.append(text)
                if rowspan > 1:
                    pending[col] = (text, rowspan - 1)
                col += 1
        grid.append(row)
    return grid


def _paths(image):
    path = Path(image)
    parts = path.parts
    if SOURCE not in parts:
        return None, None, None
    i = parts.index(SOURCE)
    folder = parts[i + 1] if len(parts) > i + 1 else ""
    if not folder.startswith(("TS_", "VS_")):
        return None, None, None
    # 차트는 이미지가 *_이미지_* 폴더, 라벨이 같은 유형의 *_텍스트_* 폴더에 있다.
    kind = folder[3:].replace("이미지_", "텍스트_", 1) if CHART_DATASET in parts else folder[3:]
    label_folder = ("TL_" if folder.startswith("TS_") else "VL_") + kind
    return path, Path(*parts[:i], LABEL, label_folder), parts


@lru_cache(maxsize=8192)
def _annotation_cached(image, index_dir=None):
    return _annotation(image, index_dir)


def annotation_for(image, index_dir=None):
    """Ground truth for a known AI-Hub chart/table/OCR or COCO/VG/GQA image, else None (cached per path; callers get a
    copy). index_dir is Config.annotation_index_dir, where the photo indexes live (None: under the home directory)."""
    value = _annotation_cached(str(image), str(index_dir) if index_dir else None)
    return json.loads(json.dumps(value)) if value is not None else None


def photo_index_problems(config):
    """Refusal reasons ('annotation_index_missing:<path>') when the run needs photo ground truth (a photo recipe, or
    reused training images, which need ground truth to be candidates at all) from a photo source it scans, and that
    source's index is missing, unreadable or empty: lookups would return None and the photos would silently drop out.

    A source counts when a candidate root names it or holds it as a direct child folder (no roots: the data root)."""
    from .coco_index import index_path as coco_index
    from .data import PHOTO_TRUTH_FILTERS
    from .scene_index import index_path as scene_index
    selection = config.full_selection or config.selection
    reused = bool(config.full_selection and config.full_selection.reuse_trained_images)
    if not reused and not any("photo_objects" in r.kinds or r.truth_filter in PHOTO_TRUTH_FILTERS
                              for r in config.synthesis_recipes):
        return []
    roots = (selection.source_roots if selection else None) or [config.data_root]
    problems = []
    for names, path in ((("coco",), coco_index(config.annotation_index_dir)),
                        (("vg", "gqa", "visual_genome"), scene_index(config.annotation_index_dir))):
        if not any(re.search(r"/(" + "|".join(names) + r")(/|$)", root) or any((Path(root) / n).is_dir() for n in names)
                   for root in roots):
            continue
        try:
            db = sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True)
            try:
                found = db.execute("SELECT 1 FROM images LIMIT 1").fetchone()
            finally:
                db.close()
        except sqlite3.Error:
            found = None
        if not found:
            problems.append(f"annotation_index_missing:{path}")
    return problems


def _annotation(image, index_dir=None):
    photo = _coco(Path(image), index_dir) or _scene(Path(image), index_dir)
    if photo is not None:
        return photo
    path, label_dir, parts = _paths(image)
    if path is None:
        return None
    if TABLE_DATASET in parts:
        html, label = path.with_suffix(".html"), label_dir / (path.stem + ".json")
        if not html.is_file() or not label.is_file():
            return None
        try:
            meta = json.loads(label.read_text())
        except (OSError, ValueError):
            return None
        if meta.get("file_name") != path.name:
            return None
        table = {k.split(".", 1)[1]: v for k, v in meta.get("table_meta", {}).items()}
        text = {k.split(".", 1)[1]: v for k, v in meta.get("table_data", {}).items()}
        return {"dataset": "aihub_71709_table", "kind": "table", "title": table.get("table_title", "").strip(),
                "unit": table.get("table_unit", ""), "publisher": table.get("publisher", ""),
                "year": table.get("publish_year", ""), "cells": table_grid(html.read_text(encoding="utf-8")),
                "explanation": text.get("text_explanation", ""), "summary": text.get("text_summary", "")}
    if OCR_DATASET in parts:
        return _ocr(path, label_dir / (path.stem + ".json"))
    if CHART_DATASET in parts:
        match = re.match(r"C_Source_(\d+)_(.*)$", path.stem)
        if not match:
            return None
        label = label_dir / f"C_Label_{match.group(1)}_{match.group(2)}.json"
        if not label.is_file():
            return None
        try:
            meta = json.loads(label.read_text())
        except (OSError, ValueError):
            return None
        if (meta.get("image") or [{}])[0].get("filename") != path.name:
            return None
        notes = (meta.get("annotations") or [{}])[0]
        info = meta.get("metadata", {})
        return {"dataset": "aihub_71706_chart", "kind": "chart",
                "chart_type": " / ".join(x for x in (info.get("chart_main"), info.get("chart_sub")) if x),
                "title": notes.get("title", ""), "legend": notes.get("legend", []), "unit": notes.get("unit", ""),
                "axis_title": notes.get("axis_title", {}), "axis_label": notes.get("axis_label", {}),
                "series_values": notes.get("data_label", []),
                "values_printed_on_chart": bool(notes.get("is_datalabel")),
                "description": meta.get("description", ""), "summary": meta.get("summary", [])}
    return None


def _ocr(path, label):
    """Word-level scene text (AI-Hub 71730): text, language and a normalized [x1,y1,x2,y2] box per word.

    Words are grouped into lines in reading order so the teacher can quote whole phrases and aim zoom_in.
    """
    if not label.is_file():
        return None
    try:
        meta = json.loads(label.read_text(encoding="utf-8-sig"))
        info = meta["Images"]
        width, height = float(info["width"]), float(info["height"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    name = Path(str(info.get("file_name") or ""))
    # Labels sometimes differ only in the extension's case (".JPG" for ".jpg").
    if name.stem != path.stem or name.suffix.lower() != path.suffix.lower() or width <= 0 or height <= 0:
        return None
    # Some labels were drawn on the EXIF-rotated photo: their boxes do not match the pixels the student
    # and zoom_in see. Only upright files whose size equals the label size are ground truth.
    from PIL import Image
    try:
        with Image.open(path) as opened:
            if opened.getexif().get(0x0112, 1) not in (0, 1) or opened.size != (int(width), int(height)):
                return None
    except Exception:  # unreadable or a decompression bomb
        return None
    words, unreadable = [], 0
    for item in meta.get("Annotation") or []:
        text = " ".join(str(item.get("text") or "").split())
        points = item.get("polygon_points") or []
        try:
            xs, ys = [float(x) for x, _ in points], [float(y) for _, y in points]
        except (TypeError, ValueError):
            continue
        if not text or not xs:
            continue
        if UNREADABLE.fullmatch(text):
            unreadable += 1
            continue
        box = [max(0.0, min(1.0, v)) for v in (min(xs) / width, min(ys) / height, max(xs) / width, max(ys) / height)]
        words.append({"text": text, "lang": item.get("text_language", ""), "bbox": [round(v, 3) for v in box]})
    if not words:
        return None
    # Reading order: a word joins a line when the vertical centres are within half the smaller height
    # (the line keeps its first word's band, so stacked titles and subtitles stay apart).
    lines = []
    for word in sorted(words, key=lambda w: ((w["bbox"][1] + w["bbox"][3]) / 2, w["bbox"][0])):
        centre = (word["bbox"][1] + word["bbox"][3]) / 2
        # Not `height`: that name holds the image height that image_size reports below.
        band = word["bbox"][3] - word["bbox"][1]
        line = next((l for l in reversed(lines[-3:]) if abs(l["centre"] - centre) <= min(l["height"], band) / 2), None)
        if line:
            line["words"].append(word)
        else:
            lines.append({"centre": centre, "height": band, "words": [word]})
    text_lines = []
    for line in lines:
        ordered = sorted(line["words"], key=lambda w: w["bbox"][0])
        text_lines.append({"text": " ".join(w["text"] for w in ordered), "bbox": [
            min(w["bbox"][0] for w in ordered), min(w["bbox"][1] for w in ordered),
            max(w["bbox"][2] for w in ordered), max(w["bbox"][3] for w in ordered)]})
    folder = path.parent.name  # TS_OCR_KE_CT: language pair and capture type
    return {"dataset": "aihub_71730_ocr", "kind": "scene_text", "category": folder[3:],
            "image_size": [int(width), int(height)], "lines": text_lines[:MAX_OCR_WORDS],
            "words": words[:MAX_OCR_WORDS], "truncated": len(words) > MAX_OCR_WORDS,
            "unreadable_words": unreadable}


MAX_COCO_OBJECTS = 60


def _upright_size(path):
    """(width, height) of an upright image file, or None when it is rotated by EXIF or unreadable."""
    from PIL import Image
    try:
        with Image.open(path) as opened:
            return None if opened.getexif().get(0x0112, 1) not in (0, 1) else opened.size
    except Exception:  # unreadable or a decompression bomb
        return None


def _coco(path, index_dir=None):
    """COCO 2017 train/val objects (category + normalized box) and English captions from the compact index."""
    from .coco_index import SPLITS, index_path, lookup
    if path.parent.name not in SPLITS or path.parent.parent.name != "coco":
        return None
    value = lookup(path.parent.name, path.name, index_path(index_dir))
    if value is None or _upright_size(path) != (value["width"], value["height"]):
        return None
    counts, crowd = {}, set()
    for item in value["objects"]:
        if item["crowd"]:
            crowd.add(item["category"])
        else:
            counts[item["category"]] = counts.get(item["category"], 0) + 1
    return {"dataset": "coco_2017", "kind": "photo_objects", "image_size": [value["width"], value["height"]],
            "objects": [{"category": o["category"], "bbox": o["bbox"]} for o in value["objects"][:MAX_COCO_OBJECTS]],
            "object_counts": counts, "crowd_categories": sorted(crowd),
            "truncated": len(value["objects"]) > MAX_COCO_OBJECTS, "captions": value["captions"]}


def _scene(path, index_dir=None):
    """Visual Genome objects/attributes/region phrases or GQA scene graphs (objects, attributes, relations).

    Both mark the same object with several boxes, so they carry no object counts.
    """
    from .scene_index import index_path, lookup
    if path.parent.parent.name == "visual_genome" and path.parent.name in ("VG_100K", "VG_100K_2"):
        source, key, dataset = "vg", f"{path.parent.name}/{path.name}", "visual_genome"
    elif path.parent.parent.name == "gqa" and path.parent.name == "images":
        source, key, dataset = "gqa", f"images/{path.name}", "gqa"
    else:
        return None
    value = lookup(source, key, index_path(index_dir))
    if value is None or _upright_size(path) != (value["width"], value["height"]):
        return None
    truth = {"dataset": dataset, "kind": "photo_objects", "image_size": [value["width"], value["height"]],
             "objects": value["objects"], "object_names": sorted({o["name"] for o in value["objects"]})}
    if source == "vg":
        truth["regions"] = value["regions"]
    else:
        truth.update({k: value[k] for k in ("location", "weather") if value.get(k)})
    return truth


def grid_cell(bbox):
    """The 3x3 cell of a normalized box's centre, as '위-왼쪽' ... '아래-오른쪽'."""
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    pick = lambda v, names: names[min(2, int(v * 3))]
    return pick(cy, ("위", "가운데", "아래")) + "-" + pick(cx, ("왼쪽", "가운데", "오른쪽"))


def with_grid_cells(truth):
    """A copy of the ground truth (or of each image's, in order) whose located objects and text lines carry their cell."""
    if isinstance(truth, list):
        return [with_grid_cells(t) for t in truth]
    if not isinstance(truth, dict):
        return truth
    value = dict(truth)
    for key in ("objects", "lines"):
        if isinstance(value.get(key), list):
            value[key] = [{**i, "cell": grid_cell(i["bbox"])} if isinstance(i, dict) and isinstance(i.get("bbox"), list)
                          and len(i["bbox"]) == 4 else i for i in value[key]]
    return value


# Coordinates, pixel sizes and bookkeeping counts are not readable values: they never make a number "grounded".
GEOMETRY_KEYS = {"bbox", "image_size", "unreadable_words", "truncated", "dataset"}


def _without_geometry(value):
    if isinstance(value, dict):
        return {k: _without_geometry(v) for k, v in value.items() if k not in GEOMETRY_KEYS}
    if isinstance(value, list):
        return [_without_geometry(v) for v in value]
    return value


# 천 단위 쉼표는 3자리 묶음일 때만 인정한다("1,2위"는 1과 2). 한글이 바로 붙은 수도 잡는다.
NUMBER = re.compile(r"(?<![0-9.,])[-+\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
# Two or more dots: a date, a phone or code number, or a label such as "가나1.2.3단지". NUMBER alone read
# "2031.11.05" as 2031.11 and dropped 05, so "2031년 11월 5일" in an answer was flagged against such a ground truth.
DOTTED = re.compile(r"(?<![0-9.,])\d+(?:\.\d+){2,}(?![0-9])")


def numbers(text):
    """Normalized absolute numeric literals (separators removed, trailing zeros trimmed).

    Signs are dropped: "감소 3.5"와 "-3.5"는 같은 값을 말한다. A dotted sequence ("2031.11.05", "1.2.3") gives its
    integer parts, as the same date or label written another way ("2031년 11월 5일", "1·2·3") does.
    """
    found = {part.lstrip("0") or "0" for raw in DOTTED.findall(text or "") for part in raw.split(".")}
    return found | _literals(DOTTED.sub(" ", text or ""))


def _literals(text):
    found = set()
    for raw in NUMBER.findall(text or ""):
        value = raw.replace(",", "").lstrip("+-\u2212")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        found.add(value.lstrip("0") or "0" if "." not in value else value)
    return found


# A written date ("2024.10.26", "2024-10-26", "2024/10/26", "2024년 10월 26일"): numbers() reads "2024.10" as one
# decimal, so its year, month and day are added as values of their own (a restated date names them).
WRITTEN_DATE = re.compile(r"(?<![\d.])((?:19|20)\d{2})\s*(?:[.\-/]|년)\s*(0?[1-9]|1[0-2])\s*(?:[.\-/]|월)\s*(0?[1-9]|[12]\d|3[01])(?![\d])")


def date_parts(text):
    return {part.lstrip("0") for match in WRITTEN_DATE.findall(text or "") for part in match}


def truth_numbers(annotation):
    """The ground truth's numbers, normalized as numbers() does (coordinates and bookkeeping counts left out), plus
    the year, month and day of every written date."""
    text = json.dumps(_without_geometry(annotation), ensure_ascii=False)
    # A dotted run in the truth is also read as plain numbers, as before DOTTED: merged table cells ("8.021.34" for
    # 8.02 and 1.34) keep 8.021, which a correctly read 8.02 rounds to.
    return numbers(text) | _literals(text) | date_parts(text)


# A Korean unit word multiplies the number before it ("3천 만원" is 3000 만원, "150만원" is 1500000원). numbers() reads
# only the 3, so a calculation that spelled the value out ("500/3000") would be flagged.
# Not a unit: "5만큼" (as much as 5), "제3조" (article 3), "3천안" (a city).
KOREAN_UNIT = re.compile(r"(?<![0-9.,제])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s?(천(?!안)|만(?!큼)|억|조)")
UNIT_EXPONENTS = {"천": 3, "만": 4, "억": 8, "조": 12}


def unit_numbers(text):
    """The values that "N천·만·억·조" in the text stand for, normalized as numbers() does."""
    from decimal import Decimal
    found = set()
    for whole, fraction, unit in KOREAN_UNIT.findall(text or ""):
        value = Decimal(whole.replace(",", "") + fraction).scaleb(UNIT_EXPONENTS[unit])
        found |= numbers(format(value.normalize(), "f"))
    return found


# "11.9047…" cites a calculate result by its leading digits and says so. Read as a number it passed only when the next
# digit happened to round down, so it is checked as a leading part instead.
ELLIPSIS_NUMBER = re.compile(NUMBER.pattern + r"(?=\s?(?:…|\.\.\.|⋯))")


def without_prefix_quotes(text, results):
    """The text without the numbers that an ellipsis follows and that are exact leading digits of a result, cut after
    at least one decimal place."""
    from decimal import ROUND_DOWN, Decimal, InvalidOperation, localcontext

    def leading_part(raw):
        try:
            with localcontext() as ctx:
                ctx.prec = 200
                claimed = Decimal(raw.replace(",", "").lstrip("+-−"))
                exponent = claimed.as_tuple().exponent
                if exponent >= 0:  # "11…" for 11.9 hides the digit that matters: at least one decimal place
                    return False
                unit = Decimal(1).scaleb(exponent)
                for result in results:
                    try:  # one unreadable result (NaN, too many digits) must not end the comparison
                        value = abs(Decimal(str(result)))
                        if value != claimed and value.quantize(unit, ROUND_DOWN) == claimed:
                            return True
                    except InvalidOperation:
                        continue
        except InvalidOperation:
            pass
        return False
    return ELLIPSIS_NUMBER.sub(lambda m: " " if leading_part(m.group(0)) else m.group(0), text or "")


def expression_literals(expression):
    """The number literals of a calculate expression, read as calculate parses it when it calls a function.

    calculate takes no function, but a failed call stays in the dialogue and is checked: in "max(313+129,242+92)" the
    commas separate arguments, while numbers() read "129,242" as one thousands-grouped number. Without a call ("4,400 -
    3,300") or unparsable, the text is returned as written: there a comma is the thousands comma the writer meant.
    """
    import ast
    expression = str(expression).replace("^", "**")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError):
        return expression
    nodes = list(ast.walk(tree))
    # Any other constant ('float("999999")') is read as written, so a number inside it is still checked.
    if not any(isinstance(node, ast.Call) for node in nodes) or any(
            isinstance(node, ast.Constant) and type(node.value) not in (int, float) for node in nodes):
        return expression
    return " ".join(ast.get_source_segment(expression, node) or "" for node in nodes
                    if isinstance(node, ast.Constant))


def _rounds_to(claimed, truth_values):
    """claimed가 정답 값 중 하나를 그 자릿수로 반올림한 값이면 허용한다(83.6 -> 84)."""
    from decimal import Decimal, InvalidOperation
    try:
        value = Decimal(claimed)
    except InvalidOperation:
        return False
    places = -value.as_tuple().exponent if value.as_tuple().exponent < 0 else 0
    half = Decimal(1).scaleb(-places) / 2
    for truth in truth_values:
        try:
            if abs(Decimal(truth) - value) <= half:
                return True
        except InvalidOperation:
            continue
    return False


def ungrounded_numbers(answer, annotation, observations=(), question="", exact=(), results=()):
    """Numbers in the text that are neither in the ground truth, cited results nor the question.

    `exact` texts (e.g. web search titles/contents) allow their numbers only verbatim, never by rounding.
    `results` (tool results, also among `observations`) may be rounded even on scene text and photos, whose own values
    are never rounded.
    """
    exact_numbers = set()
    for text in exact:
        exact_numbers |= numbers(text)
    allowed = truth_numbers(annotation) | numbers(question)
    allowed |= unit_numbers(json.dumps(_without_geometry(annotation), ensure_ascii=False)) | unit_numbers(question)
    for observation in observations:
        allowed |= numbers(observation if isinstance(observation, str) else json.dumps(observation, ensure_ascii=False))
    # Small ordinals/counts ("2개", "1위") are routine and not data claims, except on scene text and photos where a
    # single digit is often the fact itself ("5번 출구", "사람 2명"). Those are also never rounded.
    scene = any((t or {}).get("kind") in ("scene_text", "photo_objects")
                for t in (annotation if isinstance(annotation, list) else [annotation]))
    computed = set()
    for result in results:
        computed |= numbers(str(result))
    return sorted(n for n in numbers(answer) - allowed - exact_numbers
                  if (scene or not re.fullmatch(r"\d", n)) and (scene or not _rounds_to(n, allowed))
                  and not _rounds_to(n, computed))


DIGIT_RUN = re.compile(r"\d(?:[\d.,:/\-]*\d)?")


CITED_URL = re.compile(r"https?://[^\s<>\"'()\[\]{}「」『』（）,，。、]+")
URL_WITH_PATH = re.compile(r"https?://[^/?#]+[/?#].")
URL_CHARACTER = re.compile(r"[A-Za-z0-9/?&=#%._~+:-]")


def _url_form(url):
    from urllib.parse import unquote
    return unquote(url.rstrip(".,;:!?…·*`~")).rstrip("/")


def cited_url_mismatches(text, result_urls, allowed_text=""):
    """URLs cited cut short: the beginning of a real search result URL (past its domain) but not the whole of it. The
    writer re-sends long results imperfectly and has cited a URL cut in its copy. A real URL, a domain alone, a URL the
    question gave, and text written right after a real URL (a Korean particle) are fine; percent-encoding and a
    trailing slash or full stop do not count."""
    real = {_url_form(m).lower() for u in result_urls if isinstance(u, str) for m in CITED_URL.findall(u)}
    given = {_url_form(m).lower() for m in CITED_URL.findall(allowed_text or "")}
    def cut(key):
        return key not in real and key not in given and URL_WITH_PATH.match(key) and any(u.startswith(key) for u in real)

    wrong = []
    for match in CITED_URL.findall(text or ""):
        cited = _url_form(match)
        key = cited.lower()
        if key in real or key in given:
            continue
        if cut(key):
            wrong.append(cited)
        elif not any(key.startswith(u) and not URL_CHARACTER.match(key[len(u):]) for u in real):
            end = len(key)
            while end and ord(key[end - 1]) > 127:
                end -= 1
            # cut, then a particle written right after it; a whole non-ASCII segment (".../w/부산") is another page
            if 0 < end < len(key) and key[end - 1] != "/" and cut(_url_form(key[:end])):
                wrong.append(cited)
    return wrong


def without_result_urls(text, result_urls):
    """The text with every cited real search result URL (also with a particle written right after it) blanked: the
    digits of a correctly cited URL ("article.html?no=123456", "%EC%9E%90") are not numeric claims. A cut or unknown URL
    is left in place, so its digits are still checked."""
    real = {_url_form(m).lower() for u in result_urls if isinstance(u, str) for m in CITED_URL.findall(u)}
    if not real:
        return text or ""

    def blank(match):
        raw = match.group(0)
        if _url_form(raw).lower() in real:
            return " "
        # A real URL with text written right after it ("…에서3107명"): blank the URL only, keep the text checked.
        for end in range(min(len(raw), 2048), 0, -1):
            tail = raw[end:]
            if tail and URL_CHARACTER.match(tail[0]):
                continue
            if _url_form(raw[:end]).lower() in real:
                return " " + tail
        return raw
    return CITED_URL.sub(blank, text or "")


# A line-start "1." or "1)" followed by a space: the marker of a numbered list item, with its indent.
LIST_MARKER = re.compile(r"(?m)^([ \t]*)(\d{1,2})[.)](?=[ \t])")


def without_list_markers(text):
    """The text with the markers of numbered lists blanked: line-start "1." "2." ... counting up from 1, at least two
    items (a later list starts again at 1; a nested list, more indented, is a run of its own). The numbers of such a
    list are layout, not data (three images listed as "1." "2." "3."). A line-start number
    outside such a run ("7. 출구") stays checked."""
    runs, open_runs = [], {}  # open_runs: indent width -> the run being continued at that depth
    for match in LIST_MARKER.finditer(text or ""):
        depth, n = len(match.group(1).expandtabs(4)), int(match.group(2))
        for deeper in [d for d in open_runs if d > depth]:  # an outer item ends the lists nested in the previous one
            runs.append(open_runs.pop(deeper))
        current = open_runs.get(depth, [])
        if current and n == int(current[-1].group(2)) + 1:
            current.append(match)
            continue
        runs.append(current)
        open_runs[depth] = [match] if n == 1 else []
    runs.extend(open_runs.values())
    blanked = text or ""
    for match in sorted((m for run in runs if len(run) >= 2 for m in run), key=lambda m: -m.start()):
        blanked = blanked[:match.start(2)] + " " + blanked[match.end():]
    return blanked


def _number_word_chains(truths):
    """Whole-number words read left to right, each the next word on its line ("22" "120"), as the longest chains.

    The labels box words, not always the hyphen between them, so "22-120" on a sign can be two words. The next word is
    the nearest one to the right in the same band (vertical centres within half the smaller height), at most the wider
    word's width away: words on another line or another sign are not joined.
    """
    chains = []
    for truth in truths:
        words = [w for w in (truth or {}).get("words") or [] if len(w.get("bbox") or ()) == 4]
        number = lambda w: re.fullmatch(r"\d+", str(w["text"]).replace(",", "")) is not None
        def following(a):
            x1, y1, x2, y2 = a["bbox"]
            right = [b for b in words if b is not a and b["bbox"][0] > x1 and abs((b["bbox"][1] + b["bbox"][3]) / 2 - (y1 + y2) / 2)
                     <= min(y2 - y1, b["bbox"][3] - b["bbox"][1]) / 2]
            b = min(right, key=lambda w: w["bbox"][0], default=None)
            return b if b and number(b) and b["bbox"][0] - x2 <= max(x2 - x1, b["bbox"][2] - b["bbox"][0]) else None
        nexts = {id(w): following(w) for w in words if number(w)}
        led = {id(b) for b in nexts.values() if b}
        for word in words:
            if not number(word) or id(word) in led:
                continue
            chain = [word]
            while nexts.get(id(chain[-1])) and len(chain) <= len(words):  # boxes lie strictly to the right: no cycle
                chain.append(nexts[id(chain[-1])])
            if len(chain) > 1:
                chains.append([str(w["text"]).replace(",", "") for w in chain])
    return chains


def scene_text_mismatches(text, annotation, allowed=(), arithmetic=()):
    """Digit runs ("1588-1234", "09:00", "2023.10.20") that do not appear verbatim in the scene text.

    numbers() compares single numbers, so a reordered phone number would pass; scene text facts must match as written.
    `arithmetic`: calculate expressions (spaces removed) a think may quote ("1921-1868을 계산한다") as a whole
    operand-and-operator fragment, unless the run recombines numbers printed together on the image ("1234-1588" for
    "1588-1234"). Written with spaces ("1234 - 1588") a run is not compared at all, here as anywhere.
    """
    truths = annotation if isinstance(annotation, list) else [annotation]
    truths = [t for t in truths if (t or {}).get("kind") == "scene_text"]
    corpus = " ".join(line["text"] for t in truths for line in t.get("lines", []))
    if not corpus:
        return []
    pool = (corpus + " " + " ".join(str(a) for a in allowed)).replace(",", "")
    def composite(run):
        # Plain numbers and decimals are checked by ungrounded_numbers; here only phone numbers, times, dates
        # and codes, whose parts could be reordered ("7-9" style ranges are left to the reviewer).
        parts = re.split(r"[-.]", run)
        return ":" in run or "/" in run or run.count(".") >= 2 or ("-" in run and any(len(p) >= 3 for p in parts))
    chains = []
    def together():  # numbers printed together: composite runs as written, and side-by-side number words
        if not chains:
            chains.append([re.split(r"[-./:]", run) for run in DIGIT_RUN.findall(corpus.replace(",", "")) if composite(run)])
            chains.append(_number_word_chains(truths))
        return chains
    within = lambda parts, group: any(group[k:k + len(parts)] == parts for k in range(len(group) - len(parts) + 1))
    def unboxed(run):
        # "22-120" labelled as the words "22" "120": the same numbers, side by side on one line, in the same order.
        parts = run.split("-")
        return len(parts) > 1 and all(p.isdigit() for p in parts) and any(within(parts, c) for c in together()[1])
    def computed(run):
        if not any(re.search(r"(?<![\d.])" + re.escape(run) + r"(?![\d.])", e) for e in arithmetic):
            return False
        parts = re.split(r"[-./:]", run)
        # Only a same-order stretch of numbers printed together may be quoted; any other pick of them is a misquote.
        return not any(not Counter(parts) - Counter(group) and not within(parts, group) for group in sum(together(), []))
    return sorted({run for run in DIGIT_RUN.findall((text or "").replace(",", ""))
                   if composite(run) and run not in pool and not unboxed(run) and not computed(run)})
