"""Chinese/English lexical retrieval and explicit PowerPoint page/form references."""

import math
import re
from collections import Counter

from .courseware import FORM, NUMBER

FOLLOWUP = re.compile(
    r"(?:请问|请|那)?(?:这|那|它|图中|画面中)(?:个动作|一式|个人|个|张图|段|句话|里|上)?"
    r"(?:是)?(?:在做什么|做什么|什么动作|什么招式|什么意思|怎么理解|叫什么)|"
    r"(?:我(?:觉得|感觉))?(?:请|能不能|可以|能否|能)?(?:把它|再)?(?:解释|回答|说|讲)?"
    r"(?:得|的)?(?:再|更)?(?:详细|具体)(?:些|一些|点|一点)?(?:吗|说说|讲讲)?|"
    r"(?:请|可以)?(?:再)?展开(?:说说|讲讲|解释|说|讲)?(?:吗)?|"
    r"(?:请|那|再)?(?:结合(?:课件|知识库|资料))?(?:讲讲|说说|介绍一下)?"
    r"(?:这(?:个动作|一式)的?)?(?:练习要点|学练要点|怎么练|如何练)(?:是什么|有哪些|呢|吗)?|"
    r"(?:请|可以|能不能)?(?:再)?(?:换(?:一)?种说法|换(?:一)?个说法|用(?:你)?自己的话|用大白话|通俗一点)"
    r"(?:再)?(?:解释|讲|说|回答|改写)?(?:一下|一遍|一次|说说)?(?:吗)?|"
    r"what (?:is this(?: person)? doing|is this move)|(?:please )?(?:tell me more|explain in more detail|"
    r"rephrase (?:that|it)|(?:explain|say) (?:that |it )?in your own words)",
    re.IGNORECASE,
)
DETAIL = re.compile(
    r"详细|具体|展开|怎么理解|怎样理解|什么意思|在做什么|什么动作|学练要点|怎么做|怎么练|换(?:一)?[种个]说法|自己的话|通俗|大白话|改写|detail|what is this|tell me more|own words|rephrase",
    re.IGNORECASE,
)
VERBATIM = re.compile(
    r"^(?:请|我要|我想看)?(?:全文|原文|逐字稿)[。！？?\s]*$|"
    r"(?:贴出|列出|给出|展示|显示|摘录|只要|只看).{0,12}(?:原文|全文)|"
    r"逐字(?:引用|贴出|展示|抄录|输出)|(?:原文|全文)(?:贴出来|照录)|"
    rf"(?:第\s*[{NUMBER}\d]+\s*页|这页|本页)(?:的)?(?:完整|整页)?(?:原文|全文)[。！？?\s]*$|"
    r"\b(?:quote|show|give|copy|read|repeat)\b.{0,40}\bverbatim\b|^verbatim[.!?\s]*$",
    re.IGNORECASE,
)
PAGE_ONLY = re.compile(
    r"(?:仅限|(?:仅|只)(?:看|用|讲|要)).{0,6}(?:本页|这页|第.{1,4}页)"
)
RELATED_TEXT = re.compile(
    r"(?:还有|请|也|再|可以|帮我|能否|能不能|去|到|从|在)*(?:文本知识库|文本库|知识库|文献)(?:中|里)?"
    r"(?:再|帮我|去)?(?:查找|找找|找|查询|检索|搜索|查)(?:一下|一些|找)?(?:和这(?:个动作|一式)有关的|相关的?)(?:内容|资料|文献|段落)(?:吗)?",
    re.IGNORECASE,
)


def is_lesson_followup(question):
    wording = question.strip(" \t\r\n。.!！?？")
    return bool(FOLLOWUP.fullmatch(wording) or RELATED_TEXT.fullmatch(wording))


def requests_locations(question):
    if re.search(r"(?:不用|不要|别|无需|不必).{0,8}(?:出处|来源|引用|页码)|(?:without|no) (?:citations?|sources?)", question, re.I):
        return False
    return bool(requests_original(question) or re.search(
        r"出处|来源|页码|第几页|哪一?页|哪(?:篇|份|本)(?:文献|论文|书|教材)|(?:给出|附上|标出|列出)(?:引用|参考文献)|"
        r"\b(?:citations?|cite|page numbers?|which page|what page|which (?:paper|source)|where .{0,30}from|provide (?:the )?sources?)\b",
        question, re.I,
    ))


def requests_original(question):
    if re.search(
        r"改写|重述|换.{0,3}说法|自己的话|白话|通俗|概括|总结|主要讲|什么意思|"
        r"(?:不要|别|不用|无需|不必|不想|不是|不需要|不按).{0,12}(?:原文|全文|逐字|照抄|照搬)|"
        r"paraphrase|rephrase|own words|(?:not|never|without).{0,16}verbatim",
        question,
        re.IGNORECASE,
    ):
        return False
    return bool(VERBATIM.search(question))


def lesson_query(question, history):
    """Use a previous citation as a locator. Only newly retrieved material is evidence."""
    if not is_lesson_followup(question):
        return question
    if not history:
        return None
    previous = history[-1]
    if RELATED_TEXT.fullmatch(question.strip(" \t\r\n。.!！?？")):
        return f"文献 {previous.question} {previous.answer[:300]}"
    if previous.sources:
        first = previous.sources[0]
        if first.kind == "text":
            return f"文献 {first.title} {previous.question} {question}"
        pages = dict.fromkeys(s.page for s in previous.sources if s.kind == "page" and s.page)
        if pages:
            return " ".join([question, *(f"第{p}页" for p in pages)])
    if re.search(r"（文献[，）]|\(paper[,)]", previous.answer):
        # A PDF page number is local to its document; retain the question's topic.
        return f"文献 {previous.question} {question}"
    for text in (previous.answer, previous.question):
        pages = re.findall(
            rf"第\s*([{NUMBER}\d]+)\s*页|\b(?:p\.|page)\s*(\d+)", text, re.IGNORECASE
        )
        if pages:
            locators = list(dict.fromkeys(f"第{zh or en}页" for zh, en in pages))
            return " ".join([question, *locators[:5]])
    return f"{previous.question} {question}"


def related_lesson_pages(hits, catalog, question, limit):
    """A continuation slide can refer to the steps on its adjoining slide."""
    hits = hits[:limit]
    if (
        not hits
        or not DETAIL.search(question)
        or PAGE_ONLY.search(question)
        or requests_original(question)
    ):
        return hits
    first = hits[0]
    if not FORM.fullmatch(first.heading) or any(
        (p.course, p.heading) != (first.course, first.heading) for p in hits
    ):
        return hits
    present = {p.page for p in hits}
    adjacent = [
        p
        for p in catalog
        if p.course == first.course
        and p.heading == first.heading
        and p.page not in present
        and (p.page + 1 in present or p.page - 1 in present)
    ]
    return (hits + adjacent)[:limit]


def terms(text):
    text = re.sub(r"tai[\s-]*chi|tai[\s-]*ji|太極", "太极", text.casefold())
    tokens = []
    for word in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text):
        if word.isascii() or len(word) == 1:
            tokens.append(word)
        else:
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


def number(value):
    if value.isdecimal():
        return int(value)
    digits = dict(zip("零〇一二两三四五六七八九", (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
    if "十" in value:
        tens, units = value.split("十", 1)
        return 10 * digits.get(tens, 1) + digits.get(units, 0)
    return digits.get(value)


def form_aliases(name):
    if name.startswith("左右"):
        return (name, name[2:], "左" + name[2:], "右" + name[2:])
    return (name,)


def course_form_aliases(pages):
    return {
        alias: match[2]
        for page in pages if (match := FORM.fullmatch(page.heading))
        for alias in form_aliases(match[2])
    }


def single_form_name(text, aliases):
    named = {name for alias, name in aliases.items() if alias in text}
    return named.pop() if len(named) == 1 else None


GENERIC = set(
    terms(
        "太极 太极拳 24 二十四式 动作 教学 练习 课件 知识库 资料 图片 照片 视频 怎么 如何 "
        "哪些 什么 请问 告诉 可以 有没有 里的 这个 应该 做法 动图 ppt tai chi photo image video"
    )
)


def course_matches(pages, question, expansion):
    """Return ranked pages and whether the question explicitly selects course material."""
    if not pages:
        return [], False
    text = question.casefold()
    numbered = {number(n) for n in re.findall(rf"(?:第\s*)?([{NUMBER}\d]+)\s*页", text)}
    numbered.update(int(n) for n in re.findall(r"\b(?:page|slide)\s*(\d+)\b", text))
    for first, last in re.findall(
        rf"第\s*([{NUMBER}\d]+)\s*页?\s*[至到–—~-]\s*第?\s*([{NUMBER}\d]+)\s*页", text
    ):
        start, end = number(first), number(last)
        if start is not None and end is not None:
            numbered.update(p.page for p in pages if start <= p.page <= end)
    if numbered:
        return [(3, p) for p in pages if p.page in numbered], True
    full = (text + " " + expansion.casefold()).strip()
    forms = {p.heading: m for p in pages if (m := FORM.fullmatch(p.heading))}

    def form_names(words):
        ordinals = {number(n) for n in re.findall(rf"第\s*([{NUMBER}\d]+)\s*式", words)}
        if ordinals:
            return {h for h, m in forms.items() if number(m[1]) in ordinals}
        return {
            h
            for h, m in forms.items()
            if any(alias in words for alias in form_aliases(m[2]))
        }

    named = form_names(text) or form_names(full)
    cues = "口令" in text or (not named and "口令" in expansion)
    directory = bool(
        re.search(
            r"目录|招式顺序|套路顺序|(?:全套|24式|二十四式).{0,16}(?:顺序|名称|哪些(?:招式|动作)|动作有哪些)",
            text,
        )
    )
    focus = set()
    for p in pages:
        if p.heading.startswith("注意事项 · "):
            topic = p.heading.split(" · ")[-1]
            if (
                topic in text
                or topic[:2] in text
                or (topic[2:] in {"体松", "连贯"} and topic[2:] in text)
            ):
                focus.add(p.heading)
    general_notes = "注意事项" in text and not named
    about = bool(re.search(r"简介|起源|由来|编创|创编|哪一年|哪年", text)) and not named
    targeted = bool(
        named
        or cues
        or directory
        or focus
        or general_notes
        or about
        or "预备势" in full
    )
    if cues:
        pages = [p for p in pages if "口令" in p.heading]
        if named:
            matching = [
                p
                for p in pages
                if any(
                    re.search(rf"(?m)^\s*{forms[h][1]}[.．、：:]", p.body)
                    for h in named
                )
            ]
            pages = matching or pages
    elif directory:
        pages = [p for p in pages if "简化太极拳动作" in p.heading]
    elif named:
        pages = [p for p in pages if p.heading in named]
    elif focus or general_notes:
        pages = [
            p
            for p in pages
            if p.heading in focus or (not focus and p.heading.startswith("注意事项"))
        ]
    elif about:
        pages = [p for p in pages if p.heading == "简介"]
    elif "预备势" in full:
        pages = [p for p in pages if p.heading == "预备势"]
    elif re.search(
        r"照片|视频|公园|\b(?:photos?|videos?|park)\b", text
    ) and not re.search(r"课件|ppt|教材", text):
        return [], False

    primary = set(terms(text)) - GENERIC
    query = (primary | set(terms(expansion))) - GENERIC
    documents = [set(terms(p.body)) for p in pages]
    frequency = Counter(word for words in documents for word in words)
    weights = {
        w: math.log1p(len(pages) / frequency[w]) * (1 if w in primary else 0.45)
        for w in query
        if frequency[w]
    }
    total = sum(weights.values()) or 1
    want_tips = bool(re.search(r"要点|注意|诀窍|协调|配合|易错|关键", text))
    want_gif = bool(re.search(r"动图|动画|\bgif\b", text))
    scored = []
    for p, words in zip(pages, documents):
        hits = words & weights.keys()
        heading_hits = set(terms(p.heading)) & primary
        score = sum(weights[w] for w in hits) / total
        if not targeted and not (
            heading_hits or any(frequency[w] <= len(pages) / 3 for w in hits)
        ):
            continue
        if re.search(r"学练要点\s*[：:]", p.body) and want_tips:
            score += 1.25 if named else 0.5
        if want_gif and ".gif" in (p.media_names or "").lower():
            score += 1
        if heading_hits:
            score += 0.15
        if targeted or score >= 0.35:
            scored.append((score + (2 if targeted else 0.35), p))
    return sorted(scored, key=lambda item: -item[0]), targeted
