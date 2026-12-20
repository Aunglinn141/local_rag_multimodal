"""Generate the chat reply from retrieved library material and attach verified citations."""

import json
import re
import unicodedata
from collections import Counter
from dataclasses import replace
from difflib import SequenceMatcher

from pydantic import Field

from .contracts import RequestModel, TeachingTip
from .courseware import FORM, NUMBER, CoursePage
from .qwen import ModelError, ModelOutputError
from .text_library import TEACHING_CUE, TextPassage
from .retrieval import (
    DETAIL,
    GENERIC,
    is_lesson_followup,
    number,
    requests_locations,
    requests_original,
    terms,
)


class Paragraph(RequestModel):
    sources: list[int] = Field(
        min_length=1, max_length=8, description="支持本段正文的资料 id"
    )
    text: str = Field(
        min_length=1, max_length=1500, description="根据资料含义重新组织的回答正文"
    )


class AnswerDraft(RequestModel):
    paragraphs: list[Paragraph] = Field(min_length=1, max_length=7)


class DetailedDraft(AnswerDraft):
    paragraphs: list[Paragraph] = Field(min_length=2, max_length=4)


class RelatedMaterial(AnswerDraft):
    paragraphs: list[Paragraph] = Field(max_length=4)


class Review(RequestModel):
    supported: list[int] = Field(max_length=7)


OVERSTATED_COMPARISON = re.compile(
    r"(?<!不)(?<!未)(?:一致|相符)|完全相同|(?:夹角|角度).{0,8}(?:偏大|偏小|过大|过小)|"
    r"\b(?:identical|matches? exactly|exactly matches?|angle (?:looks |is )(?:too|overly))\b",
    re.IGNORECASE,
)

SOURCE_NARRATION = re.compile(
    r"(?:根据|来自|可对照|参见)(?:这[份篇本]|所引)?(?:课件|教材|文献|资料|原文)|"
    r"(?:课件|教材|文献|论文|资料|原文)(?:中|里|上|内|提到|指出|描述|写道|认为|要求|把)|"
    r"《[^》\n]+》(?:中|里|第|提到|指出)|"
    r"辨认要点|第\s*[零〇一二三四五六七八九十百\d]+\s*页|"
    r"\b(?:according to (?:the |this )?(?:paper|reference|textbook|source)|"
    r"(?:the|this) (?:reference|paper|textbook|source) (?:says|describes|states|notes)|"
    r"(?:on|see) page \d+|p\.\s*\d+|what to look for in the reference)\b",
    re.IGNORECASE,
)

PICTURED_PERSON = re.compile(
    r"(?:这个人|这名(?:男子|女子|练习者)|图中的?人|画面中的?人|照片中的?人|前方的?人|后方的?人|前人|后人|他|她)"
    r".{0,10}(?:在做|正在|做的|在练|练的|做了|做着|使的|做的是)|"
    r"(?:这个姿势|图中动作|这张照片).{0,4}(?:就是|是[「“])|"
    r"\b(?:this (?:person|man|woman)|the (?:person|man|woman)|he|she) is (?:performing|doing|practicing)\b",
    re.I,
)


WRITING_PROMPT = (
    "你是太极知识库助手，也是负责改写资料的编辑。用自己的句式把资料的意思讲给读者听。"
    "举一个无关的写法示例。材料「待墨干后方可收卷，卷时务缓，两端宜齐。」"
    "成稿「准备把画收起来时，先看看墨迹干透了没有。卷的时候，让两头对齐，慢慢卷起来。」"
    "只学习这种换句式的方法。当前答案的唯一事实依据是当前 sources，直接回答 question。"
    "保留招式名、动作主体、方向、先后和同时关系。使用朴实的动作词。材料有错字或残句时，只讲上下文能确认的动作。"
    "读者引用了几个要点，就逐一解释。问到练习时，把动作要求转成慢做时能观察的细节。"
    "目录问题保留所问名称和顺序。找图片或视频时结合所附画面回答，只描述实际可见的内容。"
    "只讲资料本身，不推测提问者的表现。资料不足时说明欠缺什么。只讲健身学习。retrieval_query 只用来理解指代。"
    "用提问者的语言。输出 paragraphs，每段在 sources 填实际用到的资料 id，text 只写给读者的成稿。"
    "程序负责页码和引用。"
)

REVIEW_PROMPT = (
    "核对知识库改写。逐段核对 paragraphs 的 text，证据限于该段 sources 指定的资料和所附对应画面。"
    "允许忠实的通俗改写、对所述动作提出的观察方法，以及如实说明资料所缺的细节。"
    "核对左右、部位、因果、先后和数值的对象。材料描述运动方向时，不能推成肢体之间的角度。"
    "删除添加伤病后果、个人评价、攻防用法或其他无依据细节的段落。supported 只填通过的段落编号。"
)

MOVEMENT_PARTS = (
    ("手法", re.compile(r"双手|两手|手脚|手法|手臂|掌法|手(?:怎么|如何|怎样)|\b(?:hands?|arms?|palms?)\b", re.I),
     re.compile(r"手(?!挥琵琶)|掌|腕|臂|肘|胳膊|\b(?:hands?|arms?|palms?|wrists?|elbows?)\b", re.I)),
    ("步型", re.compile(r"脚步|步法|步型|手脚|脚(?:怎么|如何|怎样)|\b(?:feet|foot|footwork|stance)\b", re.I),
     re.compile(r"脚|虚步|弓步|开步|上步|跟步|迈步|退步|足跟|步型|\b(?:feet|foot|step|heel|stance)\b", re.I)),
    ("重心", re.compile(r"重心|承重|虚实|\bweight\b", re.I),
     re.compile(r"重心|重量|承重|负重|后坐|坐实|虚实|\b(?:weight|weighted)\b", re.I)),
)


def requested_movement_parts(question):
    return {label: wording for label, asked, wording in MOVEMENT_PARTS if asked.search(question)}


def complete_movement_part(model, label, wording, question, records, *, plain, teaching_only):
    # A broad draft can omit one requested detail. Ask about just that detail
    # using short, literal extracts from the material already retrieved.
    excerpts, original_ids = [], []
    for record in records:
        if record["kind"] != "text":
            continue
        clauses = [s.strip() for s in re.split(r"[。！？；;\n]", record["text"]) if wording.search(s)]
        if clauses:
            original_ids.append(record["id"])
            excerpts.append({**record, "id": len(excerpts) + 1, "text": "。".join(clauses[:2])})
    if not excerpts:
        return None
    try:
        draft = model.chat(
            "你是太极知识库助手。只补答 requested_detail。用一句简短的日常说法解释招式的这一处做法，"
            "保留左右和动作阶段。text 写做法，sources 填实际依据。没有具体做法就返回空 paragraphs。"
            "不用重新识别照片或复述其他部位。用读者的语言。",
            json.dumps({"question": question, "requested_detail": label, "sources": excerpts}, ensure_ascii=False),
            [], output=RelatedMaterial, max_tokens=300,
        )
        accepted, _ = review_draft(model, draft, excerpts, {}, plain=plain, teaching_only=teaching_only)
    except ModelError:
        return None
    for point in accepted:
        if wording.search(point.text):
            return point.model_copy(update={"sources": [original_ids[i - 1] for i in point.sources]})
    return None


def original_pages(sources, question):
    if requests_original(question) and all(isinstance(s, CoursePage) for s in sources):
        return "\n\n".join(
            f"《{p.title}》{p.name} [{i}]\n{p.body}"
            for i, p in sorted(enumerate(sources, 1), key=lambda pair: pair[1].page)
        )
    return ""


def relevant_text(page, question):
    """Use literal source passages for the model. The reader serves the complete page."""
    if not FORM.fullmatch(page.heading):
        return page.body
    lines = [
        line
        for line in page.body.splitlines()
        if not re.search(r"对手|攻防含义|攻防应用", line)
    ]
    if len(lines) > 1 and (DETAIL.search(question) or is_lesson_followup(question)):
        sections = [
            i
            for i, line in enumerate(lines)
            if re.match(rf"^[（(][{NUMBER}\d]+[）)]", line)
        ]
        if len(sections) > 1:
            later = [re.split(r"[：:]", lines[i], maxsplit=1)[0] for i in sections[1:]]
            other_side_requested = any(
                re.sub(r"^.*?[）)]", "", title) in question for title in later
            )
            if not other_side_requested and not re.search(
                r"各|分别|顺序|完整|区别|对比|右式|右边|两侧|两式", question
            ):
                lines = lines[: sections[1]] + [
                    line for line in lines[sections[1] :] if line.startswith("学练要点")
                ]
    if re.search(r"脚尖|手心|掌心", question) and not re.search(
        r"角度|多少|多大|几度|方向|朝哪|距离|[\d一二三四五六七八九十]+度", question
    ):
        # A narrow question about a limb need not import quantities from other phases.
        lines = [
            clause
            for line in lines
            for clause in re.split(r"(?<=[，,；。])", line)
            if not QUANTITY.search(unicodedata.normalize("NFKC", clause))
        ]
    return "\n".join(lines)


def focused_excerpt(text, query_terms, limit):
    """Keep a contiguous, verifiable window around the requested details."""
    if len(text) <= limit:
        return text
    last = len(text) - limit
    starts = [*range(0, last, max(1, limit // 2)), last]
    start = max(starts, key=lambda i: len(query_terms.intersection(terms(text[i:i + limit]))))
    return text[start:start + limit]


def library_evidence(library, sources, question, *, include_figures=False):
    records, pictures = [], {}
    passages = [s for s in sources if isinstance(s, TextPassage)]
    # Leave room in the local 8192-token context for the question, pictures and reply.
    budget = 3600
    clip = sum(len(s.excerpt) for s in passages) > budget
    query_terms = set(terms(question)) - GENERIC
    for i, source in enumerate(sources, 1):
        if isinstance(source, CoursePage):
            record = {
                "id": i,
                "kind": "page",
                "course": source.title,
                "heading": source.heading,
                "page": source.page,
                "text": relevant_text(source, question),
            }
            if source.picture_id and (
                include_figures or source.selected_id
                or re.search(
                    r"图|画面|姿态|picture|image|illustrat", question, re.IGNORECASE
                )
            ):
                if source.frame_asset:
                    picture = library.picture(source.frame_asset, source.frame_n)
                else:
                    picture, _ = library.courseware.media(source.picture_id, thumbnail=True)
                pictures[i] = (f"资料 {i} 的课件配图", picture)
            if source.selected_name:
                record["file"] = source.selected_name
            if source.phase:
                record["reference_phase"] = source.phase
            if source.graph_relation:
                record["graph_relation"] = source.graph_relation
        elif isinstance(source, TextPassage):
            text = (focused_excerpt(source.excerpt, query_terms, budget // len(passages))
                    if clip else source.excerpt)
            record = {"id": i, "kind": "text", "heading": source.title, "page": source.page,
                      "page_end": source.end, "text": text}
            if source.about_form:
                record["about_form"] = source.about_form
        else:
            record = {
                "id": i,
                "file": source.name,
                "kind": source.kind,
                "text": source.caption,
            }
            if source.ms is not None:
                record["time_seconds"] = source.ms / 1000
            pictures[i] = (f"资料 {i} 的画面", library.picture(source.id, source.frame))
        records.append(record)
    return records, pictures


def compact(text):
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum()
    )


def copies_prose(text, records):
    candidate = compact(text)
    for record in records:
        body = record["text"]
        # Official names in a contents list must survive a rewrite.
        names = re.findall(
            r"(?m)^\s*[一二三四五六七八九十\d]+[、.]\s*([\u3400-\u9fff]{2,12})\s*$",
            body,
        )
        for name in names:
            body = body.replace(name, "")
        wording = candidate
        for name in names:
            wording = wording.replace(name, "")
        min_span = 12 if re.search(r"[\u3400-\u9fff]", wording) else 32
        if len(wording) >= min_span * 2 // 3 and wording in compact(body):
            return True
        if len(wording) < min_span:
            continue
        blocks = SequenceMatcher(
            None, wording, compact(body), autojunk=False
        ).get_matching_blocks()
        copied = sum(block.size for block in blocks if block.size >= min_span // 2)
        longest = max(block.size for block in blocks)
        if longest >= 2 * min_span or (
            longest >= min_span and copied >= 0.65 * len(wording)
        ):
            return True
    return False


QUANTITY = re.compile(
    r"(\d+(?:\.\d+)?|[零〇一二两三四五六七八九十]+)\s*(度|°|秒|厘米|公斤|%)"
)


def amounts(text):
    for clause in re.split(r"[，,。；;！？\n]", unicodedata.normalize("NFKC", text)):
        for value, unit in QUANTITY.findall(clause):
            amount = number(value) if not value.isascii() else float(value)
            yield (amount, "度" if unit == "°" else unit), clause


def unsupported_detail(text, records, visual):
    if re.search(
        r"重心(?:向|往)?前移[^。！？\n]{0,22}同时(?:身体)?重心(?:向|往)?(?:后移|回坐|后坐)|"
        r"重心(?:向|往)?(?:后移|回坐)[^。！？\n]{0,22}同时(?:身体)?重心(?:向|往)?前移", text,
    ):
        return True
    original = "\n".join(r.get("heading", "") + "\n" + r["text"] for r in records)
    if any(
        word in text and word not in original
        for word in ("受伤", "损伤", "疼痛", "疗效", "绷紧", "力道", "攻防", "对手")
    ):
        return True
    if visual:
        return False
    if any(
        word in text and word not in original
        for word in ("前脚掌", "脚跟", "脚尖", "肘尖", "脚踝")
    ):
        return True
    named_limbs = re.findall(
        r"[左右](?:脚|腿|膝|胯|手|掌|臂|肩|腕|肘)", text.replace("掌", "手")
    )
    subjects = original.replace("掌", "手") + re.sub(
        r"([左右])(?:蹬|踢|摆)(脚|腿)", r"\1\2", original
    )
    subjects += re.sub(r"([左右])(?:手臂|臂)(?:的)?肘(?:部)?", r"\1肘", original)
    if any(limb not in subjects for limb in named_limbs):
        return True
    for comparison in re.findall(
        r"(?:好比|如同|就像|像)([^，,。！？]{2,16}?)(?:一样|那样|一般|[，,。！？]|$)",
        text,
    ):
        image = re.sub(r"[着个一在只]", "", comparison)
        if image and image not in original:
            return True
    facts = list(amounts(original))
    for value, clause in amounts(text):
        matching = [source for quantity, source in facts if quantity == value]
        if (
            not matching
            or (
                value[1] == "度"
                and all("方向" in s or "前方" in s for s in matching)
                and not re.search(r"方向|前方|后方|偏[左右]", clause)
            )
            or any(
                part in clause and not any(part in source for source in matching)
                for part in ("脚尖", "膝", "肘", "腕", "两臂夹角", "两腿夹角")
            )
        ):
            return True
    return False


def review_draft(model, draft, records, pictures, *, attachment_pictures=(), observation=None,
                 exact_illustration=False, plain=False, teaching_only=False):
    candidates, problems = [], []
    for i, part in enumerate(draft.paragraphs, 1):
        if attachment_pictures and not exact_illustration and OVERSTATED_COMPARISON.search(part.text):
            problems.append(
                f"第{i}段请只指出一个部位为何有些像，说明这个部位在画面和资料中各朝哪个方向。"
                "不要断言动作一致，也不要判断画面中的角度偏差。"
            )
            continue
        refs = set(part.sources)
        if not all(1 <= n <= len(records) for n in refs):
            problems.append(f"第{i}段请在 sources 填正确的资料 id，正文省略引用。")
            continue
        cited = [records[n - 1] for n in sorted(refs)]
        inline_ids = [int(n) for n in re.findall(r"\[(\d+)\]", part.text)]
        page_mentions = re.findall(
            r"第\s*([零一二三四五六七八九十\d]+)\s*页", part.text
        )
        if any(n not in refs for n in inline_ids) or any(
            number(n) not in {r.get("page") for r in cited} for n in page_mentions
        ):
            problems.append(
                f"第{i}段提及的页码或引用与资料不一致，请只在 sources 标出对应资料。"
            )
            continue
        if inline_ids:
            part = part.model_copy(
                update={"text": re.sub(r"\[\d+\]", "", part.text).strip()}
            )
        if plain and SOURCE_NARRATION.search(part.text):
            problems.append(f"第{i}段请删去引述资料的说法，直接用动作、招式或研究结论作主语，不写出处、页码或辨认清单。")
            continue
        sentences = [s for s in re.split(r"(?<=[。！？])|(?<=[.!?])\s+", part.text) if s]
        if teaching_only:
            grounded = [s for s in sentences if not PICTURED_PERSON.search(s)]
            if len(grounded) != len(sentences):
                problems.append(f"第{i}段请用参考招式作主语讲做法。仅凭相似不能认定画面中的招式。")
            sentences = grounded
        reworded = [s for s in sentences if not copies_prose(s, cited)]
        if len(reworded) < len(sentences) or copies_prose(part.text, cited):
            problems.append(
                f"第{i}段有照抄原句。只保留回答问题所需的一两条事实，换主语和动词，用简短口语重新解释。"
            )
            if len(reworded) == len(sentences):
                continue
        retained = [
            s
            for s in reworded
            if not unsupported_detail(s, cited, attachment_pictures or refs.intersection(pictures))
        ]
        if len(retained) != len(reworded):
            problems.append(
                f"第{i}段有照抄或缺少本段出处的句子。请保留原意，核实动作细节所对应的资料 id。"
            )
        body = (
            ("" if re.search(r"[\u3400-\u9fff]", part.text) else " ")
            .join(retained)
            .strip()
        )
        if body and not any(earlier.text == body for earlier in candidates):
            candidates.append(part.model_copy(update={"text": body}))
    if not candidates:
        return [], problems
    used = {n for part in candidates for n in part.sources}
    proof = {
        "paragraphs": [
            dict(id=i, **part.model_dump()) for i, part in enumerate(candidates, 1)
        ],
        "sources": [r for r in records if r["id"] in used],
    }
    instructions = REVIEW_PROMPT
    if attachment_pictures:
        proof["attachment_observation"] = observation
        proof["identical_course_illustration"] = exact_illustration
        instructions += (
            "逐项核对用户画面、已观察到的姿态和该段所引资料。允许解释某个局部为什么像、哪里不同、还要看哪一点才能区分；也允许明确归属于参考资料的动作说明。"
            "about_form 文献只解释参考招式。不能把参考资料的虚实、左右、手位或后续动作当作已经在上传画面中看到的事实。"
            "脚在前后是静止的位置，迈步、跟步、收脚是位置的变化；不能把前者当作后者的共同点。"
            "核对相似点时找出双方都有的同一部位、同一方向。缺乏测量就不能比较关节夹角。"
            "仅凭相似动作就断言同一招式、只重复画面或只报资料名称的段落不通过。"
        )
    verdict = model.chat(
        instructions,
        json.dumps(proof, ensure_ascii=False),
        [*attachment_pictures, *(picture for n, picture in pictures.items() if n in used)],
        output=Review,
        max_tokens=200,
    )
    accepted = [part for i, part in enumerate(candidates, 1) if i in verdict.supported]
    if len(accepted) < len(candidates):
        problems.append(
            "部分解释缺少所引资料的依据。请复核分式、手脚的方向和动作发生的时机。"
        )
    return accepted, problems


def practice_wording(demo):
    focus = (demo.get("event") or {}).get("body_part", "") + (demo.get("focus") or "")
    for parts, wording in ((r"elbow|肘", r"肘|前臂|两臂|手臂"),
                           (r"knee|膝", r"膝|屈腿"), (r"stance|ankle|脚|步", r"脚|步|腿"),
                           (r"wrist|腕|掌|手", r"腕|掌|[左右双两]手|手臂"),
                           (r"torso|腰|躯干", r"腰|躯干|上体")):
        if re.search(parts, focus):
            return re.compile(wording)
    return TEACHING_CUE


def practice_excerpt(text, focus, wording):
    # A paragraph may also cover other limbs and later steps. Keep a literal
    # movement instruction so the model can paraphrase just the practice focus.
    clauses = [part.strip() for part in re.split(r"[。！？；;\n]|(?<=[.!?])\s+", text)
               if not re.search(r"对[方手]|击打|进攻|攻击|攻防|格斗|制敌|损伤|疗效", part)]
    short = [span.strip() for clause in clauses
             for span in (re.split(r"[，,：:]", clause) if len(clause) > 72 else [clause])]
    motion = re.compile(r"带动|交替|划[圆弧]|画[圆弧]|横移|弯曲|微屈|屈|伸|放松|转|移|抬|收|沉|向|置于|落")
    options = [s for s in short if 5 <= len(s) <= 100 and wording.search(s) and motion.search(s)
               and not re.search(r"击打|对手|攻防|损伤|疗效|图\s*\d+.*图\s*\d+", s)]
    focus_words = set(terms(focus))
    return max(options, key=lambda s: (len(focus_words.intersection(terms(s))), len(set(motion.findall(s)))), default="")


def practice_passages(demo, passages):
    focus = demo.get("focus") or demo["action"]
    wording = practice_wording(demo)
    selected = {}
    for passage in passages:
        excerpt = practice_excerpt(passage.excerpt, focus, wording)
        if excerpt:
            selected.setdefault(excerpt, replace(passage, excerpt=excerpt))
        if len(selected) == 4:
            break
    return list(selected.values())


def practice_teaching_tip(model, demo, passages, english):
    """Generate one physical cue from this form's own instructions, independently of the score."""
    focus = demo.get("focus") or demo["action"]
    wording = practice_wording(demo)
    records = [dict(id=i, heading=demo["action"], text=s.excerpt) for i, s in enumerate(passages, 1)]
    if not records:
        return None
    evidence = dict(form=demo["action"], focus=focus, teaching_material=records,
                    language="English" if english else "简体中文")
    prompt = ("你是太极健身教练。从 teaching_material 只选一条，改写成一个简短口令。中文约 12 到 30 字，"
              "英文不超过 18 个词。结合 focus 只讲一处身体动作。省略所选原句未明说的左右、角度和脚步细节。"
              "保留原意，用自己的话说，不推测练习者表现。只写动作，不谈播放、慢放、视频、对照或资料出处。"
              "按 language 回答，text 填这句提示，source 填支持它的教学段落编号。")
    try:
        for _ in range(2):
            tip = model.chat(prompt, json.dumps(evidence, ensure_ascii=False), output=TeachingTip, max_tokens=160)
            cue = tip.text.strip()
            if not english and not re.search(r"如果|若|否则|切勿|不要", cue):
                # A generated sentence sometimes adds unrelated instructions after a
                # correct first cue. Verify one self-contained clause about the requested limb.
                clauses = re.split(r"[，,；;。]", cue)
                scoped = [s.strip() for s in clauses if 6 <= len(s.strip()) <= 36 and wording.search(s)
                          and not s.strip().endswith(("时", "时候", "之前", "之后"))]
                if len([c for c in clauses if c.strip()]) > 1 and scoped:
                    cue = scoped[0].rstrip("。") + "。"
            if (not english and (len(cue) > 48 or not wording.search(cue))) or (english and len(cue.split()) > 24):
                evidence["revision"] = "只选一个部位的一个动作，缩短为一句跟练口令。"
                continue
            if re.search(r"播放|慢放|原速|回放|视频|对照|playback|video|replay", cue, re.I):
                evidence["revision"] = "请写肢体动作本身，省略观看示范的方法。"
                continue
            draft = AnswerDraft(paragraphs=[Paragraph(text=cue, sources=[tip.source])])
            accepted, problems = review_draft(model, draft, records, {}, plain=True, teaching_only=True)
            if accepted:
                return accepted[0].text
            evidence["revision"] = problems
    except ModelError:
        pass
    return None


def missing_context(points, quoted, records):
    wording = "".join(p.text for p in points)
    written_terms = set(terms(wording))
    clauses = [
        clause.strip() for span in quoted for clause in re.split("[，,；;]", span)
    ]
    clues = [set(terms(clause)) - GENERIC for clause in clauses]
    uses = Counter(term for group in clues for term in group)
    missing = [
        clause
        for clause, group in zip(clauses, clues, strict=True)
        if len(compact(clause)) >= 5
        and not (({term for term in group if uses[term] == 1} or group) & written_terms)
    ]
    if quoted and len({r.get("heading") for r in records}) == 1:
        cited = {n for p in points for n in p.sources}
        for r in records:
            if r["id"] not in cited and re.search(r"(?m)^\d+[.．、]", r["text"]):
                missing.append(f"结合资料 {r['id']} 的一个具体分式说明动作怎样衔接。")
                break
    return missing


def write_knowledge_answer(
    model, library, sources, question, retrieval_query, *, observation=None, attachment_pictures=(),
    exact_illustration=False, citation_offset=0, brief=False, show_locations=None,
):
    if show_locations is None:
        show_locations = requests_locations(question)
    records, pictures = library_evidence(library, sources, question, include_figures=bool(attachment_pictures))
    evidence = {
        "question": question,
        "retrieval_query": retrieval_query,
        "sources": records,
    }
    detailed = bool(
        not observation
        and not brief
        and DETAIL.search(question)
        and any(isinstance(s, CoursePage) for s in sources)
    )
    prompt = WRITING_PROMPT
    if any("graph_relation" in r for r in records):
        prompt += ("graph_relation 只记录课件式序或原文提及的词。按式序区分同名动作，"
                   "比较时分别引用各式依据。不得把提及某词当作动作要求。")
        if re.search(r"区别|比较|差异|对比|不同", question):
            prompt += ("每个招式只写一段，直接说明所问的具体动作，每一段只引用该式的页码。"
                       "不作比喻，不重复总结，不把分解步骤的动作归到其他步骤。")
    if not show_locations:
        prompt += (
            "直接用自然语言说明动作、事实或研究结果。出处只填入结构化的 sources 字段。正文不报书名、页码，"
            "不写“资料里”“文献指出”等引述语，不加辨认要点或核对清单。"
        )
    has_text = any(isinstance(s, TextPassage) for s in sources)
    requested = {}
    if has_text and not observation:
        requested = {
            label: wording for label, wording in requested_movement_parts(question).items()
            if any(wording.search(r["text"]) for r in records)
        }
        if len(requested) > 1:
            evidence["requested_details"] = list(requested)
            evidence["writing_request"] = (
                "每个 requested_details 分别写一段简短回答。按部位组织，不要按文献逐一复述。"
                "一句只讲一个动作，用自己的口语说法。定势和过渡分开讲清楚。"
            )
        prompt += (
            "优先选择直接讲这个动作的教学段落。逐项回答读者所问的部位，多段各有补充时合在一起解释。"
            "例如同时问手、脚和重心，就把三者的做法和配合都说明白。只问一个细节时简明回答。"
            "问重心在哪里时，优先说明定势由哪条腿承重。涉及移动时交代先后。"
            "同一动作按先后讲，勿把其他招式、不同流派或另一阶段的动作拼在一起。"
            "问研究时，区分作者研究了什么、怎样研究和实际报告的结果。只回答读者所问。"
        )
    if (has_text or attachment_pictures) and not re.search(r"[\u3400-\u9fff]", question):
        prompt += " Write every answer paragraph in English."
    if attachment_pictures:
        evidence["attachment_observation"] = observation
        evidence["identical_course_illustration"] = exact_illustration
        prompt += (
            "现在请依据实际用户画面和编号资料，用自己的话解释为何相似。在多人图中，始终比较描述中那一个人。"
            "读者已经看到画面描述和已知的候选名称，直接讲某个具体的手臂、步型或身体位置，对应参考招式的哪一个局部或阶段。"
            "接着讲清相关段落中互相补充的动作做法。看不见的动作过程只作为招式的做法来讲。"
            "如果共同点很弱，可以直说只能作对照。没有正式招式名称的示例，只比较姿势，不用文件名猜招式。"
            "找双方共有的一处细节就够了，例如同侧手臂都伸向前方。只看到两脚前后分开，不能说看到了迈步、跟步或收脚。"
            "这次只判断相似的姿势，不评价角度偏差或动作规范性。"
            "仅 identical_course_illustration 为真时可直接说出图中招式。其余使用“有些像”等措辞。"
            "标有 about_form 的文献介绍候选招式，不能用来认定照片里的人做了整套动作。"
        )
        evidence["writing_request"] = (
            "先写有依据的相似处。结合所问的手法、步型或重心，把同一招式的互补细节说明白。"
            "只有课件或带说明的示例也可以解释。手脚方向有出入就说明，切勿把参考图里的细节补进用户图。"
            "about_form 的内容应写成参考招式的做法。每段在 sources 字段填写实际用到的编号。"
        )
    elif observation:
        evidence["attachment_observation"] = observation
        prompt += (
            "读者已经看到上传画面的描述。attachment_observation 只用于选择相关知识。"
            "若不同资料补充了同一动作的手法、步型或重心，把相关做法用初学者容易理解的话讲清楚。"
            "把课件中的其他步骤和这一刻的姿态区分清楚。"
            "不要把检索到的招式认定成照片中的招式。缺少相关资料就返回空 paragraphs。"
        )
    if detailed:
        evidence["writing_request"] = (
            "结合课件标题和一个具体分式讲清动作。分别回答读者问到的要点，把同步、方向或先后关系说具体。"
        )
    asked = compact(question)
    quoted = [
        span.strip()
        for r in records
        for span in re.split(r"[：:\n。！？；]", r["text"])
        if len(compact(span)) >= 8 and compact(span) in asked
    ]
    if quoted:
        evidence["passages_to_explain"] = list(dict.fromkeys(quoted))
    best = []
    for _ in range(2):
        try:
            draft = model.chat(
                prompt,
                json.dumps(evidence, ensure_ascii=False),
                [*attachment_pictures, *pictures.values()],
                output=RelatedMaterial
                if observation
                else DetailedDraft
                if detailed
                else AnswerDraft,
                max_tokens=2048,
            )
            if attachment_pictures and not draft.paragraphs:
                evidence["writing_request"] = (
                    "若只有局部相似，说明这个姿势与招式共有的手臂或腿部动作。把证据编号填在 sources。"
                )
                continue
            if observation and not draft.paragraphs:
                return ""
            accepted, problems = review_draft(
                model, draft, records, pictures, attachment_pictures=attachment_pictures, observation=observation,
                exact_illustration=exact_illustration, plain=not show_locations, teaching_only=brief,
            )
        except ModelOutputError:
            accepted, problems = (
                [],
                ["请按指定格式返回有依据的讲解，各段写出自己的完整句子。"],
            )
        if observation and not attachment_pictures:
            accepted = [
                p for p in accepted if not copies_prose(p.text, [{"text": observation}])
            ]
            if not accepted and not problems:
                return ""
        gaps = missing_context(accepted, quoted, records) if detailed and quoted else []
        if best and len(requested) > 1 and not (detailed and quoted):
            for point in accepted:
                if any(rx.search(point.text) and not any(rx.search(p.text) for p in best)
                       for rx in requested.values()):
                    best.append(point)
        elif best and detailed and quoted:
            for point in accepted:
                remaining = missing_context(best, quoted, records)
                if len(missing_context([*best, point], quoted, records)) < len(
                    remaining
                ):
                    best.append(point)
            gaps = missing_context(best, quoted, records)
        elif len(accepted) >= len(best) or (accepted and not problems):
            best = accepted
        if len(requested) > 1 and best:
            missing = [label for label, rx in requested.items() if not any(rx.search(p.text) for p in best)]
            if missing:
                evidence["writing_request"] = "已有其他部位的讲解。请只补充" + "、".join(missing) + "，每项用一句自己的话回答。"
                problems.append(evidence["writing_request"])
        if gaps:
            problems.append(
                "请用新的句式专门补充以下尚未讲清的材料或动作背景：" + " / ".join(gaps)
            )
            evidence["passages_to_explain"] = gaps
            evidence["writing_request"] = (
                "读者已看过其余要点。这次请专门把每条待补充的原意写成通俗的动作说明。"
            )
            evidence["sources"] = [
                {**r, "text": "。".join(g for g in gaps if g in r["text"]) or r["text"]}
                for r in records
            ]
        if best and not problems:
            break
        if not best and not observation and not brief and not show_locations and all(isinstance(s, TextPassage) for s in sources):
            # Retry the requested details in a simpler format after a failed review.
            prompt = (
                "直接回答 question。只问一项时挑最有帮助的一条事实。问了多个部位时，各写一句有依据的做法。"
                "保留必要的术语，其余换成日常说法。只回答被问到的部位或结论，不加其他招式的比较。"
                "每段的 sources 填实际用到的 id，text 只放自然回答。"
            )
            if not re.search(r"[\u3400-\u9fff]", question):
                prompt += " Answer in English."
            evidence = {"question": question, "sources": records}
            if len(requested) > 1:
                evidence["requested_details"] = list(requested)
                evidence["writing_request"] = "用不同的短句分别讲清各个所问部位的动作。"
            if is_lesson_followup(question):
                evidence["retrieval_query"] = retrieval_query
        else:
            evidence["revision"] = problems
    if len(requested) > 1:
        for label, wording in requested.items():
            if not any(wording.search(point.text) for point in best):
                extra = complete_movement_part(
                    model, label, wording, question, records, plain=not show_locations, teaching_only=brief,
                )
                if extra:
                    best.append(extra)
    if not best:
        raise ModelOutputError("Qwen 暂未生成可由检索资料核实的改写，请重试。")
    if quoted and detailed:
        gaps = missing_context(best, quoted, records)
        omitted = [(r, gap) for r in records for gap in gaps if gap in r["text"]]
        for record, clause in omitted[:3]:
            try:
                extra = model.chat(
                    "你负责把一条体育教材要求改写成白话。只针对“这次仅解释”用一个句子说明，保留动作所指的部位。"
                    "遇到两个合写的动作就分开说，遇到同时动作就说清哪两个动作一起做。不要打比方或补充原句没说的动作。"
                    "使用读者提问的语言，直接写给练习者。",
                    json.dumps(
                        {
                            "招式": record["heading"],
                            "读者提问": question,
                            "完整语境": "。".join(quoted),
                            "这次仅解释": clause,
                        },
                        ensure_ascii=False,
                    ),
                    max_tokens=150,
                )
                addition = AnswerDraft(paragraphs=[Paragraph(sources=[1], text=extra)])
                checked, _ = review_draft(
                    model, addition, [{**record, "id": 1, "text": clause}], {}, plain=not show_locations,
                )
                if (
                    checked
                    and (set(terms(clause)) - GENERIC).intersection(
                        terms(checked[0].text)
                    )
                    and all(p.text != checked[0].text for p in best)
                ):
                    best.append(
                        checked[0].model_copy(update={"sources": [record["id"]]})
                    )
            except ModelError:
                pass  # The rest of the answer has already been generated and checked.
        # A revision may explain the same cited point completely after an earlier partial answer.
        gaps_by_paragraph = [
            set(missing_context([point], quoted, [])) for point in best
        ]
        best = [
            point
            for i, point in enumerate(best)
            if not any(
                set(other.sources) == set(point.sources)
                and gaps_by_paragraph[j] < gaps_by_paragraph[i]
                and len(other.text) >= len(point.text)
                for j, other in enumerate(best)
            )
        ]
    if not show_locations:
        return "\n\n".join(part.text.strip() for part in best)
    chinese = bool(re.search(r"[\u3400-\u9fff]", question))
    paragraphs = []
    for part in best:
        citations = []
        for i in dict.fromkeys(part.sources):
            page = records[i - 1].get("page")
            location = (
                (f"（第 {page} 页）" if chinese else f" (p. {page})")
                if page is not None
                else " "
            )
            if records[i - 1].get("kind") == "text":
                label = "文献" if chinese else "paper"
                if page is not None:
                    label += f"，第 {page} 页" if chinese else f", p. {page}"
                location = f"（{label}）" if chinese else f" ({label})"
            citations.append(f"{location}[{citation_offset + i}]")
        paragraphs.append(part.text.strip() + "".join(citations))
    return "\n\n".join(paragraphs)
