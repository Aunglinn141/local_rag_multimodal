"""Match the selected attachment to movement examples and complementary teaching passages."""

import json
import re
from dataclasses import replace
from difflib import SequenceMatcher
from itertools import zip_longest

from pydantic import Field

from .contracts import RequestModel
from .courseware import FORM, CoursePage
from .intent import SIMILAR_MEDIA, only_similar_media
from .knowledge_answer import (
    compact,
    library_evidence,
    relevant_text,
    requested_movement_parts,
    write_knowledge_answer,
)
from .library import Source
from .media import comparison_sheet
from .qwen import ModelError, ModelOutputError
from .retrieval import course_form_aliases, requests_locations, single_form_name, terms
from .text_library import TextPassage


class SourceMatch(RequestModel):
    source: int = Field(ge=0, description="最佳匹配的资料编号。证据不足时填 0")


class ImageComparison(SourceMatch):
    shared_pose: str = Field(default="", max_length=200, description="双方画面中能看到的一个相同动作细节")


class ImageShortlist(RequestModel):
    sources: list[int] = Field(max_length=3, description="动作最接近的候选画面编号，由近到远排列")


class PassageMatch(RequestModel):
    source: int = Field(description="候选段落编号")
    sentence: int = Field(description="该段落内所选原句的编号")


MAX_MATCHED_PASSAGES = 4


class PassageMatches(RequestModel):
    matches: list[PassageMatch] = Field(max_length=MAX_MATCHED_PASSAGES)


BODY_REGIONS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"臂|肘|掌|手|腕|\b(?:arms?|elbows?|palms?|hands?|wrists?)\b",
        r"腿|脚|膝|足|弓步|虚步|马步|\b(?:legs?|feet|foot|knees?|heels?|stance|lunge)\b",
        r"腰|躯干|上体|上身|\b(?:torso|waist|upper body)\b",
    )
]


# A shared body part alone does not imply a shared posture.
POSE_FEATURES = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"伸|挺直|straight|extend|reach|outstretched",
        r"屈|弯|弓|bent|bend|flex|lunge",
        r"抬|举|提膝|提起|raise|lift",
        r"下落|下沉|下按|lower|sink",
        r"合抱|向里合|收拢|相合|扣合|together",
        r"分开|打开|展开|spread|apart",
        r"向前|前伸|前弓|在前|forward|in front",
        r"向后|后伸|后展|在后|backward|behind",
        r"平伸|平举|肩平|平屈|horizontal|shoulder height",
        r"转|旋|turn|rotat",
        r"支撑|承重|支承|support|weight.bearing",
        r"着地|触地|落地|grounded|touch.{0,12}ground",
    )
]


def attachment_images(library, asset, subject_picture=None):
    if subject_picture is not None:
        return [("用户指定的人物", subject_picture)]
    frames = library.frames(asset["id"], overview=True) if asset.get("kind") == "video" else library.frames(asset["id"])
    return [
        (
            "用户指定的照片"
            if row["ms"] is None
            else f"用户视频，约 {row['ms'] / 1000:.2f} 秒",
            row["jpeg"],
        )
        for row in frames
    ]


def best_example(model, library, candidates, images, observation, *, comparison_question=""):
    records, pictures = library_evidence(library, candidates, "图片")
    neighbors, intervals = [], {}
    for i, source in enumerate(candidates, 1):
        if isinstance(source, Source) and source.kind == "video" and source.ms is not None:
            nearby = library.video_neighbors(source)
            if nearby:
                times = [source.ms, *(t for t, _ in nearby)]
                intervals[i] = min(times), max(times)
                neighbors.extend((f"资料 {i} 的相邻画面，约 {t/1000:.2f} 秒", pic) for t, pic in nearby)
    for record in records:
        record.pop("file", None)
        if comparison_question and record["kind"] in {"image", "video"}:
            # The pixels decide an image search. A long prewritten frame
            # description can also make the model repeat just one person's pose.
            record.pop("text", None)
            record.pop("time_seconds", None)
    prompt = (
        "为用户上传的画面匹配动作资料。先看标有“用户”的人物，再对比候选资料的动作。"
        "选择有具体姿态特征可对照的一项，例如前后脚和伸臂的配合。只看到招式中的一个姿势也可以作为相似示例。"
        "仅同为太极、都站着、同一环境或穿着相似均不足以匹配。无法指出具体共同点时 source 填 0。"
    )
    if comparison_question:
        prompt += ("在 shared_pose 中只用一个短句写双方都能看出的动作，先核对用户图，再核对所选候选。"
                   "左右不清时用“一侧”，不补写方向。只在双方都清楚时写左右。正文省去编号。")
        if not re.search(r"[\u3400-\u9fff]", comparison_question):
            prompt += " Write shared_pose in English."
    try:
        choice = model.chat(
            prompt,
            json.dumps({"question": comparison_question, "observation": observation, "candidates": records}, ensure_ascii=False),
            [*images, *pictures.values(), *neighbors],
            output=ImageComparison if comparison_question else SourceMatch,
            max_tokens=200 if comparison_question else 100,
        )
    except ModelOutputError:
        return None
    if not 1 <= choice.source <= len(candidates):
        return None
    selected = candidates[choice.source - 1]
    if choice.source in intervals:
        selected = replace(selected, interval_ms=intervals[choice.source])
    if isinstance(choice, ImageComparison):
        # Candidate numbers belong to the comparison batch and have no meaning in chat.
        note = re.sub(r"(?:资料|候选)\s*(?:图|视频)?\s*[#＃]?\d+\s*(?:的)?(?:画面|图片|照片)?",
                      "参考画面", choice.shared_pose.strip())
        note = re.sub(r"\b(?:candidate|source)\s*#?\d+\b", "the reference", note, flags=re.I)
        return replace(selected, shared_pose=note)
    return selected


def shortlist_examples(model, library, candidates, images, question):
    _, pictures = library_evidence(library, candidates, "图片", include_figures=True)
    if not pictures:
        return []
    positions = list(pictures)
    frames = [picture for _, picture in pictures.values()]
    try:
        choice = model.chat(
            "观察用户的原图和一张带编号的候选拼图。按手臂、步型和躯干姿势，"
            "在 sources 中选出最值得放大比较的最多三个编号。只填拼图格子上的编号。",
            question, [*images, ("候选画面，格子左上角为编号", comparison_sheet(frames))],
            output=ImageShortlist, max_tokens=60,
        )
    except ModelOutputError:
        return []
    return [candidates[positions[i - 1] - 1] for i in dict.fromkeys(choice.sources) if 1 <= i <= len(positions)]


def evidence_sentences(text, window):
    """Keep literal spans, including punctuation, so a numeric choice resolves locally."""
    choices = []
    start = text.index(window)
    stop = start + len(window)
    offset = 0
    for sentence in re.split(r"(?<=[。！？；;])|(?<=[.!?])\s+|\n\s*\n", text):
        clauses = re.split(r"(?<=[，,])", sentence) if len(sentence) > 140 else [sentence]
        for clause in clauses:
            if not clause:
                continue
            left = text.index(clause, offset)
            offset = left + len(clause)
            if left >= stop or offset <= start:
                continue
            # Preserve whole sentences at the edges of the search window.
            # Unpunctuated OCR blocks still need to fit in the model context.
            if len(clause) > max(200, len(window)):
                clause = text[max(left, start):min(offset, stop)]
            quote = " ".join(clause.split())
            if len(compact(quote)) >= 4:
                choices.append(quote)
    return dict(enumerate(dict.fromkeys(choices), 1))


def select_passages(model, library, candidates, query, context, images=(), *, previous=(), needed=None):
    matches = list(previous)
    seen_ids = {p.id for p in matches}
    seen_quotes = {compact(p.excerpt) for p in matches}
    form = context.get("reference_form")
    prompt = (
        "为候选招式选教学段落。只选 reference_form 本身的做法，不能选相邻招式的动作。"
        if form else
        "为用户上传的画面匹配动作资料。只选与图中手臂、脚步或身体姿态有具体对应的教学句。"
        "如有参考招式，保留与该招式相容的做法。整套口令或几个招式连在一起时，只取能对应当前姿势的短句。"
        "选择同一动作的细节。仅有相同部位或环境不能匹配。"
    ) + (
        "在 matches 中选出最多四段互补的内容，例如分别解释手的开合、步型和重心。"
        "每项只填两个数字。source 填段落 id，sentence 填该段 sentences 中的一条原句编号。"
        "如有 requested_details，优先补出这些部位的做法。"
        "同一要点只选一次。目录、图名、研究指标都不能说明做法。没有合适的就返回空数组。"
    )
    pending = [p for p in candidates if p.id not in seen_ids]
    for start in range(0, len(pending), 8):
        batch = pending[start:start + 8]
        records, _ = library_evidence(library, batch, query)
        for record, passage in zip(records, batch, strict=True):
            record["sentences"] = evidence_sentences(passage.excerpt, record.pop("text"))
        payload = {**context, "candidates": records, "already_selected": [p.excerpt for p in matches]}
        if needed:
            payload["requested_details"] = list(needed)
        try:
            answer = model.chat(
                prompt, json.dumps(payload, ensure_ascii=False), images,
                output=PassageMatches, max_tokens=140,
            )
        except ModelOutputError:
            continue
        except ModelError:
            if matches:
                break
            raise
        for choice in answer.matches:
            if not 1 <= choice.source <= len(batch):
                continue
            index = choice.source - 1
            passage = batch[index]
            quote = records[index]["sentences"].get(choice.sentence)
            if not quote or passage.id in seen_ids:
                continue
            wording = compact(quote)
            if any(wording in old or SequenceMatcher(None, wording, old).ratio() >= 0.84
                   for old in seen_quotes):
                continue
            if needed and not any(rx.search(quote) for rx in needed.values()):
                continue
            seen_ids.add(passage.id)
            seen_quotes.add(wording)
            matches.append(replace(passage, excerpt=quote, about_form=form))
            if needed:
                needed = {label: rx for label, rx in needed.items() if not rx.search(quote)}
            if len(matches) == MAX_MATCHED_PASSAGES:
                return matches
    return matches


def named_form(sources):
    names = {
        match[2]
        for s in sources
        if isinstance(s, CoursePage) and (match := FORM.fullmatch(s.heading))
    }
    return next(iter(names)) if len(names) == 1 else None


def course_cue(page, query):
    lines = [
        line
        for line in relevant_text(page, query).splitlines()
        if line.strip() and line != page.heading
    ]
    keywords = set(terms(query))
    return max(
        lines, key=lambda line: len(keywords.intersection(terms(line))), default=""
    )


def shared_detail(model, library, state, page):
    observations = [state["visual"], *state.get("visible_features", [])]
    visible = dict.fromkeys(
        part.strip()
        for line in observations
        for part in re.split(
            r"[，,。；;、：:\n]+|(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])|(?<=[\u3400-\u9fff])(?=[左右][臂腿膝掌脚肘手腕肩胯])",
            line,
        )
        if len(compact(part)) >= 3
    )
    lesson = []
    for line in relevant_text(page, "").splitlines():
        if line == page.heading:
            continue
        for clause in re.split(r"[，,。；;：:]", line):
            # A step heading sometimes precedes its posture with “时” instead of a colon.
            excerpt = clause.rsplit("时", 1)[-1].strip()
            if len(compact(excerpt)) >= 3 and not re.match(
                r"^(?:\d+[.、]|同前|参见|见图|见第)", excerpt
            ):
                lesson.append(excerpt)
    pairs = []
    for excerpt in lesson:
        if state["asset"]["kind"] == "image" and re.search(
            r"跟步|跟进|迈步|迈出|收拢|重心转移", excerpt
        ):
            continue
        for seen in visible:
            if not any(
                region.search(seen) and region.search(excerpt)
                for region in BODY_REGIONS
            ):
                continue
            if not any(
                cue.search(seen) and cue.search(excerpt) for cue in POSE_FEATURES
            ):
                continue
            if (
                "左" in excerpt
                and "右" not in excerpt
                and re.search(r"右|\bright\b", seen, re.I)
            ) or (
                "右" in excerpt
                and "左" not in excerpt
                and re.search(r"左|\bleft\b", seen, re.I)
            ):
                continue
            pairs.append((seen, excerpt))
    if not pairs:
        return None
    # The model selects two actual passages together, so it cannot supply a made-up quote.
    choice = model.chat(
        "为相近招式找一处可指认的共同点。逐项比较 visible（用户图中看到的特征）和 reference（课件用词），"
        "选双方共有的一个具体部位和姿势，返回编号 source。局部相似就可以，例如同一侧的手臂都在伸出。"
        "只在观察到同侧同部位的共同动作时选。只共有肢体名称、方向相反或都不合适时选 0。",
        json.dumps(
            [
                {"id": i, "visible": a, "reference": b}
                for i, (a, b) in enumerate(pairs, 1)
            ],
            ensure_ascii=False,
        ),
        attachment_images(library, state["asset"], state.get("subject_picture")),
        output=SourceMatch,
        max_tokens=100,
    )
    return pairs[choice.source - 1] if 1 <= choice.source <= len(pairs) else None


def match_attachment(library, model, asset, query, observation, exact, *, focus="", subject_picture=None):
    images = attachment_images(library, asset, subject_picture)
    image_search = SIMILAR_MEDIA.search(focus)
    references = [] if image_search else list(exact)
    if not references:
        # A resemblance follow-up can name the form from the previous turn.
        form_to_compare = single_form_name(focus, course_form_aliases(library.courseware.pages()))
        search = form_to_compare or query
        expansion = query if form_to_compare else focus
        if image_search:
            # Only the requested output medium restricts the gallery. "这张图"
            # can describe the input when the user actually wants a video.
            types = re.findall(r"照片|图片|图像|视频|画面|图|photos?|pictures?|images?|videos?|frames?",
                               image_search[0], re.I)
            target = types[0] if image_search[0].startswith("哪") else types[-1]
            search = ("视频" if re.search(r"视频|videos?", target, re.I)
                      else "图片 视频" if re.search(r"画面|frames?", target, re.I) else "图片")
            # The same uploaded pixels should nominate the same frame from a
            # video, independently of how Qwen worded this turn's observation.
            expansion = ""
        candidates = [
            s
            for s in library.search(search, asset["id"], limit=10, expansion=expansion,
                                    **({"subject_picture": subject_picture} if subject_picture is not None else {}))
            if (isinstance(s, CoursePage) and not re.search(r"口令|目录|简化太极拳动作|注意事项|简介", s.heading))
            or (isinstance(s, Source) and s.id != asset["id"])
        ]
        lessons = [
            s
            for s in candidates
            if isinstance(s, CoursePage) and FORM.fullmatch(s.heading)
        ]
        ranked = [*lessons, *(s for s in candidates if s not in lessons)]
        # See every candidate together, then validate the finalists at full resolution.
        if len(ranked) > 3:
            finalists = shortlist_examples(model, library, ranked, images, focus)
            if finalists:
                matched = best_example(model, library, finalists, images, observation,
                                       comparison_question=focus or query)
                if matched:
                    references = [matched]
                ranked = [s for s in ranked if s not in finalists]
        while ranked and not references:
            winners = []
            for start in range(0, len(ranked), 3):
                matched = best_example(model, library, ranked[start:start + 3], images, observation,
                                       comparison_question=focus or query)
                if matched:
                    winners.append(matched)
            if len(winners) <= 1:
                references = winners
                break
            ranked = winners

    if not only_similar_media(focus):
        references = [replace(s.lesson, shared_pose=s.shared_pose) if isinstance(s, Source) and s.lesson else s
                      for s in references]
    if not library.text_library or only_similar_media(focus):
        return references
    labels, cues = [], []
    for source in references:
        if isinstance(source, CoursePage):
            form = FORM.fullmatch(source.heading)
            labels.append(form[2] if form else source.heading)
            if cue := course_cue(source, query):
                cues.append(cue)
        else:
            labels.append(source.caption)
    reference = " ".join(dict.fromkeys(label for label in labels if label))
    form = named_form(references)
    text_query = " ".join(filter(None, (query, reference)))
    poses = library.search_text(text_query, 12, form=form) if text_query else []
    contextual = library.search_text(" ".join([reference, *cues]), 8, form=form) if cues else []
    candidates = {}
    for pair in zip_longest(poses, contextual):
        for passage in pair:
            if passage is not None:
                candidates.setdefault(passage.id, passage)
    passages = []
    direct = False
    asked = requested_movement_parts(focus)
    comparison = {"observation": observation, "reference": reference}
    if asked:
        comparison["requested_details"] = list(asked)
    try:
        passages = select_passages(
            model, library, list(candidates.values())[:16], text_query,
            comparison, images,
        )
        direct = bool(passages)
        missing = {label: rx for label, rx in asked.items() if not any(rx.search(p.excerpt) for p in passages)}
        if form and (len(passages) < MAX_MATCHED_PASSAGES or missing):
            query_on_form = " ".join([form, *missing])
            related = [
                p for p in library.search_text(query_on_form, 12, form=form)
                if compact(form) in compact(p.title + "\n" + p.excerpt)
            ]
            # Reserve room for unanswered body parts while keeping the strongest direct matches.
            retained = []
            pool = list(passages)
            uncovered = asked.copy()
            while pool and len(retained) < MAX_MATCHED_PASSAGES - len(missing):
                chosen = max(pool, key=lambda p: sum(bool(rx.search(p.excerpt)) for rx in uncovered.values()))
                retained.append(chosen)
                pool.remove(chosen)
                uncovered = {label: rx for label, rx in uncovered.items() if not rx.search(chosen.excerpt)}
            supplemented = select_passages(
                model, library, related, query_on_form, {"reference_form": form},
                previous=retained, needed=missing,
            )
            ids = {p.id for p in supplemented}
            passages = [*supplemented, *(p for p in passages if p.id not in ids)][:MAX_MATCHED_PASSAGES]
    except ModelError:
        if not references and not passages:
            raise
    return [*passages, *references] if direct else [*references, *passages]


def describe_match(model, library, state, english):
    sources = state["sources"]
    paragraphs = [state["visual"]]
    for source in sources:
        if isinstance(source, (Source, CoursePage)) and source.shared_pose:
            if compact(source.shared_pose) not in compact(state["visual"]):
                paragraphs.append(source.shared_pose)
            break
    warning = state.get("model_error", "")
    if not sources:
        if not warning:
            paragraphs.append(
                "The exact form is unclear from this pose."
                if english
                else "仅凭这个姿势还难以确定具体招式。"
            )
        return {"answer": "\n\n".join(paragraphs), "model_error": warning}

    question = state["request"].question
    asked_parts = requested_movement_parts(question)
    show_locations = requests_locations(question)
    exact = bool(state.get("matching_figures"))
    form = named_form(sources)
    papers = [s for s in sources if isinstance(s, TextPassage)]
    support = papers or sources
    offset = sources.index(papers[0]) if papers else 0
    note = ""
    if form and not exact:
        page = next(
            s
            for s in sources
            if isinstance(s, CoursePage) and FORM.fullmatch(s.heading)
        )
        pair = None
        if not warning and not page.shared_pose:
            try:
                pair = shared_detail(model, library, state, page)
            except ModelOutputError:
                pass
            except ModelError as exc:
                warning = str(exc)
        if pair or page.shared_pose:
            resemblance = (
                f"The pose resembles **{form}**."
                if english
                else f"这个姿势有些像「{form}」。"
            )
            if pair and not papers:
                steps = [
                    s for s in page.body.splitlines() if re.match(r"^\s*\d+[.．、]", s)
                ]
                for n, step in enumerate(steps):
                    if pair[1] in step:
                        # Keep the follow-on movement in its own phase.
                        support = [
                            replace(page, body=steps[min(n + 1, len(steps) - 1)])
                        ]
                        break
        else:
            resemblance = (
                f"One possible match is **{form}**."
                if english
                else f"这个姿势可能接近「{form}」。"
            )
        if show_locations:
            resemblance += f" {page.name} [{sources.index(page) + 1}]"
        visual = paragraphs[0].rstrip()
        if not visual.endswith(("。", "？", "！", ".", "?", "!", "…")):
            visual += "." if english else "。"
        paragraphs[0] = visual + (" " if english else "") + resemblance
    elif not warning and (exact or len(papers) < 2 or not asked_parts):
        try:
            note = write_knowledge_answer(
                model,
                library,
                support,
                question,
                state["attachment_query"],
                observation=state["visual"],
                attachment_pictures=attachment_images(library, state["asset"], state.get("subject_picture")),
                exact_illustration=exact,
                citation_offset=offset,
                show_locations=show_locations,
            )
        except ModelOutputError:
            pass
        except ModelError as exc:
            warning = str(exc)

    if not note and not warning:
        # Describe the documented movement without attributing its unseen steps to the person.
        movement = f"「{form}」" if form else "这个动作"
        prompt = (
            f"The reader asks: {question}\nExplain this movement in plain English. "
            "Use the form as the subject. Preserve the sides, sequence and coordination."
            if english
            else f"读者问：{question}\n用{movement}作主语，结合教学段落回答所问部位，保留左右和先后顺序。"
        )
        if not asked_parts:
            prompt += (" Explain how the hands, feet and weight work together when supported."
                       if english else "结合有依据的细节讲讲手法、步型和重心怎样配合。")
        try:
            note = write_knowledge_answer(
                model,
                library,
                support,
                prompt,
                form or state["attachment_query"],
                citation_offset=offset,
                brief=True,
                show_locations=show_locations,
            )
        except ModelOutputError:
            pass  # The visual description and the verified resemblance can still be shown.
        except ModelError as exc:
            warning = str(exc)
    if note:
        if (
            form
            and not exact
            and not english
            and form not in note
            and not re.match(r"(?:做|练)?这(?:一式|一步|个动作)", note)
        ):
            note = "做这一式时，" + note
        paragraphs.append(note)
    return {"answer": "\n\n".join(paragraphs), "model_error": warning}
