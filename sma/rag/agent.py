"""A bounded LangGraph ReAct loop over retrieval, visual inspection and scoring."""

import json
import logging
import re
import sqlite3
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .attachment import attachment_images, describe_match, match_attachment
from .contracts import AttachmentObservation, PracticeFeedback, Question, RouteDecision, SubjectObservation
from .course_graph import ORDER_ONLY, sequence_answer
from .courseware import CoursePage
from .feedback import PARTS, checked_summary, feedback_evidence
from .intent import MEDIA_NAME, PERSON_ACTION, RESEMBLANCE_FOLLOWUP, SIMILAR_MEDIA, SUBJECT, asks_about_attachment, only_similar_media, requests_assessment, requests_sequence
from .knowledge_answer import original_pages, practice_passages, practice_teaching_tip, write_knowledge_answer
from .library import Source
from .media import person_crop
from .qwen import ModelError, ModelOutputError
from .retrieval import is_lesson_followup, lesson_query, requests_locations
from .scoring import ScoringError
from .text_library import TEXT_REQUEST, TextPassage


class State(TypedDict, total=False):
    request: Question
    asset: dict | None
    action: str
    query: str
    search_text: str
    tools: list[str]
    sources: list[Source | CoursePage | TextPassage]
    visual: str
    prior_visual: str
    library_review: bool
    subject_picture: bytes
    visible_features: list[str]
    attachment_query: str
    matching_figures: list[CoursePage]
    score: dict
    model_error: str
    use_fallback_route: bool
    answer: str


def greeting_reply(text: str) -> str | None:
    """Match the entire turn so a greeting before a question still reaches the tools."""
    words = " ".join(text.casefold().split()).strip(" .,!?~。，！？～…👋")
    if words in {
        "hello",
        "hi",
        "hey",
        "hello there",
        "hi there",
        "hey there",
        "good morning",
        "good afternoon",
        "good evening",
    }:
        return "Hello! How can I help with your Tai Chi practice?"
    if words in {
        "你好",
        "您好",
        "你好呀",
        "你好啊",
        "嗨",
        "哈喽",
        "哈囉",
        "早上好",
        "下午好",
        "晚上好",
    }:
        return "你好，我是太极大模型！今天想聊聊哪个太极动作？"
    return None


def angle_text(angles):
    return "、".join(f"{joint} {value:g}°" for joint, value in angles.items())


def video_review_text(report, english=False):
    status = report["status"]
    name = report.get("reference_name") or (report.get("demonstration") or {}).get("action")
    title = f"《{name}》" if name else "示范"
    if status == "scored":
        summary = (f"Your movement matched the full demonstration with a score of {report['score']}/100."
                   if english else f"这段练习与{title}的整段动作匹配分为 {report['score']}/100。")
    elif status == "partial":
        summary = ("Parts of your recording match the demonstration. The comparison applies to those moments."
                   if english else f"你的录像中有些姿势和{title}相近，可以对照这些片段。")
    elif report.get("reason") and not english:
        return report["reason"].rstrip("。") + "，暂时无法生成可靠的对照图。"
    else:
        return ("There was no sustained match with the available demonstration."
                if english else "这段录像与示范之间没有找到持续对应的动作，暂时无法给出可靠的对照图。")
    pairs = report.get("frame_pairs") or []
    if not pairs:
        return summary + (" There is no clear joint visible in both corresponding frames." if english
                          else "对应画面中没有同时看清的关节，暂时无法标图。")
    first = pairs[0]
    diff = first["practice"]["angle_deg"] - first["reference"]["angle_deg"]
    joint = first["joint"].replace("_", " ") if english else first["label"]
    if abs(diff) < 8:
        cue = (f"The highlighted {joint} has a similar bend in the two pictures." if english
               else f"看第一组标出的{joint}，两张图里的弯曲程度接近。")
    elif first["joint"].endswith(("knee", "elbow")):
        cue = (f"At the highlighted moment, your {joint} is {'straighter' if diff > 0 else 'more bent'} than in the demonstration."
               if english else f"看第一组的{joint}，你的动作在这一帧比示范{'伸得更直' if diff > 0 else '弯得更多'}。")
    else:
        cue = (f"At this moment your {joint} opens {'wider' if diff > 0 else 'less'} than in the demonstration."
               if english else f"看第一组的{joint}，你的动作在这一帧比示范{'张得更开' if diff > 0 else '收得更拢'}。")
    return summary + (" " if english else "") + cue


def sequence_summary(report, english):
    info = report.get("recognition") or {}
    visual = report.get("visual_motion") or {}
    lines = []
    if info.get("labelled"):
        lines.append("**Recognized intervals · match strength**" if english else "**招式时间轴 · 识别置信度**")
        for s in info["segments"]:
            start, end = s["start_ms"] / 1000, s["end_ms"] / 1000
            position = (f"#{s['phase']}" if s["phase"] else
                        ("position uncertain" if english else "式序待定"))
            lines.append(f"- {start:.1f}–{end:.1f} s　{position} {s['name']}　{s['confidence']:.0%}")
    elif info.get("method") == "skeleton_sequence":
        lines.append("This reference has no form labels." if english else "示范未标注招式名称，可在工作台补充招式分界和名称。")
    if not english and report.get("status") == "partial" and not report.get("segments"):
        for check in report.get("form_checks", []):
            if check["score"] is not None:
                lines.append(f"- 第 {check['phase']} 段 · {check['label']} {check['score']:g} 分")
    if visual.get("score") is not None:
        lines.append((f"\nMotion similarity {visual['score']}/100, with {visual['coverage']:.0%} coverage. "
                      "This compares visible motion and rhythm only. Joint alignment remains unverified.")
                     if english else
                     f"\n画面运动辅助分 {visual['score']}/100，运动覆盖 {visual['coverage']:.0%}。{visual['limitation']}")
    elif visual.get("reason") and not english:
        lines.append("画面运动辅助分留空。" + visual["reason"] + "。")
    return "\n".join(lines)


def score_text(report, english=False):
    if not report:
        return ""
    status = report["status"]
    if "frame_pairs" in report and status in {"scored", "partial", "not_scorable"}:
        return "\n\n".join(filter(None, [video_review_text(report, english), sequence_summary(report, english)]))
    if status == "needs_reference":
        parts = [report["reason"]]
        samples = report.get("samples", [])
        if samples:
            count = sum(bool(sample["angles_deg"]) for sample in samples)
            parts.append(
                f"骨架算法检查了练习视频的 {len(samples)} 个抽帧，其中 {count} 个能测量肘或膝的二维夹角。"
            )
            lines = []
            for sample in samples:
                detail = (
                    angle_text(sample["angles_deg"])
                    or sample.get("reason")
                    or "可见关节不足"
                )
                lines.append(f"- {sample['time_ms'] / 1000:.2f} 秒，{detail}。")
            parts.append("\n".join(lines))
        if report.get("measurement_error"):
            parts.append("抽帧测量未完成。" + report["measurement_error"])
        return "\n\n".join(parts)
    if status == "static":
        measures = angle_text(report["angles_deg"])
        detail = (
            f"可见关节的二维夹角为{measures}。"
            if measures
            else (report.get("reason") or "可见关键点不足").rstrip("。") + "。"
        )
        return f"单张照片只能观察定格姿态。{detail}判断动作顺序、髋部位移和连贯性需要连续练习视频。"
    if status == "pending":
        return "练习视频已进入独立评分队列。完成后将根据原报告解释动作偏差。"
    if status not in {"scored", "partial", "not_scorable"}:
        return report.get("reason") or "本次没有可用的评分结果。"
    if status == "scored":
        result = [f"这次练习与所选参考的整段匹配分为 {report['score']}/100。"]
    elif status == "partial":
        result = ["本次多通道试评只提供有可靠观测的分项。"] if report.get("profile") else ["这次只有部分阶段可比，整段未给分。"]
        segments = report.get("segments") or report.get("skeleton_segments")
        if segments and segments.get("score") is not None:
            label = "可评片段的骨架与阶段匹配分" if report.get("profile") else "可评片段匹配分"
            result.append(
                f"{label}为 {segments['score']}/100，占本次练习的 {segments['coverage']:.0%}。"
            )
    else:
        result = ["评分算法未找到足够证据判断这段动作。"]
    if report.get("reason"):
        result.append(report["reason"] + "。")
    if report.get("profile") and report.get("definition"):
        result.append(report["definition"])
    if report.get("reference_coverage") is not None:
        result.append(f"实际覆盖示范的 {report['reference_coverage']:.0%}。")
    repeat = report.get("repeat_comparison")
    if repeat:
        if repeat.get("reason") == "same_recording":
            result.append("两次上传包含同一段练习画面。")
        elif not repeat["comparable"]:
            result.append("本遍还没有足够证据与上一遍的同一处动作比较。")
        elif repeat["measure"] == "event_ms":
            result.append(f"同一处{repeat['label']}，上一次持续 {repeat['previous']/1000:.2f} 秒，"
                          f"本次持续 {repeat['current']/1000:.2f} 秒。")
        else:
            result.append(f"同一完整阶段上一次为 {repeat['previous']:g} 分，本次为 {repeat['current']:g} 分。")
    if report.get("matched_forms"):
        result.append("已匹配的招式有" + "、".join(report["matched_forms"]) + "。")
    for check in report.get("form_checks", []):
        label = f"第 {check['phase']} 段{check['name']}的{check['label']}"
        if check["score"] is None:
            source = "示范" if check["status"] == "reference_visibility" else "练习与示范对应帧"
            result.append(f"{label}因{source}中的关节可见度不足而留空。")
        else:
            when = check.get("interval_ms") or check.get("review_interval_ms")
            at = f"，最大持续差异在 {when[0]/1000:.2f}–{when[1]/1000:.2f} 秒" if when else ""
            if check.get("lag_ms") is not None:
                at += f"，手部相对脚步的时间差为 {check['lag_ms']} 毫秒，示范为 {check['reference_lag_ms']} 毫秒"
            result.append(f"{label}为 {check['score']:g}/100{at}。")
    parts = {
        k: v
        for k, v in report.get("subscores", {}).items()
        if k in PARTS and v is not None
    }
    if parts:
        details = "、".join(f"{PARTS[k]} {v:g}" for k, v in parts.items())
        result.append(f"可比分项得分为{details}。")
    if parts and min(parts.values()) < max(parts.values()):
        lowest = min(parts, key=parts.get)
        result.append(
            f"可比分项中，{PARTS[lowest]}的参考匹配分最低，为 {parts[lowest]}/100。"
        )
    for event in report.get("events", [])[:3]:
        line = f"{event['start_ms'] / 1000:.2f}–{event['end_ms'] / 1000:.2f} 秒，{event['feedback']}"
        if (
            event.get("observed") is not None
            and event.get("reference") is not None
            and event.get("unit") == "deg"
        ):
            line += f"（练习 {event['observed']:g}°，参考边界 {event['reference']:g}°）"
        result.append(line + "。")
    if status == "scored" and not report.get("events"):
        result.append("报告未标出超过持续时间阈值的动作偏差。")
    for rule in report.get("expert_feedback", []):
        result.append(f"{rule['start_ms']/1000:.2f} 秒的复核建议（{rule['source']}）为{rule['advice']}，可对照参考视频 {rule['reference_key_ms']/1000:.2f} 秒。")
    return "\n".join(result)


def build_agent(library, model, scoring):
    def route(state):
        req = state["request"]
        if req.assessment_id:
            return {"action": "score", "asset": {"kind": "video"}}
        if reply := greeting_reply(req.question):
            return {"action": "reply", "answer": reply}
        if req.history and re.fullmatch(r"(?:我(?:刚才|刚刚|上次)(?:问了?什么|的问题是什么)|我(?:的)?上(?:一[个条]|个)问题是什么)[呢?？。！\s]*", req.question):
            return {"action": "reply", "answer": f"你上一条问的是“{req.history[-1].question}”。"}
        if MEDIA_NAME.fullmatch(req.question):
            asset = (library.practice(req.practice_id) if req.practice_id else
                     library.library_media(req.library_media_id) if req.library_media_id else None)
            if re.search(r"[\u3400-\u9fff]", req.question):
                answer = f"这段对话当前选中的文件是《{asset['name']}》。" if asset else "这段对话当前没有选中的附件。"
            else:
                answer = f"The selected file is {asset['name']}." if asset else "This conversation has no selected attachment."
            return {"action": "reply", "asset": asset, "answer": answer}
        sequence = req.practice_id and requests_sequence(req.question) and library.practice(req.practice_id)["kind"] == "video"
        if not requests_assessment(req.question) and not sequence:
            media_id = req.practice_id or req.library_media_id
            referring_back = (
                is_lesson_followup(req.question)
                and req.history
                and req.history[-1].attachment_id in {None, media_id}
                and (asks_about_attachment(req.history[-1].question) or req.history[-1].observation)
            )
            if (req.practice_id or req.library_media_id) and (
                asks_about_attachment(req.question) or referring_back
            ):
                asset = (
                    library.practice(req.practice_id)
                    if req.practice_id
                    else library.library_media(req.library_media_id)
                )
                if only_similar_media(req.question) and not (asset["kind"] == "image" and SUBJECT.search(req.question)):
                    return {"action": "image_search", "asset": asset, "attachment_query": req.question}
                return {
                    "action": "attachment",
                    "asset": asset,
                    "matching_figures": [] if SUBJECT.search(req.question) else library.matching_course_figures(asset),
                }
            search_text = lesson_query(req.question, req.history)
            if not search_text or (not req.history and PERSON_ACTION.fullmatch(req.question.strip(" .?!。？！"))):
                answer = (
                    "你指的是哪一个动作？可以把图片或视频附到这条消息，或告诉我课件页码、招式名。"
                    if re.search(r"[\u3400-\u9fff]", req.question)
                    else "Which movement do you mean? Attach the photo or video, or share the course page or movement name."
                )
                return {"action": "reply", "answer": answer}
            return {"action": "knowledge", "asset": None, "search_text": search_text}

        if req.library_media_id and not (req.comparison or req.task_id):
            return {"action": "attachment", "asset": library.library_media(req.library_media_id),
                    "library_review": True, "matching_figures": []}
        asset = library.practice(req.practice_id) if req.practice_id else None
        if (req.comparison or req.task_id) and (not asset or asset["kind"] != "video"):
            raise ScoringError("参考评分需要本次上传的练习视频", 422)
        return {"action": "score", "asset": asset}

    def plan(state):
        done = state["tools"]
        req = state["request"]
        if state.get("score", {}).get("assessment_id"):
            demo = state["score"].get("demonstration") or {}
            search = demo.get("name_verified") and library.text_library and "retrieve" not in done
            return {"action": "retrieve" if search else "finish"}
        if req.assessment_id or state.get("score", {}).get("status") in {"no_match", "unavailable", "unsupported"}:
            return {"action": "finish"}
        if state.get("library_review"):
            return {"action": "finish"}
        if (state.get("prior_visual") and state.get("score", {}).get("status") in {"needs_reference", "static"}
                and not re.search(r"知识库|教材|课件|资料|文献|\blibrary\b|\bsources?\b", req.question, re.I)):
            return {"action": "finish"}
        if "attachment_query" in state:
            relevant = state["attachment_query"] or state.get("matching_figures")
            return {"action": "retrieve" if relevant and not state.get("model_error") and "retrieve" not in done else "finish"}
        if not done and library.graph_enabled and library.course_graph.steps and ORDER_ONLY.search(state.get("search_text", "")):
            return {"action": "retrieve"}
        if not done and library.text_library and TEXT_REQUEST.search(state.get("search_text", "")):
            # Explicit text queries already have a resolved search string. The
            # text-only branch of Library.search does not use a router expansion.
            return {"action": "retrieve"}
        # Only the entry route can initiate an assessment.
        available = []
        if "score" in done and state["asset"] and not state.get("model_error") and "inspect" not in done:
            available.append("inspect")
        if "retrieve" not in done:
            available.append("retrieve")
        if not available or state.get("score", {}).get("status") in {
            "pending",
            "needs_practice",
        }:
            return {"action": "finish"}
        update = {}
        choice = available[0]
        if not state.get("model_error") and not state.get("use_fallback_route"):
            context = dict(
                question=req.question,
                history=[turn.model_dump(exclude_unset=True) for turn in req.history],
                practice=state["asset"]["kind"] if state["asset"] else None,
                observations=dict(
                    tools=done,
                    visual=state.get("visual"),
                    score=score_text(state.get("score")),
                    sources=[s.name for s in state.get("sources", [])],
                ),
                available=available + ["finish"],
            )
            try:
                decision = model.chat(
                    "你是太极问答的 ReAct 工具路由器。只从 available 中选择下一步。"
                    "retrieve 检索知识库文献、课件与媒体。只有提供 inspect 时才能观察本次练习。"
                    "history 用于解析追问中的指代，可用 query 把追问改写成独立检索词。"
                    "找图片或视频时，query 用简短英文描述要找的画面，保留肢体、动作和方向。"
                    "仅返回含 action、query 的 JSON，不输出推理过程。",
                    json.dumps(context, ensure_ascii=False),
                    output=RouteDecision,
                )
                if decision.action in available:
                    choice = decision.action
                if choice == "retrieve" and decision.action in {"retrieve", "finish"} and decision.query:
                    update["query"] = decision.query[:300]
            except ModelOutputError:
                # The tools and final answer can still work if just the router's reply was invalid.
                update["use_fallback_route"] = True
            except ModelError as exc:
                update["model_error"] = str(exc)
                if choice == "inspect":
                    choice = "retrieve" if "retrieve" in available else "finish"
        update["action"] = choice
        return update

    def retrieve(state):
        req = state["request"]
        if state.get("score", {}).get("assessment_id"):
            demo = state["score"]["demonstration"]
            focus = demo.get("focus") or "动作配合"
            try:
                sources = library.search_text(f"{demo['action']} {focus} 动作要领", 8, form=demo["action"], teaching_only=True)
            except (OSError, sqlite3.Error, RuntimeError):
                logging.getLogger(__name__).exception("无法读取跟练教学段落")
                sources = []
            sources = practice_passages(demo, sources)
            tip = practice_teaching_tip(model, demo, sources, not re.search(r"[\u3400-\u9fff]", req.question))
            result = state["score"] | {"demonstration": demo | {"teaching_tip": tip}} if tip else state["score"]
            return {"tools": [*state["tools"], "retrieve"], "sources": sources, "score": result}
        if "attachment_query" in state:
            if library.text_library or library.course_path or state.get("subject_picture") or SIMILAR_MEDIA.search(req.question):
                exact = state.get("matching_figures", [])
                focus = req.question
                used = [*state["tools"], "retrieve"]
                if only_similar_media(req.question) and "inspect" not in used:
                    used.append("inspect")
                if req.history and (is_lesson_followup(focus) or RESEMBLANCE_FOLLOWUP.search(focus)):
                    focus += " " + req.history[-1].answer
                try:
                    sources = match_attachment(
                        library, model, state["asset"], state["attachment_query"], state.get("visual", ""), exact,
                        focus=focus, subject_picture=state.get("subject_picture")
                    )
                except ModelError as exc:
                    return {"tools": used,
                            "sources": [] if SIMILAR_MEDIA.search(req.question) else exact, "model_error": str(exc)}
                return {"tools": used, "sources": sources}
            sources = state.get("matching_figures") or library.search(
                state["attachment_query"], state["asset"]["id"], limit=3
            )
            sources = [
                s
                for s in sources
                if not isinstance(s, Source) or s.id != state["asset"]["id"]
            ]
            return {"tools": state["tools"] + ["retrieve"], "sources": sources}
        expansion = " ".join([state.get("query", ""), state.get("visual", "")])
        practice_id = state["asset"]["id"] if state["asset"] else None
        sources = library.search(
            state.get("search_text", req.question), practice_id, expansion=expansion
        )
        return dict(tools=state["tools"] + ["retrieve"], sources=sources)

    def inspect(state):
        update = {"tools": state["tools"] + ["inspect"]}
        if state.get("model_error"):
            return update
        images = attachment_images(library, state["asset"])
        if not state.get("score"):
            update["attachment_query"] = ""
            prompt = (
                "看用户这次指定的照片或视频抽帧，用提问者的语言回答。先独立看清主体，填写 person_visible。"
                "问题里提到人并不能证明图中有人。没有可辨认的人时，直接描述实际物体，search_terms 留空。"
                "description 只用一句话直接点明主体正在做什么。"
                "正文只描述人物和动作，省去辨认步骤、资料名称和页码。"
                "依据另外写在 visible_features 中，每项只写一个能清楚看出的整体姿态、物体或四肢位置，最多三项。"
                "没有人时就描述实际可见的物体或场景。对于只问在做什么的读者，挑最明显的动作说明即可。"
                "一张静态照片只说明这一刻。正式招式不确定时，说明能认出的动作。"
                "不能凭文件名猜，也不要给分、判断规范性或凭空编动作的前后变化。"
                "search_terms 用简短中文列出可区分姿势的动作线索，即使问题是英文也提供中文检索词。"
                "从刚写的可见特征里选步型和手脚位置作检索词，保留确实可见的部位和方向，用空格分开。"
                "人数和场地不作检索词。看不清或与太极无关时留空。只在有依据时加入招式名。"
            )
            question = state["request"].question
            select_person = state["asset"]["kind"] == "image" and SUBJECT.search(question)
            if select_person:
                prompt += "只描述问题指定的人。能清楚定位他时填写 subject_box，包含可见手脚。若指代不清就留空。"
            if state.get("prior_visual") and (is_lesson_followup(question) or RESEMBLANCE_FOLLOWUP.search(question)):
                prompt += "上次观察仅供理解指代。请重新按本轮画面回答。"
                question += "\n上次对同一附件的观察\n" + state["prior_visual"]
            if not re.search(r"[\u3400-\u9fff]", state["request"].question):
                prompt += " Write description and visible_features entirely in English. Only search_terms should be in Chinese."
            if state.get("matching_figures"):
                headings = list(
                    dict.fromkeys(p.heading for p in state["matching_figures"])
                )
                question += (
                    "\n\n知识库中与本图文件内容完全相同的配图，其课件页题为："
                    + "、".join(headings)
                )
                prompt += (
                    "若只有一个课件页题，第一句说出该招式的名称；再用自己的话说明图片上实际可见的姿势。"
                    "若有多个不同页题，只说明能从图上识别的部分。不要估计转身角度或补写图中没有的动作。"
                )
            try:
                observation = model.chat(
                    prompt,
                    question,
                    images,
                    output=SubjectObservation if select_person else AttachmentObservation,
                    max_tokens=700,
                )
                update.update(
                    visual=observation.as_text(state["request"].question),
                    visible_features=observation.visible_features,
                    attachment_query=observation.search_terms.strip() if observation.person_visible else "",
                )
                if select_person and observation.person_visible and images:
                    crop = person_crop(images[0][1], observation.subject_box)
                    if crop is not None:
                        update["subject_picture"] = crop
                if not update["attachment_query"] and SIMILAR_MEDIA.search(state["request"].question):
                    update["attachment_query"] = observation.description
            except ModelOutputError:
                try:
                    update["visual"] = model.chat(
                        "看实际画面，用自然语言直接说主体和动作。招式不确定时只描述能看出的姿势，省去资料出处。",
                        question,
                        images,
                        max_tokens=550,
                    )
                    if library.text_library:
                        update["attachment_query"] = update["visual"][:250]
                except ModelError as exc:
                    update["model_error"] = str(exc)
            except ModelError as exc:
                update["model_error"] = str(exc)
            return update
        try:
            update["visual"] = model.chat(
                "观察用户提交的练习。仅描述与问题有关、画面可见的手臂、腿、躯干、机位或遮挡。"
                "对单帧仅描述静态姿势，对视频注明仅观察了抽帧。不要给分，不把资料图当练习，"
                "多人时说明指代是否清楚。只有关键点或连线图时，说明画面只显示绘制的标记。",
                state["request"].question,
                images,
            )
        except ModelError as exc:
            update["model_error"] = str(exc)
        return update

    def score(state):
        try:
            req = state["request"]
            result = scoring.assessment(req.assessment_id) if req.assessment_id else scoring.check(req, state["asset"])
        except ScoringError as exc:
            result = dict(status="unavailable", reason=str(exc))
        return dict(tools=state["tools"] + ["score"], score=result)

    def finish(state):
        req = state["request"]
        english = not re.search(r"[\u3400-\u9fff]", req.question)
        measured = score_text(state.get("score"), english)
        if "frame_pairs" in (state.get("score") or {}):
            return {"answer": measured}
        if state.get("library_review"):
            name = state["asset"]["name"]
            visual = state.get("visual") or state.get("prior_visual", "")
            scope = (f"当前看的是资料《{name}》。要判断动作是否到位，需要对照同一招式、同一阶段的标准示范。"
                     if re.search(r"[\u3400-\u9fff]", req.question) else
                     f"This is the selected library item, {name}. Judging the form requires a matching demonstration of the same phase.")
            return {"answer": "\n\n".join(filter(None, (visual, scope)))}
        if state.get("score", {}).get("status") in {"pending", "needs_practice", "no_match", "unavailable", "unsupported"}:
            return {"answer": measured}
        warning = state.get("model_error")
        if not (state["asset"] and state.get("score")):
            sources = state.get("sources", [])
            if "attachment_query" in state:
                visual = state.get("visual")
                if only_similar_media(req.question):
                    paragraphs = []
                    if warning:
                        paragraphs.append("The image comparison could not finish. Please retry." if english
                                          else "这次画面比对未完成，请重试。")
                    elif not sources:
                        paragraphs.append("I couldn't identify a matching reference image." if english
                                          else "这次没有找到动作相近的参考画面。")
                    else:
                        source = sources[0]
                        if isinstance(source, Source) and source.shared_pose:
                            paragraphs = [source.shared_pose.rstrip(".。") + ("." if english else "。")]
                        else:
                            paragraphs.append("The closest reference is shown below." if english
                                              else "下方是动作最接近的参考画面。")
                        if isinstance(source, Source) and source.ms is not None:
                            if source.interval_ms:
                                start, end = (v / 1000 for v in source.interval_ms)
                                paragraphs.append(f"Compare the clip at {start:.1f}–{end:.1f} seconds." if english
                                                  else f"可以对照视频约 {start:.1f} 至 {end:.1f} 秒的动作。")
                            else:
                                paragraphs.append(f"The frame is at {source.ms / 1000:.1f} seconds." if english
                                                  else f"对应视频约 {source.ms / 1000:.1f} 秒处。")
                    return {"answer": "\n\n".join(paragraphs), "model_error": warning or ""}
                if not visual:
                    unavailable = (
                        "Qwen could not read this attachment. Please retry."
                        if english
                        else "Qwen 暂时无法读取这次上传的画面，请重试。"
                    )
                    return {"answer": unavailable, "model_error": warning or ""}
                if "retrieve" in state["tools"] and (
                    library.text_library or state.get("subject_picture") or (library.course_path and not state.get("matching_figures"))
                ):
                    return describe_match(model, library, state, english)
                if state.get("matching_figures") and requests_locations(req.question):
                    citations = "".join(
                        (
                            f" ({p.heading}, p. {p.page})"
                            if english
                            else f"（{p.heading}，第 {p.page} 页）"
                        )
                        + f"[{i}]"
                        for i, p in enumerate(sources, 1)
                    )
                    visual += citations
                if not re.search(
                    r"步骤|教程|怎么做|怎么练|如何练|配合|要点|建议|细讲|详细|讲解|为什么|"
                    r"教材|课件|资料|知识库|对照|对比|区别|explain|how (?:to|do)|tips?|library|compare",
                    req.question,
                    re.IGNORECASE,
                ):
                    return {
                        "answer": visual,
                        "sources": state.get("matching_figures", []),
                        "model_error": warning or "",
                    }
                if sources and not warning:
                    try:
                        note = write_knowledge_answer(
                            model,
                            library,
                            sources,
                            req.question,
                            state["attachment_query"],
                            observation=visual,
                        )
                    except ModelError as exc:
                        note, warning = "", str(exc)
                    if note:
                        return {
                            "answer": f"{visual}\n\n{note}",
                            "model_error": "",
                        }
                return {
                    "answer": visual,
                    "sources": state.get("matching_figures", []),
                    "model_error": warning or "",
                }
            if not sources:
                missing = (
                    "I couldn't find a match. Try a movement name or describe the pose."
                    if english
                    else "暂时没有找到相符的内容。可以补充招式名称，或描述一下动作。"
                )
                return {"answer": measured or missing, "model_error": warning or ""}
            if original := original_pages(sources, req.question):
                return {"answer": original, "model_error": ""}
            if order := sequence_answer(req.question, sources):
                return {"answer": order, "model_error": ""}
            answer = ""
            if not warning:
                try:
                    answer = write_knowledge_answer(
                        model, library, sources, req.question, state.get("query", "")
                    )
                except ModelError as exc:
                    warning = str(exc)
            if not answer:
                answer = (
                    "Related material was found. Qwen could not generate a verified explanation. "
                    "You can retry or open the sources below."
                    if english
                    else "找到了相关资料，但 Qwen 暂未生成可核实的讲解。可以重试，或打开下方的资料来源。"
                )
            return {
                "answer": "\n\n".join(filter(None, (measured, answer))),
                "model_error": warning or "",
            }

        facts, options = feedback_evidence(
            state["score"], state["asset"]["kind"], english
        )
        compared = state["score"]["status"] in {"scored", "partial"}
        parts = []
        if not warning:
            evidence = {
                "question": req.question,
                "previous_questions": [turn.question for turn in req.history],
                "algorithm": measured,
                "interpretations": dict(enumerate(facts, 1)),
                "review_options": {
                    i: item.model_dump() for i, item in enumerate(options, 1)
                },
            }
            instructions = (
                "你是太极练习助手，用提问者的语言解读这一次练习。summary 写一至三句连贯的解释，"
                "直接回答用户的问题，把相关的测量联系起来，说清为什么先复查某个环节。每个数组元素写一句。"
                "分项和测量明细会另列，只引用解释所需的数值，每句提供新的信息。"
                "只用 algorithm、interpretations 和 review_options 提供的依据。保留单位和左右方向。"
                "不要推断测量没有提供的原因、受力、标准角度、趋势或合格线。"
                "JSON 的 explanation 从 interpretations 选择编号，覆盖可评范围、重点部位及相应时段。"
                "用户要求详细解释时，保留与问题相关的分项及偏差依据。suggestions 从 review_options "
                "选择一至三项最有用的练习和复查步骤，优先使用与本次偏差匹配的专家建议。"
            )
            if not compared:
                instructions += (
                    "本次没有可判定规范性的示范对照。只解释看到的测量差异与复查方法，"
                    "不把左右差异或抽帧间的角度变化定性为异常或动作错误。"
                )
            try:
                answer = model.chat(
                    instructions,
                    json.dumps(evidence, ensure_ascii=False),
                    output=PracticeFeedback,
                    max_tokens=2048,
                )
                verified = checked_summary(
                    model, answer.summary, measured, facts, options, compared=compared
                )
                parts.append(answer.as_text(facts, options, english, verified))
            except ModelError as exc:
                warning = str(exc)
        if warning:
            fallback = PracticeFeedback(
                summary=[facts[0]],
                explanation=list(range(1, min(len(facts), 4) + 1)),
                suggestions=[1],
            )
            parts.append(fallback.as_text(facts, options, english))
        if measured:
            title = "Assessment measurements" if english else "测量明细"
            parts.append(f"### {title}\n\n{measured}")
        if state.get("prior_visual") and state["score"]["status"] in {"needs_reference", "static"}:
            label = "Earlier observation from this attachment" if english else "刚才同一段视频的抽帧" if state["asset"]["kind"] == "video" else "刚才同一张照片"
            parts.append(f"**{label}**\n\n{state['prior_visual']}")
        return {"answer": "\n\n".join(parts), "model_error": warning or ""}

    graph = StateGraph(State)
    for name, node in (
        ("route", route),
        ("plan", plan),
        ("retrieve", retrieve),
        ("inspect", inspect),
        ("score_tool", score),
        ("finish", finish),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route", lambda s: s["action"], {"reply": END, "knowledge": "plan", "attachment": "inspect",
                                        "image_search": "retrieve", "score": "score_tool"}
    )
    graph.add_conditional_edges(
        "plan",
        lambda s: s["action"],
        {
            "retrieve": "retrieve",
            "inspect": "inspect",
            "finish": "finish",
        },
    )
    for node in ("retrieve", "inspect", "score_tool"):
        graph.add_edge(node, "plan")
    graph.add_edge("finish", END)
    return graph.compile()
