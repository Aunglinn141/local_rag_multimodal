"""Ground practice explanations and next steps in the independent assessment."""

import json
import re

from .contracts import PracticeSuggestion, SupportedSentences
from .qwen import ModelError


JOINTS = {
    "左肘": "left elbow",
    "右肘": "right elbow",
    "左膝": "left knee",
    "右膝": "right knee",
}
PARTS = {
    "upper": "上肢",
    "lower": "下肢",
    "torso": "躯干",
    "trajectory": "轨迹",
    "smoothness": "连贯性",
    "geometry": "姿态几何",
    "flow": "区域光流运动",
    "rhythm": "节奏与连贯性",
}
LANDMARKS = {
    "left_elbow": ("左肩、左肘和左腕", "left shoulder, elbow and wrist"),
    "right_elbow": ("右肩、右肘和右腕", "right shoulder, elbow and wrist"),
    "left_knee": ("左髋、左膝和左踝", "left hip, knee and ankle"),
    "right_knee": ("右髋、右膝和右踝", "right hip, knee and ankle"),
}

# A single pose or unaligned samples have no comparison range. Keep evaluative
# language in the explicit scope note, outside the model's observations.
FORM_VERDICT = re.compile(
    r"异常|異常|正常|规范|規範|标准|標準|达标|合格|错误|錯誤|不正确|不正確|"
    r"过度|過度|过于|過於|[过過偏太][大小深浅高低直弯]|不足|失衡|偏差|"
    r"\b(?:abnormal\w*|normal\w*|incorrect\w*|correct\w*|improper\w*|proper\w*|"
    r"fault\w*|mistake\w*|excessive\w*|insufficient\w*|too (?:high|low|deep|shallow|bent|straight))\b",
    re.IGNORECASE,
)


def checked_summary(model, sentences, measured, facts, steps, *, compared):
    """Only publish generated claims supported by the current assessment."""
    evidence = "\n".join([measured, *facts, *(f"{s.action} {s.check}" for s in steps)])

    def numbers(text):
        return {float(n) for n in re.findall(r"[0-9]+(?:\.[0-9]+)?", text)}

    observed = numbers(evidence)
    candidates = [
        sentence
        for sentence in sentences
        if numbers(sentence) <= observed
        and (compared or not FORM_VERDICT.search(sentence))
    ]
    if not candidates:
        return []
    try:
        result = model.chat(
            "核对本次评分解读。逐句核对 candidates 与 evidence。仅在该句所有判断"
            "（包括具体部位、数值、单位、方向、因果与建议）都得到 evidence 支持时保留编号。"
            "把常识当成本人的测量、擅自定级或推断受力的句子都应去掉。没有示范对照时，"
            "只保留对画面和测量的描述。两侧角度不同、两帧角度变化都不能说明动作有问题。"
            "只返回 supported 编号数组，可为空。",
            json.dumps(
                {"evidence": evidence, "candidates": dict(enumerate(candidates, 1))},
                ensure_ascii=False,
            ),
            output=SupportedSentences,
            max_tokens=160,
        )
    except ModelError:
        return []
    supported = [s for i, s in enumerate(candidates, 1) if i in result.supported]
    if supported and not compared:
        supported.insert(0, facts[0])
    return supported


def feedback_evidence(report, kind, english=False):
    facts, steps = [], []
    status = report["status"]

    def note(zh, en):
        facts.append(en if english else zh)

    def step(zh, en):
        action, check = en if english else zh
        steps.append(PracticeSuggestion(action=action, check=check))

    if status == "unavailable":
        note(
            "本轮未收到评分服务的测量结果，当前没有可解释的角度或匹配分。",
            "The scoring service did not return measurements for this turn, so angles and match scores are unavailable.",
        )
        step(
            (
                "恢复独立评分服务后，重新提交同一份练习。",
                "确认报告已返回本次测量，再查看对应的分项或时间点。",
            ),
            (
                "Restore the independent assessment service and resubmit the same practice.",
                "Check that measurements were returned before reviewing components or intervals.",
            ),
        )
        return facts, steps
    if status == "static" and not report.get("angles_deg"):
        note(
            "这一帧没有足够稳定的关节点用于量角，无法可靠比较肘或膝的开合。可以重新拍摄清楚的全身画面。",
            "This frame did not yield sufficiently stable joint markers to measure elbow or knee angles. A clear full-body recording supplies the missing evidence.",
        )
    elif status == "static":
        note(
            "照片记录的是一个瞬间。肘、膝读数是相机平面里的夹角，要判断是否符合这招的要求，还需要同一动作阶段、同方向的示范。",
            "A photo shows one instant. Elbow and knee readings are angles in the camera plane. Judging the form requires a demonstration of the same movement, phase and direction.",
        )
        angles = report.get("angles_deg") or {}
        for joint in ("肘", "膝"):
            left, right = "左" + joint, "右" + joint
            if left in angles and right in angles:
                difference = abs(angles[left] - angles[right])
                note(
                    f"这一帧的{left}为 {angles[left]:g}°，{right}为 {angles[right]:g}°，两侧相差 {difference:.1f}°。可以在示范的同一帧复核两侧各自的开合，左右承担不同动作时本来就可能不对称。",
                    f"The {JOINTS[left]} measures {angles[left]:g}° and the {JOINTS[right]} {angles[right]:g}°, a difference of {difference:.1f}°. Compare each side with its counterpart in the same demonstration frame. The two sides can have different roles in the movement.",
                )
    elif status == "needs_reference":
        note(
            "当前只有练习录像的抽帧测量。每个时间点描述当时可见的姿态，判断整段顺序、节奏和匹配程度需要同套路的示范。",
            "The measurements describe individual sampled moments. A demonstration of the same routine is needed to compare the sequence, timing and overall match.",
        )
        samples = [s for s in report.get("samples", []) if s.get("angles_deg")]
        for joint, name in JOINTS.items():
            observed = [
                (s["time_ms"] / 1000, s["angles_deg"][joint])
                for s in samples
                if joint in s["angles_deg"]
            ]
            if len(observed) < 2:
                continue
            low_at, low = min(observed, key=lambda item: item[1])
            high_at, high = max(observed, key=lambda item: item[1])
            if high > low:
                note(
                    f"{len(observed)} 个抽帧测到了{joint}。其中 {low_at:.2f} 秒为 {low:g}°，{high_at:.2f} 秒为 {high:g}°。这两个画面能用来对照关节的开合，帧间过渡要回到原视频查看。",
                    f"The {name} was measurable in {len(observed)} sampled frames, ranging from {low:g}° at {low_at:.2f} s to {high:g}° at {high_at:.2f} s. Compare those two poses and use the original video to see the transition.",
                )
        if samples:
            sample = samples[0]
            at = sample["time_ms"] / 1000
            joints = "、".join(sample["angles_deg"])
            names = ", ".join(JOINTS.get(k, k) for k in sample["angles_deg"])
            step(
                (
                    f"在练习 {at:.2f} 秒暂停，先核对{joints}的标记是否落在同一人身上。",
                    "重拍时保持方向和机位一致，再在同一动作阶段对照这些关节的位置。",
                ),
                (
                    f"Pause at {at:.2f} s and check the tracking markers for {names} on the same person.",
                    "Record from the same angle and compare those joints at the same movement phase.",
                ),
            )
        step(
            (
                "在同一聊天中重新分析这段录像，让系统自动匹配示范。",
                "查看并排的动作图片，比较标出的关节。",
            ),
            (
                "Run the comparison in this chat to match a demonstration automatically.",
                "Compare the highlighted joint in the paired pictures.",
            ),
        )
    elif status in {"scored", "partial"}:
        if status == "scored":
            note(
                "整段匹配分衡量这次练习与所选示范在可评画面中的接近程度。分项和标记时段可以帮助定位差异，单凭总分不能给动作定级。",
                "The overall score measures similarity to the chosen demonstration over the assessable recording. The component scores and marked intervals locate differences that the total alone cannot explain.",
            )
        else:
            note(
                "本次只有部分证据可比。下面的分项或片段分只适用于报告标明的范围，未观测到的部分不能从这些分数推算。",
                "Only part of this practice was comparable. The reported scores describe the measured components or intervals. They do not establish a score for the missing portions.",
            )
        parts = {
            k: v
            for k, v in report.get("subscores", {}).items()
            if k in PARTS and v is not None
        }
        if parts and min(parts.values()) < max(parts.values()):
            low, high = min(parts, key=parts.get), max(parts, key=parts.get)
            note(
                f"在可比项目中，{PARTS[low]}为 {parts[low]:g} 分，{PARTS[high]}为 {parts[high]:g} 分。前者与本次示范的匹配程度较低，可以优先检查对应画面。",
                f"Among comparable components, {low} scores {parts[low]:g} and {high} scores {parts[high]:g}. The lower-scoring component is a useful place to start reviewing this particular reference match.",
            )
    else:
        note(
            "本次没有足够的评分证据给出整段结论。可以先补全可见的练习画面，再进行同一动作阶段的对照。",
            "The available scoring evidence does not establish an overall result. A clear recording will allow a comparison at the same movement phase.",
        )

    for rule in report.get("expert_feedback", [])[:3]:
        at, ref = rule["start_ms"] / 1000, rule["reference_key_ms"] / 1000
        step(
            (
                f"{at:.2f} 秒处，{rule['advice']}（{rule['source']}）。",
                f"下次回放时，用示范 {ref:.2f} 秒的对应帧复核。",
            ),
            (
                f"At {at:.2f} s, the matched guidance from {rule['source']} is “{rule['advice']}”.",
                f"Check against the reference frame at {ref:.2f} s.",
            ),
        )
    demo = report.get("demonstration") or {}
    if demo.get("phase") is not None and status in {"scored", "partial"}:
        action, phase, focus = demo["action"], demo["phase"], demo.get("focus")
        step(
            (
                f"播放下方《{action}》第 {phase} 段的示范，按示范的顺序跟练一遍。",
                f"慢放时对照{focus}，再按原速连起来。" if focus else "慢放看清手脚动作的先后，再按原速连起来。",
            ),
            (
                f"Play the demonstration of {action}, phase {phase}, below and follow its sequence.",
                f"Use slow playback to compare {focus}, then repeat at normal speed."
                if focus else "Watch the order of the hand and foot movements in slow playback, then repeat at normal speed.",
            ),
        )
    for event in report.get("events", [])[:3]:
        start, end = event["start_ms"] / 1000, event["end_ms"] / 1000
        span = f"{start:.2f}–{end:.2f}"
        ref = event.get("reference_key_ms")
        ref_zh = (
            f"示范 {ref / 1000:.2f} 秒的画面" if ref is not None else "示范的对应画面"
        )
        ref_en = (
            f"the reference at {ref / 1000:.2f} s"
            if ref is not None
            else "the corresponding reference frame"
        )
        joint = event.get("body_part")
        points = LANDMARKS.get(joint)
        focus_zh = f"沿{points[0]}核对两帧中的关节位置。" if points else ""
        focus_en = f" Compare the positions of the {points[1]}." if points else ""
        observed, boundary = event.get("observed"), event.get("reference")
        if (
            points
            and event.get("metric") == joint
            and event.get("unit") == "deg"
            and (observed is not None and boundary is not None and observed != boundary)
        ):
            name = joint.replace("_", " ")
            zh_name = next((zh for zh, en in JOINTS.items() if en == name), name)
            change = "舒展一点" if observed < boundary else "弯曲一点"
            cue = "open" if observed < boundary else "bend"
            focus_zh += f"确认两帧处于同一动作阶段后，放慢重练，试着把{zh_name}{change}，再接上后续动作。"
            focus_en += f" Once the phases match, repeat slowly, try to {cue} the {name} a little more, then continue into the next movement."
        note(
            f"报告在 {span} 秒标出「{event['feedback']}」，持续约 {end - start:.2f} 秒。这个记录定位了值得回放的片段，参考边界描述的是这段示范的范围。",
            f"The report flags “{event['feedback']}” at {span} s, lasting about {end - start:.2f} s. This locates the comparison in the recording. A reference boundary describes this demonstration.",
        )
        step(
            (
                f"慢放练习 {span} 秒，与{ref_zh}对齐，暂停核对「{event['feedback']}」。{focus_zh}",
                "用同一机位和方向重练这段，再对齐回放，看同一处差异是否仍出现、持续了多久。",
            ),
            (
                f"Slow down {span} s of the practice and pause alongside {ref_en} to inspect the flagged difference.{focus_en}",
                "Repeat the segment from the same camera position and direction. Align the recordings and check whether the same difference recurs and for how long.",
            ),
        )

    if kind == "image":
        angles = report.get("angles_deg") or {}
        if angles:
            step(
                (
                    f"把这张定格照片与同招式、同方向、同机位的示范帧并排，先观察{'、'.join(angles)}的位置。",
                    "下一次在相同动作阶段暂停，核对同侧关节在两张画面中的相对位置。",
                ),
                (
                    "Place the photo beside a demonstration frame of the same movement, direction and camera view.",
                    "Pause at the same phase next time and compare the positions of the corresponding joints.",
                ),
            )
        step(
            (
                "用固定机位补录这段完整动作，让同一个人的肩、肘、手腕、髋、膝和脚都清楚入镜。",
                "回放时检查手脚是否被遮挡，以及相邻画面能否连续看清同一人的动作。",
            ),
            (
                "Record the complete movement with a fixed camera, keeping the same person's shoulders, elbows, wrists, hips, knees and feet visible.",
                "On playback, check for occlusion and whether the same person remains visible through the movement.",
            ),
        )
    elif not steps:
        step(
            (
                "用固定机位和相同方向重录这段动作，保留起止动作和完整的手脚轨迹。",
                "将两次录像按动作阶段对齐，复查报告中的可比分项。",
            ),
            (
                "Record the segment again from the same view and direction, including its beginning and end.",
                "Align the two recordings by movement phase and review the comparable components.",
            ),
        )
    return facts, steps
