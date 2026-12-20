import re
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    field_validator,
    model_validator,
)


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


Id = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]
ChatKey = Annotated[str, StringConstraints(min_length=1, max_length=96, pattern=r"^[a-zA-Z0-9_-]+$")]


class Comparison(RequestModel):
    reference_id: Id
    version: int = Field(ge=1)
    action_id: str = Field(min_length=1, max_length=100)
    view: Literal["front", "side", "back"]
    side: Literal["left", "right", "neutral"]
    repeat_of: Id | None = None


class PreviousSource(RequestModel):
    kind: Literal["page", "text"]
    title: str = Field(default="", max_length=200)
    page: int | None = Field(default=None, ge=1)


class PreviousTurn(RequestModel):
    question: str = Field(min_length=1, max_length=700)
    answer: str = Field(min_length=1, max_length=1100)
    sources: list[PreviousSource] = Field(default_factory=list, max_length=8)
    attachment_id: Id | None = None
    observation: str = Field(default="", max_length=550)


class Question(RequestModel):
    question: str = Field(min_length=1, max_length=1800)
    conversation_id: ChatKey | None = None
    turn_id: ChatKey | None = None
    clear_attachment: bool = False
    practice_id: Id | None = None
    library_media_id: Id | None = None
    comparison: Comparison | None = None
    task_id: Id | None = None
    assessment_id: Id | None = None
    history: list[PreviousTurn] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def single_attachment(self):
        if self.turn_id and not self.conversation_id:
            raise ValueError("指定消息编号时需要对话编号")
        if self.clear_attachment and (self.practice_id or self.library_media_id or self.comparison or self.task_id or self.assessment_id):
            raise ValueError("移除附件不能同时指定练习或报告")
        if self.practice_id and self.library_media_id:
            raise ValueError("一轮提问只能指定一个附件")
        if self.assessment_id and (self.practice_id or self.library_media_id or self.comparison or self.task_id):
            raise ValueError("打开已有报告时只能指定该报告")
        return self


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AttachmentObservation(RequestModel):
    person_visible: StrictBool = Field(description="画面中能辨认出正在活动或摆姿势的人物（含人物插图）")
    description: Text = Field(description="一句话直接回答用户所问")
    visible_features: list[Text] = Field(
        max_length=3, description="能从画面清楚辨认的依据，每项只写一个独立事实"
    )
    search_terms: str = Field(
        max_length=250, description="与太极资料有关的可见动作关键词。无关或看不清时留空"
    )

    def as_text(self, question: str) -> str:
        features = self.visible_features
        detail_requested = re.search(
            r"手|脚尖|脚趾|角度|hand|finger|toe|angle", question, re.IGNORECASE
        )
        if not detail_requested:
            # Small hand shapes and precise angles are unreliable evidence for identifying a whole pose.
            features = [
                item
                for item in features
                if not re.search(
                    r"脚尖|脚趾|掌心|手心|手指|握拳|抱拳|\d\s*[度°]|\b(?:toes?|fists?|degrees?)\b",
                    item,
                    re.IGNORECASE,
                )
            ]
        chinese = bool(re.search(r"[\u3400-\u9fff]", question))
        answer = self.description
        describe = re.search(
            r"姿态细节|画面细节|详细描述|仔细描述|describe|in detail",
            question,
            re.IGNORECASE,
        )
        limit = 2 if detail_requested or describe else 1
        for item in list(dict.fromkeys(features))[:limit]:
            if item.rstrip("。.!！") in answer:
                continue
            if not answer.endswith(("。", ".", "!", "！", "？", "?")):
                answer += "。" if chinese else "."
            answer += item if chinese else " " + item
        if chinese:
            answer = re.sub(r"(?<=[\u3400-\u9fff]) +(?=[左右双两][臂手腿脚膝肘掌肩])", "，", answer)
        return answer


class SubjectObservation(AttachmentObservation):
    subject_box: list[int] | None = Field(default=None, max_length=4,
                                          description="目标人物的左、上、右、下边界，均为0到1000的整数。")


class RouteDecision(RequestModel):
    action: Literal["retrieve", "inspect", "finish"]
    query: str


class CaptionTranslations(RequestModel):
    zh: Text = Field(description="画面可见内容的中文描述")
    en: Text = Field(description="同一描述的英文翻译")


class FrameCaption(RequestModel):
    caption: Text
    relevant: StrictBool

    @field_validator(
        "caption", mode="before", json_schema_input_type=CaptionTranslations
    )
    @classmethod
    def join_translations(cls, value):
        # Store both languages in the searchable text column. Older compatible
        # servers may already return this as a single bilingual string.
        if isinstance(value, dict):
            pair = CaptionTranslations.model_validate(value)
            return f"{pair.zh} {pair.en}"
        return value


class PracticeSuggestion(RequestModel):
    action: Text = Field(description="结合本次观测，给出一个具体练习或补拍步骤")
    check: Text = Field(description="说明下次回放时如何核对这项建议")


class TeachingTip(RequestModel):
    text: str = Field(min_length=1, max_length=160)
    source: int = Field(ge=1)


class PracticeFeedback(RequestModel):
    summary: list[Text] = Field(
        min_length=1,
        max_length=3,
        description="用提问者的语言写一至三句解读，每项一句，只解释证据能支持的结论",
    )
    explanation: list[Annotated[int, Field(ge=1)]] = Field(
        min_length=1,
        max_length=4,
        description="按与本轮问题的相关性选择 interpretations 中的解释编号",
    )
    suggestions: list[Annotated[int, Field(ge=1)]] = Field(
        min_length=1,
        max_length=3,
        description="按优先级选择本次 review_options 中的一至三个编号",
    )

    def as_text(self, facts, options, english=False, summary=()):
        paragraphs = summary
        if not paragraphs:
            # A rejected or unavailable summary still gets report-specific explanations.
            selected_facts = [
                n for n in dict.fromkeys([1, *self.explanation]) if 1 <= n <= len(facts)
            ]
            if len(selected_facts) == 1 and len(facts) > 1:
                selected_facts.append(2)
            paragraphs = [facts[n - 1] for n in selected_facts]
        detail = "\n\n".join(dict.fromkeys(paragraphs))
        selected = [
            n for n in dict.fromkeys(self.suggestions) if 1 <= n <= len(options)
        ]
        steps = []
        for i, n in enumerate(selected or [1], 1):
            item = options[n - 1]
            separator = " " if english else ""
            steps.append(f"{i}. {item.action}{separator}{item.check}")
        explanation, suggestions = (
            ("Result interpretation", "Practice suggestions")
            if english
            else ("结果解读", "练习建议")
        )
        return f"### {explanation}\n\n{detail}\n\n### {suggestions}\n\n" + "\n".join(
            steps
        )


class SupportedSentences(RequestModel):
    supported: list[Annotated[int, Field(ge=1)]] = Field(max_length=3)
