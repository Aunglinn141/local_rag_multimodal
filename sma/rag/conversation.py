"""Keep each chat's selected media and recent dialogue across requests and restarts."""

import json
import re
from contextlib import closing
from uuid import uuid4

from .contracts import Comparison, PreviousTurn
from .intent import SUBJECT, requests_assessment
from .retrieval import is_lesson_followup
from .scoring import ScoringError


class ConversationMemory:
    def __init__(self, library):
        self.connect = library.connect
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS chat_turn(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, chat TEXT NOT NULL, turn TEXT NOT NULL,
                    question TEXT NOT NULL, media TEXT NOT NULL DEFAULT '{}', report TEXT,
                    answer TEXT NOT NULL DEFAULT '', observation TEXT NOT NULL DEFAULT '',
                    sources TEXT NOT NULL DEFAULT '[]', revision INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(chat,turn));
                CREATE INDEX IF NOT EXISTS chat_turn_order ON chat_turn(chat,seq);
            """)

    def begin(self, request):
        if not request.conversation_id:
            return request, None, ""
        chat, turn = request.conversation_id, request.turn_id or uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT * FROM chat_turn WHERE chat=? AND turn=?", (chat, turn)
            ).fetchone()
            if existing and existing["question"] != request.question:
                raise ScoringError("这条消息编号已经用于另一个问题", 409)
            previous = (
                existing
                or db.execute(
                    "SELECT * FROM chat_turn WHERE chat=? ORDER BY seq DESC LIMIT 1",
                    (chat,),
                ).fetchone()
            )
            media = json.loads(previous["media"]) if previous else {}
            report = previous["report"] if previous else None
            if request.clear_attachment or request.assessment_id:
                media, report = {}, request.assessment_id
            elif request.practice_id or request.library_media_id:
                key = "practice_id" if request.practice_id else "library_media_id"
                ident = request.practice_id or request.library_media_id
                asset = db.execute(
                    "SELECT scope FROM asset WHERE id=?", (ident,)
                ).fetchone()
                if not asset or (asset[0] == "practice") != bool(request.practice_id):
                    raise KeyError("对话选中的附件不存在")
                if media.get(key) != ident:
                    media, report = {key: ident}, None
            if "comparison" in request.model_fields_set:
                comparison = (
                    request.comparison.model_dump(exclude_none=True)
                    if request.comparison
                    else None
                )
                if comparison != media.get("comparison"):
                    report = None
                if comparison:
                    media["comparison"] = comparison
                else:
                    media.pop("comparison", None)
            if media.get("comparison") and not media.get("practice_id"):
                raise ScoringError("选择评分参考需要已上传的练习视频", 422)
            encoded = json.dumps(media, ensure_ascii=False)
            if existing:
                seq, revision = existing["seq"], existing["revision"] + 1
                if (
                    media != json.loads(existing["media"])
                    or request.assessment_id
                    and report != existing["report"]
                ):
                    db.execute(
                        "UPDATE chat_turn SET answer='',observation='',sources='[]' WHERE seq=?",
                        (seq,),
                    )
                db.execute(
                    "UPDATE chat_turn SET media=?,report=?,revision=? WHERE seq=?",
                    (encoded, report, revision, seq),
                )
            else:
                revision = 0
                seq = db.execute(
                    "INSERT INTO chat_turn(chat,turn,question,media,report) VALUES(?,?,?,?,?)",
                    (chat, turn, request.question, encoded, report),
                ).lastrowid
            history = request.history or self.history(db, chat, seq)
            prior_visual = ""
            attachment = media.get("practice_id") or media.get("library_media_id")
            if attachment and not SUBJECT.search(request.question):
                key = "practice_id" if media.get("practice_id") else "library_media_id"
                observed = db.execute(
                    """SELECT question,observation FROM chat_turn WHERE chat=? AND seq<?
                                         AND observation!='' AND json_extract(media,?)=? ORDER BY seq DESC LIMIT 4""",
                    (chat, seq, "$." + key, attachment),
                )
                prior_visual = next(
                    (
                        r["observation"]
                        for r in observed
                        if not SUBJECT.search(r["question"])
                    ),
                    "",
                )

        data = dict(
            history=history,
            practice_id=media.get("practice_id"),
            library_media_id=media.get("library_media_id"),
            comparison=Comparison.model_validate(media["comparison"])
            if media.get("comparison")
            else None,
        )
        about_score = requests_assessment(request.question)
        report_followup = bool(
            re.search(
                r"报告|得分|分数|扣分|评分结果|\b(?:score|grade|report)\b",
                request.question,
                re.I,
            )
        )
        if request.assessment_id or (
            report
            and not request.task_id
            and (
                (
                    about_score
                    and report_followup
                    and not re.search(
                        r"重新|重评|rescore|regrade", request.question, re.I
                    )
                )
                or (not media and (about_score or is_lesson_followup(request.question)))
                or (
                    history
                    and is_lesson_followup(request.question)
                    and history[-1].attachment_id == attachment
                    and requests_assessment(history[-1].question)
                )
            )
        ):
            data.update(
                assessment_id=report,
                practice_id=None,
                library_media_id=None,
                comparison=None,
            )
        return request.model_copy(update=data), (seq, revision), prior_visual

    @staticmethod
    def history(db, chat, seq):
        rows = db.execute(
            """SELECT * FROM chat_turn WHERE chat=? AND seq<? AND (answer!='' OR observation!='')
                             ORDER BY seq DESC LIMIT 4""",
            (chat, seq),
        )
        turns = []
        remaining = 3600
        for row in rows:
            question = row["question"][: min(700, remaining)]
            answer = (row["answer"] or row["observation"])[
                : min(1100, remaining - len(question))
            ]
            if not question or not answer:
                break
            media = json.loads(row["media"])
            turns.append(
                PreviousTurn(
                    question=question,
                    answer=answer,
                    sources=json.loads(row["sources"]),
                    attachment_id=media.get("practice_id")
                    or media.get("library_media_id"),
                    observation=row["observation"],
                )
            )
            remaining -= len(question) + len(answer)
        return turns[::-1]

    def remember(self, handle, *, observation=None, result=None, report=None):
        if handle is None:
            return
        answer = sources = None
        if result:
            answer = result["answer"][:1100]
            report = (result.get("assessment") or {}).get("assessment_id") or report
            citations = []
            for source in result["sources"]:
                if source["kind"] in {"text", "page"}:
                    page = source.get("page")
                    citations.append(
                        dict(
                            kind=source["kind"],
                            title=(source.get("title") or "")[:200],
                            page=page if isinstance(page, int) and page > 0 else None,
                        )
                    )
                    if len(citations) == 8:
                        break
            sources = json.dumps(citations, ensure_ascii=False)
        with closing(self.connect()) as db, db:
            db.execute(
                """UPDATE chat_turn SET answer=coalesce(?,answer),observation=coalesce(?,observation),
                          sources=coalesce(?,sources),report=coalesce(?,report) WHERE seq=? AND revision=?""",
                (
                    answer,
                    observation[:550] if observation else None,
                    sources,
                    report,
                    *handle,
                ),
            )

    def forget(self, chat):
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM chat_turn WHERE chat=?", (chat,))
