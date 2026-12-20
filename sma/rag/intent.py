"""The current chat message is the only input that can request an assessment."""

import re
import unicodedata

SUBJECT = re.compile(
    r"(?:前|后|左|右)(?:边|面|排|方|侧|景)?(?:的)?(?:那|这)?(?:一)?(?:个|位|名)?(?:人|练习者|学员|老师|男子|女子)|"
    r"\b(?:person|man|woman) (?:in (?:the )?(?:front|back|foreground|background)|on the (?:left|right))\b",
    re.I,
)

PERSON_ACTION = re.compile(
    r"\bwhat(?:['’]s|\s+(?:is|are))?\s+(?:(?:a|the|this|that)\s+)?"
    r"(?:man|woman|person|people|child|boy|girl|he|she|they)\s+(?:is\s+|are\s+)?doing\b|"
    r"\b(?:what|which)\s+(?:action|move(?:ment)?|form|pose)\s+(?:is|are)\s+"
    r"(?:(?:the|this|that|a)\s+)?(?:man|woman|person|he|she|they)\s+(?:doing|performing|practicing|practising)\b|"
    r"(?:男人|女人|男子|女子|男生|女生|男士|女士).{0,8}(?:做什么|干什么|练什么|什么动作)",
    re.IGNORECASE,
)

RESEMBLANCE_FOLLOWUP = re.compile(
    r"(?:哪里|哪一点|哪儿)(?:相似|像)|为什么(?:说|觉得)?像|怎么(?:看出|看出来).*像|"
    r"\b(?:how (?:is|are) (?:it|they) similar|why does (?:it|this) (?:look like|resemble))\b",
    re.IGNORECASE,
)

MEDIA_NAME = re.compile(
    r"^(?:你?还记得|记不记得)(?:我)?(?:刚才|刚刚|之前|上次)?(?:上传|发)(?:过|了)?的?(?:那[个段张份])?"
    r"(?:视频|录像|图片|照片|附件|文件)(?:吗|么)?[？?。!！\s]*$|"
    r"^(?:我|刚才|刚刚|之前|上次|当前|这段|这张|这份).{0,16}?(?:视频|录像|照片|图片|文件|附件)"
    r"(?:的?(?:文件名|名字|名称)(?:是(?:什么|哪个))?|叫(?:什么|啥)(?:名字)?)[？?。!！\s]*$|"
    r"^what(?:'s| is| was) the (?:name|filename) of (?:my|the|this|that) (?:uploaded )?(?:video|photo|file|attachment)[?!.\s]*$",
    re.I,
)

SIMILAR_MEDIA = re.compile(
    r"(?:以图[搜找]图|图搜图)|(?:找|搜|有没有|哪[张段]).{0,24}(?:相似|相近|最像|类似).{0,9}(?:图|照片|视频|画面)|"
    r"(?:哪张图|哪张照片|哪段视频).{0,15}(?:相似|相近|最像)|"
    r"\b(?:similar (?:images?|pictures?|photos?|videos?|frames?)|(?:images?|pictures?|photos?|videos?) (?:like|similar to) this)\b",
    re.I,
)


def only_similar_media(question):
    return bool(SIMILAR_MEDIA.search(question) and not re.search(
        r"解释|说明|原因|为什么|要领|要点|怎么练|文本|文献|\b(?:explain|why|how|paper|text)\b", question, re.I
    ))


def asks_about_attachment(question):
    text = unicodedata.normalize("NFKC", question).strip().casefold()
    if re.search(
        r"(?:仅|只)(?:用|看|查|参考|根据).{0,6}(?:知识库|课件|教材)|(?:不要|别|忽略|不用看).{0,8}(?:附件|上传|照片|这张图)|(?:课件|教材)(?:里|上|中|的)的?(?:图|配图)|第\s*[\d一二三四五六七八九十]+\s*页",
        text,
    ):
        return False
    return bool(
        PERSON_ACTION.search(text) or SUBJECT.search(text) or RESEMBLANCE_FOLLOWUP.search(text) or SIMILAR_MEDIA.search(text) or re.search(
            r"(?:像|类似)(?:哪(?:一|个|种)?(?:式|招|动作)|什么(?:动作|招式|姿势)?(?=[？?，,。\s]|$))|"
            r"^(?:这个姿势|这个动作|这|它)?(?:看起来|是不是|有没有点)?像.{2,16}(?:吗|么|[？?])|"
            r"\b(?:what|which) (?:move(?:ment)?|pose|form) does (?:this|it|that) (?:look like|resemble)\b|"
            r"(?:这|那|本)(?:一)?(?:张|幅|段|个)?(?:照片|图片|图像|图|视频|画面|附件)|"
            r"(?:图|照片|画面|视频)(?:中|里|上)|(?:我|刚才|刚刚)上传|"
            r"(?:这|那|她|他|此人|人物|这个人|图中人).{0,10}(?:做[的着了]?什么|干[啥什嘛]|练[的着]?什么|做啥|什么(?:动作|招式|姿势)|哪个(?:动作|招式)|哪一?[式招]|叫什么)|"
            r"^(?:请问|帮我看看)?(?:这|那)(?:个)?(?:到底)?(?:是)?(?:什么|啥)[呀啊呢.!?。！？\s]*$|"
            r"^(?:请问|请|帮我看看)?(?:在做什么|什么动作|识别动作|什么招式|哪一式|看一下|描述一下)[啊吗呢呀.!?。！？\s]*$|"
            r"^(?:那|那么|刚才|他的|她的|我的)?(?:左|右|两|双)?(?:腿|膝盖|脚|手|手臂|胳膊|肘部|重心)(?:呢|是怎样的|是什么姿势|放在哪里|往哪边)[啊呀.!?。！？\s]*$|"
            r"\bwhat about (?:my |his |her |the )?(?:left |right )?(?:leg|knee|arm|elbow|hand|foot)\b|"
            r"\b(?:this|the|my|uploaded|attached)\s+(?:photo|picture|image|video|file|attachment)\b|"
            r"\bwhat(?:'s| is| are) (?:this|happening|going on|he|she|they|the person)|\bwhich (?:move|form) is this",
            text,
        )
    )


SCORE = r"(?:评分|给分|打(?:一?下|个|几|多少)?分|评(?:个|一评)分|评估|评测|测评|评价)"
TARGET = r"(?:我|他|她|这段|这个|这张|这次|这套|该动作|本人|视频里|照片里|练习者|学员)"
FORM = r"(?:规范|标准|正确|合格|到位|达标)"
VERDICT = rf"(?:(?:是否|是不是|算不算)(?:符合|达到)?{FORM}|{FORM}(?:的?(?:动作|姿势))?(?:吗|么|不|没有)|规不规范|标不标准|正不正确|合不合格|到不到位|对不对|对了吗|做得怎么样)"
EN_SCORE = r"(?:scor(?:e|es|ing)|rat(?:e|ing)|grad(?:e|ing)|assess(?:ment|ing)?|evaluat(?:e|ion|ing))"

# A request to explain a rule or to skip evaluation stays in knowledge search.
DECLINED = re.compile(
    r"(?:不要|不用|不必|无需|不需要|不想|不是要|不希望|别|先不|跳过|取消|不)"
    rf"(?:再|给|帮|为|对|在|上|你|我|他|她|这|此|个|段|张|次|套|的|练习|动作|视频|照片|进行|做|调用)*{SCORE}|"
    r"(?:不要|不用|无需|别)(?:判断|检查|评价).{0,12}(?:规范|标准|正确)|"
    r"(?:只|仅)(?:用|使用|根据|查|从|参考)知识库(?:的资料|信息|内容)?(?:回答|回复)|"
    rf"\b(?:do not|don't|no need to|without|skip|no)\s+(?:any\s+|a\s+)?{EN_SCORE}\b"
)
CONCEPT = re.compile(
    rf"{SCORE}(?:的)?(?:标准|规则|方法|流程|原理|机制|依据|意义|含义|系统|算法|功能|服务|示例|例子|要点|需要哪些)|"
    rf"(?:如何|怎么|怎样|什么是|什么叫|介绍|了解|学习).{{0,12}}{SCORE}|"
    rf"{SCORE}(?:是什么|是什么意思|怎么|如何|有什么用|是怎么)|"
    r"(?:怎样|如何|怎么)(?:判断|辨别|看出|确定)|(?:说法|理解|答案|描述|表述).{0,5}(?:对吗|正确吗|对不对)|"
    r"(?:标准|规范|正确)的?(?:姿势|姿态|动作|做法|要求|步骤|要领)(?![吗么])|"
    r"\b(?:scoring|grading|assessment|evaluation) (?:criteria|rules?|methods?|systems?|algorithms?|process)|"
    r"\b(?:which|what) (?:criteria|rules|method|rubric)\b|"
    r"\b(?:statement|claim|answer|interpretation|description|definition)\b.{0,16}\b(?:correct|right|accurate)\b|"
    r"\bhow (?:is|are|does|do you)\b.{0,24}\b(?:scored?|scoring|grading|assessed)\b|"
    rf"\bhow (?:to|do i|can i)\s+{EN_SCORE}\b|"
    r"\bhow (?:to|do i|can i|should i)\b.{0,35}\b(?:correctly|properly|correct form|proper form)\b"
)
DIRECT = re.compile(
    rf"(?:给|帮|替|为|对){TARGET}.{{0,18}}?{SCORE}|"
    rf"(?:给|为|对)(?:上传的|本次|该|此)?(?:视频|动作|练习|照片)(?:进行|做)?{SCORE}|"
    rf"(?:请|麻烦|开始|继续|重新|我想)(?:你|要|帮我|做|一次|进行|启动|调用)*{SCORE}|"
    rf"(?:请|帮我|麻烦)(?:你)?(?:给|帮|对|为)?(?:我|他|她)?{SCORE}(?:一下|这|我|他|她|$)|"
    rf"{SCORE}(?:一下)?(?:我的|他的|她的|这段|这次|这个|这套|并|一下|吧)|"
    rf"(?:给|为){TARGET}.{{0,9}}(?:一个|个)分数|"
    rf"\b{EN_SCORE}\s+(?:my|me|his|her|our|this|the (?:uploaded )?(?:video|form|movement))\b|"
    r"\b(?:check|correct) (?:my|his|her) (?:tai[- ]?chi )?(?:form|posture|technique)\b|"
    r"\bgive (?:me|him|her|this (?:video|practice)) (?:a |an )?(?:score|grade|rating)\b"
)
ASSESSMENT = re.compile(
    rf"{TARGET}.{{0,20}}(?:能得|能打|得了|值|评|得|打)(?:多少|几)分|"
    r"(?:我的|本次|这次|上次)的?(?:得分|评分结果|分数)(?:是多少|多少|怎么样|呢|$)|"
    r"(?:解释|解读|说明|分析|查看|告诉我).{0,12}(?:评分结果|评分报告|得分|分数|扣分|测量结果)|"
    rf"(?:{TARGET}|动作|姿势|姿态).{{0,18}}{VERDICT}|(?:做|练|打)得怎么样|"
    rf"{TARGET}.{{0,18}}(?:动作|姿势|练|做|打).{{0,8}}(?:对吗|有没有问题|有哪些问题|偏差)|"
    rf"{TARGET}.{{0,18}}(?:哪里|哪些|有没有|有无).{{0,6}}(?:需要调整|做错|不规范|不标准|需要改进)|"
    rf"(?:判断|检查|纠正|评估).{{0,5}}{TARGET}.{{0,12}}(?:动作|姿势|练习)|"
    r"\b(?:how (?:was|is) (?:my|his|her) form|how well did (?:i|he|she) do|how many points (?:did|would) i get)\b|"
    r"\b(?:explain|show|check|what's|what (?:is|was))\s+(?:my|his|her|our) (?:score|grade|rating)\b|"
    r"\b(?:am i|is (?:he|she)|did (?:i|he|she)|"
    r"is (?:my|his|her|this))\b.{0,55}\b(?:correct|incorrect|proper|improper|informal|right|correctly|properly|up to standard)\b"
)
SHORT = re.compile(
    rf"(?:请|可以|帮我|给个|来个)?(?:(?:太极拳?)?(?:练习|视频|动作|姿势)?{SCORE}(?:一下)?|{VERDICT}|"
    rf"得分|分数|评分结果|(?:能打|能得|打|得|评)?(?:多少|几)分)|(?:please\s+)?{EN_SCORE}"
)
TRADITIONAL = str.maketrans(
    "評規範標準嗎動勢練習這個對給幫請確測", "评规范标准吗动势练习这个对给帮请确测"
)


def requests_sequence(question: str) -> bool:
    """Route explicit video segmentation requests, leaving image and lesson questions alone."""
    text = unicodedata.normalize("NFKC", question).casefold().translate(TRADITIONAL)
    if DECLINED.search(text) or re.search(r"不(?:用|要|必)?(?:再)?(?:识别|分段)|怎么|如何|原理|算法|解释|翻译|示例", text):
        return False
    return bool(re.search(
        r"(?:逐式|逐个|分段|按顺序|自动)?识别(?:一下|出)?(?:这段|我的|练习|视频|录像|中|里|的|所有|太极拳?)*"
        r"(?:各个|每个|每一式|每式|各式|招式|动作)|"
        r"(?:视频|录像|我练了|我打了).{0,10}哪些(?:招式|动作)|"
        r"(?:视频|录像|动作|招式).{0,8}(?:按招式分段|自动分段|招式时间轴)|"
        r"(?:标出|列出|给出).{0,12}(?:招式|每一式|各式).{0,8}(?:时间|起止|分段)|"
        r"\b(?:segment|identify|list)\b.{0,32}\b(?:forms|moves|movements)\b", text))


def requests_assessment(question: str) -> bool:
    text = (
        unicodedata.normalize("NFKC", question)
        .casefold()
        .translate(TRADITIONAL)
        .replace("’", "'")
    )
    # Quoted example prompts in a question about wording are not commands.
    if re.search(
        r"提示词|这句话|这个词|什么意思|什么意义|翻译|示例|举例|例句|\b(?:phrase|example|translate|mean)\b",
        text,
    ):
        text = re.sub(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"', " ", text)
    if DECLINED.search(text):
        return False
    clauses = re.split(
        r"[，,。！？!?；;\n]+|(?:然后|并且|并|再)(?=请|给|帮|讲|解释|说明|介绍|评)",
        text,
    )
    for clause in clauses:
        clause = clause.strip(" .")
        if SHORT.fullmatch(clause):
            return True
        if CONCEPT.search(clause):
            # A scoring standard may also be named in a request to score a specific practice.
            criteria = re.search(r"(?:按|根据|依照).{0,8}(?:标准|规则)", clause)
            if criteria:
                request = clause[criteria.end() :].strip()
                if DIRECT.search(request) or SHORT.fullmatch(request):
                    return True
            continue
        if DIRECT.search(clause) or ASSESSMENT.search(clause):
            return True
    return False
