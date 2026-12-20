"""A small, evidence-backed graph derived from numbered lessons in course_page."""

import re
from collections import defaultdict
from dataclasses import replace

import networkx as nx

from .courseware import FORM, NUMBER, CoursePage
from .retrieval import form_aliases, number, requests_original

# A mention is an index into the original slide, never a claim of correct technique.
TOPICS = ("弓步", "虚步", "仆步", "丁步", "开步", "收步", "跟步", "退步", "上步", "并步",
          "重心", "转体", "转腰", "屈膝", "脚尖", "脚跟", "勾手", "推掌", "掌心", "抱球", "穿掌")
ORDINAL = re.compile(rf"第\s*([{NUMBER}\d]+)\s*式")
OCCURRENCE = re.compile(rf"第\s*([{NUMBER}\d]+)\s*(?:次|个)")
PREVIOUS = re.compile(r"前后(?!移动|摆动|方向|交替|脚|腿)|上(?:一|个)?式|上一(?:个)?(?:动作|招式)|前一(?:个)?(?:式|动作|招式)|之前|前面|前接|前是")
NEXT = re.compile(r"前后(?!移动|摆动|方向|交替|脚|腿)|下(?:一|个)?式|下一(?:个)?(?:动作|招式)|后一(?:个)?(?:式|动作|招式)|之后|后面|后接|后是|接下来|接着")
ENUMERATE = re.compile(r"哪些(?:招式|动作|式子)|哪几式|哪一?式|(?:招式|动作)有哪些")
BYPASS = re.compile(rf"口令|目录|(?:[{NUMBER}\d]+)\s*页|\b(?:page|slide)\s*\d+|动图|配图|注意事项", re.IGNORECASE)
ORDER_ONLY = re.compile(
    r"(?:前后|[上下前后]一式|之[前后]|[前后]面|[前后]接|[前后]是|[上下]一个动作|接下来|接着)"
    r"(?:分别|都|各|紧接着|跟着|接着|接|的|是|叫|哪|个|一|两|什么|谁|动作|招式|式|呢|吗|[？?。，\s])*$"
)


def sequence_answer(question, sources):
    """Only literal order questions can be answered entirely by verified edges."""
    if (sources and ORDER_ONLY.search(question)
            and all(isinstance(p, CoursePage) and p.sequence_fact for p in sources)):
        return "，".join(f"{p.graph_relation}[{i}]" for i, p in enumerate(sources, 1)) + "。"
    return ""


def course_bound(query, hits):
    """Other manuals need not use this deck's order or the same version of a form."""
    return (len({p.heading for p in hits}) > 1 or
            any(rx.search(query) for rx in (OCCURRENCE, ORDINAL, PREVIOUS, NEXT, ENUMERATE)))


class CourseGraph:
    """Immutable after construction. Use the same nodes for search and offline export."""

    def __init__(self, pages):
        g = self.graph = nx.DiGraph()
        self.steps = {}
        self.aliases = {}
        self.page_nodes = {}
        for page in sorted(pages, key=lambda p: (p.course, p.page)):
            match = FORM.fullmatch(page.heading)
            if not match or not (index := number(match[1])):
                continue
            course, name = page.course, match[2].strip()
            step = f"{course}/step/{index}"
            form = f"{course}/form/{name}"
            pid = f"{course}/page/{page.page}"
            if step in g and g.nodes[step]["label"] != name:
                continue
            if step not in g:
                self.steps[course, index] = step
                g.add_node(course, kind="course", label=page.title)
                g.add_node(form, kind="form", label=name)
                g.add_node(step, kind="step", label=name, index=index)
                g.add_edge(course, step, kind="包含")
                g.add_edge(form, step, kind="出现于")
                for alias in form_aliases(name):
                    self.aliases.setdefault(alias, set()).add(form)
            self.page_nodes[pid] = page
            g.add_node(pid, kind="page", label=f"第 {page.page} 页", page=page.page)
            g.add_edge(step, pid, kind="详见")
            for word in TOPICS:
                if word in page.body:
                    topic = "topic/" + word
                    g.add_node(topic, kind="topic", label=word)
                    g.add_edge(pid, topic, kind="提及")
        for (course, index), step in self.steps.items():
            if after := self.steps.get((course, index + 1)):
                g.add_edge(step, after, kind="下一式")
        nx.freeze(g)

    def status(self):
        return {"nodes": len(self.graph), "edges": self.graph.number_of_edges(),
                "steps": len(self.steps), "pages": len(self.page_nodes)}

    def _neighbors(self, node, kind, reverse=False):
        g = self.graph
        adjacent = g.pred[node] if reverse else g.succ[node]
        return [n for n, edge in adjacent.items() if edge["kind"] == kind]

    def _anchors(self, query):
        ordinals = {number(m) for m in ORDINAL.findall(query)}
        if ordinals:
            return [s for (_, i), s in self.steps.items() if i in ordinals]
        forms = set()
        for alias, nodes in self.aliases.items():
            if alias in query:
                forms.update(nodes)
        anchors = []
        occurrence = OCCURRENCE.search(query) if len(forms) == 1 else None
        for form in sorted(forms):
            steps = self._neighbors(form, "出现于")
            if occurrence:
                n = number(occurrence[1])
                steps = steps[n-1:n] if n else []
            anchors.extend(steps)
        return sorted(anchors, key=lambda s: self.graph.nodes[s]["index"])

    def _sequence(self, query, anchors):
        """Follow actual next edges. Do not infer missing ordinals or cross courses."""
        before, after = PREVIOUS.search(query), NEXT.search(query)
        if not (before or after):
            return {}
        g = self.graph
        # In “云手之后的单鞭” only 云手 is the starting point. The noun after
        # the direction constrains the destination, even if it occurs twice.
        marker = min(m.start() for m in (before, after) if m)
        start = self._anchors(query[:marker])
        target = self._anchors(query[marker:]) if start else []

        def title(step):
            node = g.nodes[step]
            return f"第{node['index']}式{node['label']}"

        hits = {}
        for anchor in start or anchors:
            for reverse, match, direction in ((True, before, "上一式"), (False, after, "下一式")):
                if not match:
                    continue
                for neighbor in self._neighbors(anchor, "下一式", reverse):
                    if target and neighbor not in target:
                        continue
                    fact = f"{title(anchor)}的{direction}是{title(neighbor)}"
                    hits[neighbor] = fact
        return hits

    def search(self, query, lexical_pages, limit, reranker):
        if not self.steps or BYPASS.search(query) or requests_original(query):
            return []
        anchors = self._anchors(query)
        sequence = self._sequence(query, anchors) if anchors else {}
        if sequence and ORDER_ONLY.search(query):
            return [replace(self.page_nodes[self._neighbors(s, "详见")[0]],
                            graph_relation=fact, sequence_fact=True)
                    for s, fact in list(sequence.items())[:limit]]
        if sequence:
            anchors = list(sequence)
        topics = [f"topic/{word}" for word in TOPICS if word in query and f"topic/{word}" in self.graph]
        if not anchors and not (topics and ENUMERATE.search(query)):
            return []
        if len(anchors) == 1 and not (topics or sequence or OCCURRENCE.search(query)):
            return []
        # Traverse topic <- page <- step. A shared term alone cannot introduce a
        # different movement when the reader explicitly selected a form.
        relevant = {pid for topic in topics for pid in self._neighbors(topic, "提及", True)}
        if not anchors:
            anchors = [s for s in self.steps.values() if relevant.intersection(self._neighbors(s, "详见"))]
        priority = {(p.course, p.page): i for i, (_, p) in enumerate(lexical_pages)}
        groups = {}
        for step in anchors:
            pages = self._neighbors(step, "详见")
            matched = [pid for pid in pages if pid in relevant]
            if matched and not re.search(r"手法|步型|步法|手脚|配合|要点|详细|步骤", query):
                pages = matched
            groups[step] = sorted(pages, key=lambda pid: priority.get(
                (self.page_nodes[pid].course, self.page_nodes[pid].page), len(priority)))
        if not groups:
            return []
        # First recall one page per occurrence, then compare supporting slides.
        candidates = [pages[i] for i in range(max(map(len, groups.values())))
                      for pages in groups.values() if i < len(pages)][:24]

        def render(pid):
            page = self.page_nodes[pid]
            return page.heading + "\n" + page.body

        ranked = reranker.rank(query, candidates, render)
        # A preparatory page can be semantically similar without mentioning the
        # requested detail. Keep it for context, after pages with direct evidence.
        if topics:
            ranked = sorted(ranked, key=lambda pid: -sum(self.graph.has_edge(pid, t) for t in topics))
        buckets = defaultdict(list)
        for pid in ranked:
            step = self._neighbors(pid, "详见", True)[0]
            page = self.page_nodes[pid]
            words = [self.graph.nodes[t]["label"] for t in topics if self.graph.has_edge(pid, t)]
            relation = f"{page.heading}，第{page.page}页" + ("提及" + "、".join(words) if words else "")
            if step in sequence:
                relation = sequence[step] + "。" + relation
            buckets[step].append(replace(page, graph_relation=relation))
        return [pages[i] for i in range(max(map(len, buckets.values())))
                for pages in buckets.values() if i < len(pages)][:limit]
