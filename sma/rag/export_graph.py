"""Export the indexed course graph and original slide excerpts to one offline HTML."""

import argparse
import base64
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .config import PROJECT
from .course_graph import CourseGraph
from .courseware import PAGE_SELECT, CoursePage


def graph_data(db):
    pages = [CoursePage(**dict(row)) for row in db.execute(PAGE_SELECT)]
    index = CourseGraph(pages)
    if not index.steps:
        raise ValueError("没有带式序的课件。请先运行 python app.py rag index。")
    nodes = {key: data.copy() for key, data in index.graph.nodes(data=True)}
    for key, page in index.page_nodes.items():
        pictures = db.execute("""
            SELECT m.preview FROM course_figure f JOIN course_media m ON f.media=m.id
            WHERE f.course=? AND f.page=? AND f.role='figure' AND m.preview IS NOT NULL
            ORDER BY f.position""", (page.course, page.page))
        nodes[key].update(body=page.body, figures=[
            base64.b64encode(row[0]).decode("ascii") for row in pictures
        ])
    return {"nodes": nodes, "edges": [(a, b, r["kind"]) for a, b, r in index.graph.edges(data=True)]}


def export(database, output):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        data = graph_data(db)
    template = Path(__file__).with_name("graph_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("<!--COURSE_GRAPH-->", payload), encoding="utf-8")
    return len(data["nodes"]), len(data["edges"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=PROJECT / "runtime/rag/library.sqlite")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/taichi-knowledge-graph.html")
    args = parser.parse_args()
    nodes, edges = export(args.database, args.output)
    print(f"{args.output} ({nodes} nodes, {edges} edges)")


if __name__ == "__main__":
    main()
