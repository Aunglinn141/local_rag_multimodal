"""A linkable source view for page citations in the chat and library."""

from html import escape


def render_page(page, media, total):
    content = "".join(
        f"<p>{escape(line)}</p>" for line in page.body.splitlines() if line
    )
    figures = []
    for item in media:
        url = "/api/rag/course-media/" + item["id"]
        label = escape(item["name"])
        origin = escape(item["origin"])
        if item["role"] == "audio":
            view = f'<audio controls preload="none" src="{url}" aria-label="{label}"></audio>'
        elif item["role"] == "background":
            view = f'<a href="{url}">查看页面背景</a>'
        else:
            view = f'<a href="{url}"><img loading="lazy" src="{url}" alt="{label}"></a>'
        figures.append(
            f'<figure id="media-{item["id"]}">{view}<figcaption>{origin}</figcaption></figure>'
        )
    base = f"/api/rag/courses/{page.course}/pages/"
    nav = []
    if page.page > 1:
        nav.append(f'<a rel="prev" href="{base}{page.page - 1}">上一页</a>')
    if page.page < total:
        nav.append(f'<a rel="next" href="{base}{page.page + 1}">下一页</a>')
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(page.name)}</title>
<link rel="stylesheet" href="/assets/style.css"></head><body class="course-reader"><main>
<header><small>《{escape(page.title)}》 · 第 {page.page} / {total} 页</small>
<h1>{escape(page.heading)}</h1><small>{escape(page.filename)}</small></header>
<article>{content}</article><div class="gallery">{"".join(figures)}</div>
<nav aria-label="课件翻页">{" ".join(nav)}</nav></main></body></html>"""
