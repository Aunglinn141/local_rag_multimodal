import os
from pathlib import Path

from fastapi.responses import FileResponse, RedirectResponse

from ..media import MAX_BYTES


def mount(app):
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr

    folder = Path(__file__).parent

    @app.get("/studio.js", include_in_schema=False)
    def script():
        return FileResponse(folder / "studio.js", media_type="text/javascript")

    @app.get("/assets/{name}", include_in_schema=False)
    def gradio_preload(name: str):
        return RedirectResponse("/ui/assets/" + name)

    js = """async () => {
        const { start } = await import('/studio.js');
        await start();
    }"""
    theme = gr.themes.Default(font=["Arial", "sans-serif"], font_mono=["Consolas", "monospace"])
    with gr.Blocks(
        title="动作评估工作台",
        theme=theme,
        css=(folder / "studio.css").read_text(encoding="utf8"),
        js=js,
        analytics_enabled=False,
        fill_width=True,
    ) as studio:
        html = (folder / "studio.html").read_text(encoding="utf8")
        gr.HTML(html.replace("{{max_video_mb}}", str(MAX_BYTES // 1_000_000)), elem_id="studio-shell")
    gr.mount_gradio_app(app, studio, path="/ui", max_file_size=MAX_BYTES)
