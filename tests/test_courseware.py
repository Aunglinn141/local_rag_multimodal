from io import BytesIO
import hashlib
import json
from zipfile import ZipFile

import pytest
from PIL import Image

from sma.rag.courseware import NS
from sma.rag.library import Library
from sma.rag.config import COURSE_FILE, KNOWLEDGE_ROOT, PROJECT, TEXT_FILE, argument_parser, source_paths


def test_default_sources_live_under_data_and_indexes_are_separate(monkeypatch, work):
    for name in ("SMA_RAG_CORPUS", "SMA_RAG_DATA", "SMA_RAG_COURSEWARE", "SMA_RAG_TEXT_LIBRARY"):
        monkeypatch.delenv(name, raising=False)
    args = argument_parser().parse_args([])
    assert args.corpus == KNOWLEDGE_ROOT == PROJECT / "data"
    assert args.data == PROJECT / "runtime/rag"
    custom = (work / "other").resolve()
    custom.mkdir()
    assert source_paths(custom) == (custom, None, None)
    deck, text = custom / "demo.pptx", custom / TEXT_FILE
    deck.touch()
    text.touch()
    assert source_paths(custom) == (custom, deck, text)
    assert source_paths(custom, "", "") == (custom, None, None)
    default = custom / COURSE_FILE
    default.touch()
    assert source_paths(custom) == (custom, default, text)
    assert source_paths(custom, deck, text) == (custom, deck, text)


def test_public_data_and_practice_uploads_do_not_mix(work, monkeypatch):
    corpus = (work / "data").resolve()
    monkeypatch.setattr("sma.rag.library.KNOWLEDGE_ROOT", corpus)
    monkeypatch.setenv("SMA_RAG_CLIP_WEIGHTS", str(work / "missing"))
    monkeypatch.delenv("SMA_RAG_COURSE_ANNOTATIONS", raising=False)
    folder = corpus / "images" / "云手"
    folder.mkdir(parents=True)
    image = folder / "抬手.png"
    Image.new("RGB", (70, 90), "green").save(image)
    runtime = (work / "runtime" / "rag").resolve()
    library = Library(runtime, corpus)
    assert library.annotations == corpus / "annotations/rag_annotations.jsonl"
    assert library.sync()["indexed"] == 1
    assert library.search("云手 抬手")[0].name == "images/云手/抬手.png"
    public = library.upload(BytesIO(image.read_bytes()), "示范.png", "library")
    private = library.upload(BytesIO(image.read_bytes()), "练习.png", "practice")
    assert (corpus / "uploads" / (public["id"] + ".png")).is_file()
    assert (runtime / "uploads" / (private["id"] + ".png")).is_file()
    assert library.sync()["indexed"] == 1
    assert library.counts()["image"] == 2
    assert library.search("示范")[0].id == public["id"]
    with pytest.raises(KeyError):
        library.library_media(private["id"])


def test_replacing_source_directory_does_not_keep_old_slides(work, monkeypatch):
    monkeypatch.setenv("SMA_RAG_CLIP_WEIGHTS", str(work / "missing"))
    one, two = work / "one", work / "two"
    one.mkdir()
    two.mkdir()
    write_deck(one / "demo.pptx", "脚尖上勾")
    root = work / "rag"
    first = Library(root, one)
    first.sync()
    assert first.search("第3页")
    second = Library(root, two)
    second.sync()
    assert second.search("第3页") == []
    assert not second.course_graph.steps


def test_gallery_uses_the_actual_figure_and_invalidates_removed_annotations(work, monkeypatch):
    corpus = work / "corpus"
    corpus.mkdir()
    deck = work / "test.pptx"
    gif = write_deck(deck, "双掌分开。")
    manifest = work / "annotations.jsonl"
    item = dict(include_in_action_search=True, review_status="待复核", phase_draft="不应显示的草稿",
                sha256=hashlib.sha256(gif).hexdigest(),
                source=dict(sha256=hashlib.sha256(deck.read_bytes()).hexdigest(), part="ppt/media/image12.GIF", media_pages=[3]))
    manifest.write_text(json.dumps(item), encoding="utf-8")
    monkeypatch.setenv("SMA_RAG_CLIP_WEIGHTS", str(work / "missing"))
    monkeypatch.setenv("SMA_RAG_COURSE_ANNOTATIONS", str(manifest))
    lib = Library(work / "index", corpus, deck)
    assert lib.sync()["course_frames"] == 1
    ref = lib.search("找一张图片")[0]
    assert ref.public()["url"].endswith("#media-" + ref.id) and "草稿" not in ref.caption
    verify = lib.search("脚步", ref.id, limit=3)
    assert all(getattr(s, "frame_asset", None) != ref.id for s in verify)
    assert lib.caption_counts("qwen")["total"] == 0
    manifest.write_text(json.dumps(dict(item, sha256="bad")), encoding="utf-8")
    assert lib.sync()["course_frames"] == 0
    assert not lib.rows("SELECT * FROM asset WHERE scope='course'")
    assert lib.courseware.pages_for_media({"image12"}, 1)[0].page == 3


def write_deck(path, instruction, *, missing=False):
    def slide(*lines, picture=False):
        text = "".join(f"<a:p><a:r><a:t>{s}</a:t></a:r></a:p>" for s in lines)
        media = '<p:pic><a:blip r:embed="photo"/></p:pic>' if picture else ""
        return (
            f'<p:sld xmlns:p="{NS["p"]}" xmlns:a="{NS["a"]}" xmlns:r="{NS["r"]}">'
            f"<p:cSld><p:spTree><p:sp><p:txBody>{text}</p:txBody></p:sp>{media}"
            "</p:spTree></p:cSld></p:sld>"
        )

    image = BytesIO()
    Image.new("RGB", (5, 5), "red").save(image, "GIF")
    with ZipFile(path, "w") as deck:
        sequence = [8, 4, 9, 1]
        ids = "".join(f'<p:sldId r:id="r{n}"/>' for n in sequence)
        deck.writestr(
            "ppt/presentation.xml",
            f'<p:presentation xmlns:p="{NS["p"]}" xmlns:r="{NS["r"]}">'
            f"<p:sldIdLst>{ids}</p:sldIdLst></p:presentation>",
        )
        rels = "".join(
            f'<Relationship Id="r{n}" Target="slides/slide{n}.xml"/>' for n in sequence
        )
        deck.writestr(
            "ppt/_rels/presentation.xml.rels", f"<Relationships>{rels}</Relationships>"
        )
        deck.writestr("ppt/slides/slide8.xml", slide("太极课程"))
        deck.writestr("ppt/slides/slide4.xml", slide("十三：右蹬脚"))
        deck.writestr("ppt/slides/slide9.xml", slide(instruction, picture=True))
        if not missing:
            deck.writestr(
                "ppt/slides/slide1.xml",
                slide("注意事项", "一、呼吸自然。与动作自然配合。"),
            )
        deck.writestr(
            "ppt/slides/_rels/slide9.xml.rels",
            "<Relationships>"
            '<Relationship Id="photo" Target="../media/image12.GIF"/></Relationships>',
        )
        deck.writestr("ppt/media/image12.GIF", image.getvalue())
    return image.getvalue()


def test_course_replacement_uses_presentation_order_and_commits_all_pages_together(
    work,
):
    corpus = work / "corpus"
    corpus.mkdir()
    course = work / "teaching.pptx"
    instruction = "学练要点：脚尖上勾，分手撑掌与蹬脚同时完成。"
    gif = write_deck(course, instruction)
    original = work / "TaiChi" / "media" / "original"
    original.mkdir(parents=True)
    (original / "image12.GIF").write_bytes(gif)
    library = Library(work / "rag", corpus, course)
    assert library.sync()["course_pages"] == 4
    hit = library.search("image12.GIF")[0]
    assert (hit.page, hit.heading, hit.body) == (3, "十三：右蹬脚", instruction)
    assert hit.selected_name == "image12.GIF" and hit.picture_id == hit.selected_id
    _, figures, _ = library.courseware.detail(hit.course, hit.page)
    assert figures[0]["origin"] == "TaiChi/media/original/image12.GIF"
    assert library.courseware.media(figures[0]["id"]) == (gif, "image/gif")
    assert library.search("第4页")[0].picture_id is None
    assert not library.search("第99页")
    assert library.sync()["course_pages"] == 4
    assert library.counts() == {"page": 4}

    frames = original.parent / "frames" / "image12"
    frames.mkdir(parents=True)
    still = Image.new("RGB", (5, 5), "red")
    still.save(frames / "frame_0000.png")
    still.save(work / "TaiChi" / "another.png")
    extracted = Library(work / "other-rag", work / "TaiChi", course)
    assert extracted.sync()["indexed"] == 1
    assert extracted.counts() == {"image": 1, "page": 4}

    write_deck(course, "损坏的版本", missing=True)
    with pytest.raises(KeyError):
        library.sync()
    assert library.search("第3页")[0].body == instruction
    write_deck(course, "修订后的说明")
    library.sync()
    updated = library.search("第3页")[0]
    assert updated.url == hit.url.split("#")[0] and updated.body == "修订后的说明"
    assert library.rows("SELECT count(*) FROM course_media")[0][0] == 1
