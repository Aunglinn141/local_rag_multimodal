from .config import argument_parser
from .library import Library
from .ollama import ensure_local_ollama
from .qwen import ModelError, QwenVL


def main():
    parser = argument_parser()
    args = parser.parse_args()
    if args.captions and args.command != "index":
        parser.error("--captions 需要与 index 一起使用")
    if args.command == "prepare-reranker":
        from . import reranker
        folder = reranker.checkpoint() or reranker.download()
        scores = reranker.load(folder, "cpu").scores("云手", ["云手的教学步骤", "天气预报"])
        if len(scores) != 2 or not scores[0] > scores[1]:
            parser.exit(1, "重排模型校验失败。\n")
        print(f"本地重排模型校验通过，权重目录为 {folder}")
        return
    library = Library(args.data, args.corpus, args.courseware, args.text_library)
    if args.command == "prepare-bge":
        from . import bge
        text = library.text_library
        if text is None or text.model != bge.MODEL:
            parser.error("需要指定 BGE-M3 文本知识库")
        try:
            print(bge.checkpoint(text.revision) or bge.download(text.revision))
            if text.query_vector("太极拳") is None or text.encoder_backend != "local":
                raise ValueError(text.encoder_error or "本地 BGE-M3 向量校验未通过")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            parser.exit(1, f"准备 BGE-M3 未完成：{exc}\n")
        print(f"本地 BGE-M3 查询编码器已就绪，与原库样本的最低余弦相似度为 {text.alignment}。")
        return
    if args.command == "index":
        summary = library.sync()
        print(f"已索引 {summary['indexed']} 个资料文件。")
        if summary.get("course_pages"):
            print(f"已索引课件《{library.course_path.name}》共 {summary['course_pages']} 页，"
                  f"{summary['course_frames']} 个示范画面可供视觉检索。")
        if "text_chunks" in summary:
            print(f"已连接文本知识库《{library.text_library.path.name}》，共 {summary['text_chunks']} 条文本。")
        for item in summary["skipped"]:
            print(f"跳过 {item['name']}，{item['reason']}")
        if summary.get("course_frames"):
            print(f"新增 {library.index_poses()} 条公共参考画面的姿态记录。")
        if not args.captions:
            return

    model = QwenVL()
    ensure_local_ollama(model.client.base_url, model.model, library.root / "ollama.log")
    if args.captions:
        try:
            print(f"已更新 {library.caption_index(model)} 条画面描述。")
        except ModelError as exc:
            raise SystemExit(str(exc)) from exc
        finally:
            model.client.close()
        return
    from .api import create_app
    import uvicorn

    uvicorn.run(create_app(library, model), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
