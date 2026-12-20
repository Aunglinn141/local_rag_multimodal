import {api, byId, element, figure, linkUrl, practicePreviewUrl} from "./ui.js";

const imageTypes = { "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp" };
const isImage = file => /\.(?:jpe?g|png|webp)$/i.test(file.name) || file.type.startsWith("image/");

function normalizeImage(file) {
  if (/\.(?:jpe?g|png|webp)$/i.test(file.name)) return file;
  const extension = imageTypes[file.type];
  if (!extension) throw new Error("请选择 JPG、PNG 或 WebP 图片。");
  return new File([file], "图片-" + Date.now() + "." + extension, {type: file.type});
}

export function setupMedia(onPracticeSaved, onLibraryQuestion, onImage) {
  const dialog = byId("practice-dialog"), fileInput = byId("practice-file");
  const template = byId("template"), confirm = byId("confirm-practice");
  const compare = byId("compare");
  const localFiles = new Map();
  let limits = {practice: 100_000_000, library: 1_000_000_000};
  let fileTarget, editor, libraryOffset = 0, galleryVersion = 0;

  async function status() {
    const info = await api("status");
    limits = info.upload_limits;
    byId("model-name").textContent = info.model;
    const scoringUrl = linkUrl(info.scoring_url);
    if (scoringUrl) {
      byId("standalone").href = scoringUrl;
      const libraryUrl = new URL(scoringUrl);
      libraryUrl.searchParams.set("tab", "library");
      byId("manage-templates").href = libraryUrl.href;
    }
    byId("counts").textContent = (info.library.page || 0) + " 页课件 · " + (info.library.image || 0) + " 张独立图片 · " + (info.library.video || 0) + " 段视频";
    if (info.library.text) byId("counts").textContent += " · " + info.library.text.toLocaleString() + " 条文献文本";
    byId("library-limit").textContent = "单个资料文件最大 " + limits.library / 1_000_000 + " MB";
    const captions = info.captions;
    byId("caption-status").textContent = "画面描述 " + captions.ready + "/" + captions.total
      + (captions.running ? " · 正在生成" : captions.error ? " · " + captions.error : "");
    const vectors = info.vectors?.media;
    if (vectors) {
      const features = vectors.image_text_aligned ? "图文向量" : "视觉特征";
      byId("caption-status").textContent += " · FAISS 可检索 " + vectors.frames + " 个画面（" + vectors.dimension + " 维" + features + "）";
      if (vectors.course_frames) byId("caption-status").textContent += "，含 " + vectors.course_frames + " 个课件画面";
    }
    const textVectors = info.vectors?.text;
    if (textVectors) {
      const method = textVectors.query_encoder === "ready" ? "BGE-M3 直接编码" : "关键词与邻近段落";
      byId("caption-status").textContent += " · 文本查询使用" + method;
    }
    byId("caption-retry").hidden = captions.running || captions.ready >= captions.total;
    byId("caption-retry").textContent = captions.error ? "重试画面描述" : "生成剩余画面描述";
  }

  async function upload(file, purpose, signal) {
    if (file.size > limits[purpose]) throw new Error(file.name + " 超过 " + limits[purpose] / 1_000_000 + " MB。");
    const body = new FormData();
    body.append("file", file);
    body.append("purpose", purpose);
    return api("media", {method: "POST", body, signal});
  }

  function setDeclarations(values) {
    byId("declarations").hidden = !values;
    byId("declarations").disabled = !values;
    if (values) {
      byId("action-id").value = values.action_id;
      byId("view").value = values.view;
      byId("side").value = values.side;
    }
  }

  function addOption(value, label) {
    if (![...template.options].some(option => option.value === value)) template.add(new Option(label, value));
  }

  async function loadReferences(state) {
    state.referencesRequested = true;
    const refresh = byId("refresh-templates");
    refresh.disabled = true;
    byId("template-help").textContent = "正在读取评分参考…";
    try {
      const rows = await api("references", {signal: state.controller.signal});
      if (editor !== state) return;
      state.refs = rows;
      const selected = template.value;
      template.replaceChildren(new Option("自动匹配示范", ""));
      for (const r of rows) {
        const meta = r.metadata;
        const view = {front: "正面", side: "侧面", back: "背面"}[meta.view];
        const side = {left: "左式", right: "右式", neutral: "无左右区分"}[meta.side];
        const chapters = meta.chapter_source === "video_titles" ? meta.phase_names.length + " 式字幕分段" : "";
        addOption(r.reference_id + "/" + r.version, [meta.action_id, view, side, "v" + r.version, chapters].filter(Boolean).join(" · "));
      }
      template.value = selected;
      if (!template.value) { template.selectedIndex = 0; setDeclarations(null); }
      byId("template-help").textContent = rows.length
        ? "上传视频后可问“识别招式并标出起止时间”。系统会自动匹配示范，也可以指定一个版本。"
        : "当前没有可用的太极示范。";
    } catch (error) {
      if (editor === state && !state.controller.signal.aborted) byId("template-help").textContent = error.message;
    } finally {
      if (editor === state) refresh.disabled = false;
    }
  }
  byId("refresh-templates").onclick = () => { if (editor) loadReferences(editor); };
  compare.ontoggle = () => {
    if (compare.open && editor?.kind === "video" && !editor.referencesRequested) loadReferences(editor);
  };

  function openEditor(chat, file, existing, turnId, repeat) {
    const kind = existing?.kind || (/\.(?:jpe?g|png|webp)$/i.test(file.name) ? "image" : "video");
    const state = {chat, file, existing, kind, turnId, repeat, refs: [], controller: new AbortController()};
    editor = state;
    byId("practice-filename").textContent = file?.name || existing.name;
    const preview = byId("practice-preview"), localFile = file || localFiles.get(existing?.id);
    preview.replaceChildren();
    const savedFrame = practicePreviewUrl(existing);
    preview.hidden = !localFile && !savedFrame;
    if (!preview.hidden) {
      const media = element(localFile && kind === "video" ? "video" : "img");
      if (media.localName === "video") { media.controls = true; media.preload = "metadata"; }
      else media.alt = kind === "video" ? "本次练习视频预览帧" : "本次练习照片";
      media.onerror = () => {
        if (editor === state) preview.replaceChildren(element("small", "浏览器无法预览此文件，仍可提交分析。"));
      };
      if (localFile) state.url = URL.createObjectURL(localFile);
      media.src = state.url || savedFrame;
      preview.append(media);
    }
    compare.hidden = kind !== "video";
    compare.open = kind === "video" && Boolean(existing?.comparison || repeat);
    byId("template-help").textContent = "";
    template.replaceChildren(new Option("自动匹配示范", ""));
    const comparison = repeat || existing?.comparison;
    template.disabled = !!repeat;
    if (comparison) {
      const key = comparison.reference_id + "/" + comparison.version;
      addOption(key, existing?.refLabel || comparison.action_id + " · v" + comparison.version);
      template.value = key;
    }
    setDeclarations(comparison);
    if (repeat) {
      byId("declarations").disabled = true;
      state.referencesRequested = true;
      byId("template-help").textContent = "沿用上一遍的参考版本、机位和方向。";
    }
    byId("refresh-templates").hidden = !!repeat;
    byId("practice-status").textContent = "";
    confirm.hidden = kind === "image" && !!existing && !turnId;
    byId("dismiss-practice").textContent = confirm.hidden ? "关闭" : "取消";
    confirm.textContent = repeat ? "上传并比较两遍" : turnId ? "确认并评分" : existing ? "保存设置" : "添加到对话";
    confirm.disabled = false;
    dialog.showModal();
    if (compare.open && !state.referencesRequested) loadReferences(state);
  }

  template.onchange = () => {
    const ref = editor?.refs.find(r => r.reference_id + "/" + r.version === template.value);
    setDeclarations(template.value ? ref?.metadata || editor?.existing?.comparison : null);
  };
  fileInput.onchange = () => {
    const file = fileInput.files[0];
    if (file && fileTarget) {
      if (fileTarget.repeat && !/\.(?:mp4|mov|mkv|avi|webm)$/i.test(file.name)) {
        byId("ask-status").textContent = "复练需要一段新的视频。";
      } else if (isImage(file)) onImage(fileTarget.chat, file);
      else if (fileTarget.imageOnly) byId("ask-status").textContent = "请选择 JPG、PNG 或 WebP 图片。";
      else openEditor(fileTarget.chat, file, null, null, fileTarget.repeat);
    }
    fileTarget = null;
    fileInput.value = "";
  };
  dialog.addEventListener("close", () => {
    editor?.controller.abort();
    if (editor?.url) URL.revokeObjectURL(editor.url);
    editor = null;
    byId("practice-preview").replaceChildren();
  });
  byId("practice-settings").onsubmit = async event => {
    event.preventDefault();
    if (!editor || confirm.hidden || confirm.disabled) return;
    const state = editor;
    const [reference_id, version] = template.value.split("/");
    const comparison = state.repeat || (state.kind === "video" && reference_id ? {
      reference_id, version: Number(version), action_id: byId("action-id").value.trim(),
      view: byId("view").value, side: byId("side").value,
    } : null);
    const refLabel = comparison ? template.selectedOptions[0].text : "";
    confirm.disabled = true;
    byId("practice-status").textContent = state.file ? "正在读取练习文件…" : "";
    try {
      const item = state.existing || await upload(state.file, "practice", state.controller.signal);
      if (editor !== state || !dialog.open) return;
      if (state.file) localFiles.set(item.id, state.file);
      dialog.close();
      onPracticeSaved(state.chat, {id: item.id, name: item.name, kind: item.kind, comparison, refLabel}, state.turnId, !!state.repeat);
    } catch (error) {
      if (editor === state && !state.controller.signal.aborted) byId("practice-status").textContent = error.message;
    } finally {
      if (editor === state) confirm.disabled = false;
    }
  };

  function askAbout(item) {
    const button = element("button", "就这份资料提问", "text-button");
    button.type = "button";
    button.onclick = () => onLibraryQuestion({id: item.id, name: item.name, kind: item.kind, scope: "library"});
    return button;
  }

  async function browse(reset) {
    if (reset) {
      galleryVersion++;
      libraryOffset = 0;
      byId("gallery").replaceChildren();
      byId("more").hidden = true;
    }
    const version = galleryVersion, args = new URLSearchParams({offset: libraryOffset, limit: 12});
    if (byId("kind").value) args.set("kind", byId("kind").value);
    byId("more").disabled = true;
    try {
      const rows = await api("library?" + args);
      if (version !== galleryVersion) return;
      for (const row of rows) {
        const card = figure(row.name, row.preview, "", row.url || row.preview, row.caption);
        if (row.id && ["image", "video"].includes(row.kind)) card.append(askAbout(row));
        byId("gallery").append(card);
      }
      if (!rows.length && !libraryOffset) byId("gallery").append(element("p", "暂无此类资料。"));
      libraryOffset += rows.length;
      byId("more").hidden = rows.length < 12;
    } catch (error) {
      if (version === galleryVersion) byId("library-status").textContent = error.message;
    } finally {
      if (version === galleryVersion) byId("more").disabled = false;
    }
  }

  function refreshLibrary() {
    status().catch(error => { byId("library-status").textContent = error.message; });
    browse(true);
  }
  const libraryFiles = byId("library-files"), clearSelection = byId("clear-library-files");
  libraryFiles.onchange = () => {
    clearSelection.hidden = !libraryFiles.files.length;
    byId("library-status").textContent = "";
  };
  clearSelection.onclick = () => {
    libraryFiles.value = "";
    libraryFiles.onchange();
  };
  function paste(event, chat) {
    if (!event.clipboardData || event.defaultPrevented || document.querySelector("dialog[open]")) return;
    const clipboard = event.clipboardData;
    let images = Array.from(clipboard.files || []).filter(isImage);
    if (!images.length) {
      images = Array.from(clipboard.items || []).filter(item => item.kind === "file" && item.type.startsWith("image/"))
        .map(item => item.getAsFile()).filter(Boolean);
    }
    if (!images.length) return;
    event.preventDefault();
    if (byId("library-pane").hidden) {
      if (images.length > 1) {
        byId("ask-status").textContent = "对话一次只能添加一张图片，请逐张粘贴。";
      } else onImage(chat, images[0]);
      return;
    }
    const label = byId("library-status");
    if (libraryFiles.disabled) return;
    try {
      const selection = new DataTransfer();
      for (const file of libraryFiles.files) selection.items.add(file);
      for (const image of images) selection.items.add(normalizeImage(image));
      libraryFiles.files = selection.files;
      libraryFiles.onchange();
      label.textContent = "已选择 " + selection.files.length + " 份资料，点击“加入资料库”保存。";
      libraryFiles.scrollIntoView({block: "nearest"});
    } catch (error) {
      label.textContent = error.message || "粘贴失败，请从本地选择图片。";
    }
  }
  byId("library-form").onsubmit = async event => {
    event.preventDefault();
    const form = event.target, input = byId("library-files"), label = byId("library-status"), button = byId("add-library");
    const files = [...input.files];
    button.disabled = true; input.disabled = true; clearSelection.disabled = true;
    let added = 0;
    try {
      for (const file of files) {
        label.textContent = "正在索引 " + file.name;
        const item = await upload(file, "library");
        added++;
        if (files.length === 1) {
          label.replaceChildren(document.createTextNode("已加入资料库。 "), askAbout(item));
        }
      }
      if (files.length > 1) label.textContent = "已加入 " + added + " 份资料。";
      form.reset();
      clearSelection.hidden = true;
    } catch (error) { label.textContent = "已加入 " + added + " 份。 " + error.message; }
    finally { button.disabled = false; input.disabled = false; clearSelection.disabled = false; refreshLibrary(); }
  };
  byId("kind").onchange = () => browse(true);
  byId("more").onclick = () => browse(false);
  byId("caption-retry").onclick = async () => {
    try { await api("library/captions", {method: "POST"}); await status(); }
    catch (error) { byId("library-status").textContent = error.message; }
  };
  setInterval(() => {
    if (!document.hidden && !byId("library-pane").hidden)
      status().catch(error => { byId("library-status").textContent = error.message; });
  }, 4500);
  status().catch(error => { byId("ask-status").textContent = error.message; });

  return {
    paste,
    uploadImage(file, signal) {
      return upload(normalizeImage(file), "practice", signal);
    },
    pick(chat, repeat = null, imageOnly = false) {
      fileTarget = {chat, repeat, imageOnly};
      fileInput.accept = repeat ? ".mp4,.mov,.mkv,.avi,.webm" :
        imageOnly ? ".jpg,.jpeg,.png,.webp" : ".jpg,.jpeg,.png,.webp,.mp4,.mov,.mkv,.avi,.webm,.wmv";
      fileInput.click();
    },
    edit(chat, turn) {
      const practice = turn ? turn.practice : chat.practice;
      if (practice?.scope === "library") {
        window.open(practicePreviewUrl(practice), "_blank", "noopener");
        return;
      }
      if (practice) openEditor(chat, null, practice, turn?.id);
    },
    openLibrary: refreshLibrary,
  };
}
