import {byId, element, figure, icon, linkUrl, practicePreviewUrl} from "./ui.js";

function inlineText(node, text, sources) {
  const tokens = /(\*\*[^*\n]+\*\*|`[^`\n]+`|\[(\d+)\])/g;
  let offset = 0;
  for (const match of text.matchAll(tokens)) {
    node.append(text.slice(offset, match.index));
    const token = match[0];
    if (token.startsWith("**")) {
      const strong = element("strong"); inlineText(strong, token.slice(2, -2), sources); node.append(strong);
    }
    else if (token.startsWith("`")) node.append(element("code", token.slice(1, -1)));
    else {
      const source = sources[Number(match[2]) - 1], url = linkUrl(source?.url || source?.preview);
      if (url) {
        const link = element("a", token, "citation");
        link.href = url; link.target = "_blank"; link.rel = "noopener"; link.title = source.name;
        node.append(link);
      } else node.append(token);
    }
    offset = match.index + token.length;
  }
  node.append(text.slice(offset));
}

function answerText(text, sources) {
  const body = element("div", null, "answer-text");
  let paragraph, list;
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) { paragraph = null; list = null; continue; }
    const item = line.match(/^\s*(?:([-*])|(\d+)[.)])\s+(.+)/);
    if (item) {
      const tag = item[1] ? "ul" : "ol";
      if (list?.localName !== tag) {
        list = element(tag);
        if (tag === "ol") list.start = Number(item[2]);
        body.append(list);
      }
      const entry = element("li");
      inlineText(entry, item[3], sources); list.append(entry); paragraph = null;
      continue;
    }
    list = null;
    const heading = line.match(/^#{1,6}\s+(.+)/);
    if (heading) {
      const title = element("h3"); inlineText(title, heading[1], sources); body.append(title); paragraph = null;
    } else {
      if (!paragraph) { paragraph = element("p"); body.append(paragraph); }
      else paragraph.append("\n");
      inlineText(paragraph, line, sources);
    }
  }
  return body;
}

function sourcesPanel(sources) {
  const panel = element("details", null, "sources"), summary = element("summary");
  summary.append("资料来源 · " + sources.length, icon("chevron"));
  const grid = element("div", null, "source-grid");
  sources.forEach((source, index) => {
    const interval = source.interval_ms;
    const time = Array.isArray(interval) && interval.length === 2
      ? " · " + interval.map(t => (t / 1000).toFixed(1)).join("–") + " 秒"
      : source.time_ms == null ? "" : " · 约 " + (source.time_ms / 1000).toFixed(2) + " 秒";
    grid.append(figure(source.name + time, source.preview, "[" + (index + 1) + "] ", source.url || source.preview, source.caption));
  });
  panel.append(summary, grid);
  return panel;
}

export function assessmentId(assessment) {
  const report = linkUrl(assessment?.report_url);
  const id = assessment?.assessment_id || (report && new URL(report).searchParams.get("assessment"));
  return /^[a-f0-9]{32}$/.test(id || "") ? id : null;
}

function demoVideo(url, title, error) {
  const video = element("video");
  video.playsInline = true; video.preload = "none";
  video.setAttribute("aria-label", title);
  const webm = new URL(url);
  webm.searchParams.set("playback", "webm");
  video.src = video.canPlayType('video/mp4; codecs="avc1.42E01E"') ? url : webm.href;
  video.onerror = () => {
    if (video.src !== webm.href) { video.src = webm.href; video.load(); return; }
    error.textContent = title + "暂时无法播放，可以打开评分报告重试。";
    error.hidden = false;
  };
  return video;
}

function correspondingFrames(assessment) {
  const groups = assessment?.frame_pairs;
  if (!groups?.length) return null;
  const card = element("section", null, "frame-review");
  card.setAttribute("aria-label", "动作定格对照");
  card.dataset.assessment = assessment.assessment_id;
  for (const group of groups) {
    const name = group.action || "第 " + group.phase + " 段";
    card.append(element("h3", "示范片段 · " + name));
    const pair = element("div", null, "demo-pair");
    for (const [side, title] of [["practice", "我的动作"], ["reference", "标准示范"]]) {
      const frame = group[side], url = linkUrl(frame?.url);
      if (!url) continue;
      const hundredths = Math.round(frame.time_ms / 10);
      const seconds = String(Math.floor(hundredths / 100) % 60).padStart(2, "0");
      const time = Math.floor(hundredths / 6000) + ":" + seconds + "." + String(hundredths % 100).padStart(2, "0");
      const item = element("figure"), caption = element("figcaption", title + " · " + time);
      const link = element("a"); link.href = url; link.target = "_blank"; link.rel = "noopener";
      link.title = "放大查看" + title;
      const photo = element("img");
      photo.alt = title + "，" + time + "，" + group.label + "约 " + Math.round(frame.angle_deg) + " 度";
      photo.decoding = "async"; photo.src = url;
      link.append(photo); item.append(caption, link); pair.append(item);
    }
    card.append(pair);
  }
  return card;
}

function practicePlayer(assessment, actions) {
  if (!["scored", "partial", "not_scorable"].includes(assessment?.status)) return null;
  let demo = assessment.demonstration;
  if (demo === null) return null;
  if (demo === undefined) {
    // Saved conversations from earlier releases still identify their exact reference video.
    const id = assessmentId(assessment), report = linkUrl(assessment.report_url);
    if (!id || !report) return null;
    demo = {action: "所选参考", url: new URL("../api/v1/assessments/" + id + "/reference", report).href};
  }
  const url = linkUrl(demo.url);
  if (!url) return null;
  const card = element("section", null, "practice-demo");
  card.setAttribute("aria-label", "标准动作跟练");
  const name = demo.action + (demo.phase == null ? " · 完整示范" : " · 第 " + demo.phase + " 段");
  const title = element("h3", "标准动作跟练");
  card.append(title, element("p", name, "demo-name"));
  if (Number.isFinite(demo.phase_score) && Number.isFinite(demo.reference_coverage)) {
    card.append(element("p", "可比片段 " + demo.phase_score + " 分 · 覆盖这段示范的 "
      + Math.round(100 * demo.reference_coverage) + "%", "demo-focus"));
  }
  if (demo.focus) card.append(element("p", "跟练时留意" + demo.focus + "。", "demo-focus"));
  if (demo.reference_only) card.append(element("p", "这一遍暂时无法比较上次的同一处差异，可以继续跟练这段示范。", "demo-focus"));
  const tip = element("p", demo.teaching_tip, "demo-tip");
  tip.hidden = !demo.teaching_tip; card.append(tip);
  const error = element("p", null, "demo-error");
  error.hidden = true; error.setAttribute("role", "status");
  const video = demoVideo(url, name + "示范视频", error);
  video.controls = true; video.loop = true;
  const practice = linkUrl(demo.practice_url);
  let mine;
  if (practice && demo.event) {
    const pair = element("div", null, "demo-pair");
    mine = demoVideo(practice, "本次练习", error); mine.muted = true;
    for (const [player, label, key] of [[video, "标准示范", demo.event.reference_key_ms], [mine, "我的动作", demo.event.key_ms]]) {
      const figure = element("figure");
      figure.append(element("figcaption", label + " · 原片 " + (key / 1000).toFixed(2) + " 秒"), player);
      pair.append(figure);
    }
    const follow = () => {
      if (!mine.readyState) return;
      const time = Number.isFinite(mine.duration) ? Math.min(video.currentTime, mine.duration) : video.currentTime;
      if (Math.abs(mine.currentTime - time) > 0.12) mine.currentTime = time;
    };
    const syncPlayback = () => {
      follow();
      if (!video.paused && !video.ended && !video.seeking && video.readyState >= 3
          && mine.paused && !mine.seeking && !(mine.ended && video.currentTime >= mine.duration)) {
        mine.play().catch(() => {});
      }
    };
    video.onplaying = video.ontimeupdate = video.onseeked = mine.oncanplay = syncPlayback;
    video.onseeking = mine.onloadedmetadata = follow;
    video.onpause = video.onwaiting = video.onended = () => mine.pause();
    video.onratechange = () => { mine.playbackRate = video.playbackRate; };
    card.append(pair);
  } else card.append(video);
  const controls = element("div", null, "demo-controls");
  const rate = element("label", "播放速度 "), select = element("select");
  for (const speed of [1, 0.75, 0.5]) select.add(new Option(speed + "×", String(speed)));
  select.onchange = () => { video.defaultPlaybackRate = video.playbackRate = Number(select.value); };
  rate.append(select);
  const repeat = element("label"), toggle = element("input");
  toggle.type = "checkbox"; toggle.checked = true;
  toggle.onchange = () => { video.loop = toggle.checked; };
  repeat.append(toggle, " 循环跟练"); controls.append(rate, repeat);
  if (mine) {
    const anchor = element("button", "停在对照帧", "outline-button");
    anchor.type = "button"; anchor.onclick = () => {
      video.pause(); mine.pause();
      for (const player of [video, mine]) {
        const seek = () => { player.currentTime = demo.anchor_ms / 1000; };
        if (player.readyState) seek();
        else { player.addEventListener("loadedmetadata", seek, {once: true}); player.load(); }
      }
    };
    controls.append(anchor);
  }
  card.append(controls, error);
  const compare = assessment.repeat_comparison;
  if (compare) {
    const label = compare.measure === "event_ms" ? "这处偏差持续时间" : "阶段匹配分";
    const value = n => compare.measure === "event_ms" ? (n / 1000).toFixed(2) + " 秒" : n + " 分";
    card.append(element("p", compare.comparable
      ? label + " · 上一遍 " + value(compare.previous) + "，这一遍 " + value(compare.current) + "。"
      : compare.reason === "same_recording" ? "两次上传包含同一段练习画面。请换一段新录的练习再比较。"
      : "两遍中同一处动作的可比证据不足。", "demo-comparison"));
  }
  if (assessment.repeat_settings) {
    const repeatButton = element("button", "再练这一式", "outline-button");
    repeatButton.type = "button"; repeatButton.onclick = actions.repeat;
    card.append(repeatButton);
  }
  // Reopening a long conversation should only preload the clip currently in view.
  requestAnimationFrame(() => {
    const bounds = video.getBoundingClientRect();
    if (video.isConnected && bounds.bottom > 0 && bounds.top < innerHeight) {
      video.preload = "metadata"; if (mine) mine.preload = "metadata";
    }
  });
  return card;
}

function completed(node, turn, actions) {
  const result = turn.result, assessment = result.assessment;
  const sources = result.sources || [];
  const legacy = assessment?.status === "needs_reference" && turn.practice?.kind === "video";
  const body = answerText(legacy ? "这段录像可以自动匹配示范并生成对照图。" : result.answer || "", sources);
  node.append(body);
  if (result.model_error && !assessment) node.append(element("p", result.model_error, "model-note"));
  if (result.model_error && assessment && assessment.status !== "needs_practice") {
    const note = element("details", null, "model-note");
    note.append(element("summary", "视觉模型状态"), element("p", result.model_error));
    node.append(note);
  }
  if (sources.length) node.append(sourcesPanel(sources));
  const tools = element("div", null, "answer-tools");
  if (assessment?.status === "needs_practice" && actions.resumeAttachment) {
    const resume = element("button", "分析刚才的附件", "outline-button");
    resume.type = "button"; resume.onclick = actions.resumeAttachment; tools.append(resume);
  }
  if (legacy) {
    const compare = element("button", "生成动作对照图", "outline-button");
    compare.type = "button"; compare.onclick = actions.retry; tools.append(compare);
  }
  const reportUrl = linkUrl(result.assessment?.report_url);
  if (reportUrl) {
    const report = element("a", "查看评分报告 ↗", "report-link");
    report.href = reportUrl; report.target = "_blank"; report.rel = "noopener";
    tools.append(report);
  }
  const copy = element("button", null, "icon-button");
  copy.type = "button"; copy.title = "复制回答"; copy.setAttribute("aria-label", "复制回答"); copy.append(icon("copy"));
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(legacy ? body.textContent : result.answer);
      copy.title = "已复制"; byId("announcement").textContent = "已复制回答";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(body);
      const selection = window.getSelection();
      selection.removeAllRanges(); selection.addRange(range);
      byId("announcement").textContent = "已选中回答，可手动复制";
    }
  };
  tools.append(copy); node.append(tools);
}

function userMessage(turn, previousPractice) {
  const user = element("div", null, "user-message");
  user.setAttribute("aria-label", "你");
  if (turn.practice && turn.practice.id !== previousPractice) {
    const preview = practicePreviewUrl(turn.practice);
    const file = element(preview ? "a" : "div", null, "user-file");
    if (preview) {
      file.href = preview; file.target = "_blank"; file.rel = "noopener";
      file.title = turn.practice.kind === "video" ? "查看视频预览帧" : "查看练习照片";
      const thumbnail = element("img");
      thumbnail.loading = "lazy"; thumbnail.alt = ""; thumbnail.src = preview;
      thumbnail.onerror = () => thumbnail.remove();
      file.append(thumbnail);
    }
    file.append(element("span", turn.practice.name)); user.append(file);
  }
  user.append(element("p", turn.question, "user-text"));
  return user;
}

export function turnNode(turn, previousPractice, progress, actions, existing) {
  const item = existing || element("article", null, "turn");
  if (!existing) {
    item.id = "turn-" + turn.id;
    const assistant = element("div", null, "assistant-message");
    assistant.setAttribute("aria-label", "太极问答");
    item.append(userMessage(turn, previousPractice), assistant);
  }
  const message = item.lastElementChild;
  let assistant = message.querySelector(".response-content");
  if (!assistant) { assistant = element("div", null, "response-content"); message.append(assistant); }
  let stills = message.querySelector(".frame-review");
  if (stills && stills.dataset.assessment !== turn.result?.assessment?.assessment_id) { stills.remove(); stills = null; }
  if (!stills && (stills = correspondingFrames(turn.result?.assessment))) message.insertBefore(stills, assistant);
  let card = message.querySelector(".practice-demo");
  if (turn.result?.assessment) {
    if (!card) {
      card = practicePlayer(turn.result.assessment, actions);
      if (card) {
        if (stills) message.append(card);
        else message.insertBefore(card, assistant);
      }
    } else {
      const tip = card.querySelector(".demo-tip"), text = turn.result.assessment.demonstration?.teaching_tip;
      if (tip && text) { tip.textContent = text; tip.hidden = false; }
    }
  }
  assistant.replaceChildren();
  if (turn.status !== "complete" && turn.result?.answer)
    assistant.append(element("p", turn.result.answer.split("\n")[0]));
  if (turn.status === "complete" && turn.result) completed(assistant, turn, actions);
  else if (turn.status === "error" || turn.status === "stopped") {
    if (turn.observation && !turn.result?.answer) assistant.append(answerText(turn.observation, []));
    assistant.append(element("p", turn.error || "已停止等待本次回答。", "response-status"));
    const again = element("button", turn.taskId ? "继续查看评分" : "重试", "outline-button");
    again.type = "button"; again.onclick = actions.retry;
    assistant.append(again);
  } else {
    if (turn.observation) assistant.append(answerText(turn.observation, []));
    const pending = element("p", progress || (turn.taskId ? "正在等待评分…" : "正在准备回复…"), "response-status busy");
    pending.setAttribute("role", "status");
    assistant.append(pending);
  }
  return item;
}
