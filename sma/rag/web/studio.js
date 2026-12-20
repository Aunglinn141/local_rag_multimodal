import {contextFor, loadChats, newChat, previousAttachment, rememberActive, removeChat, restoreActive, saveChat, titleOf, watchChats} from "./conversations.js";
import {setupMedia} from "./media.js";
import {assessmentId, turnNode} from "./messages.js";
import {api, byId, element, icon, practicePreviewUrl, streamAnswer} from "./ui.js";

const chats = loadChats(), running = new Map();
const input = byId("question"), send = byId("ask-button"), scroll = byId("chat-scroll");
const narrow = matchMedia("(max-width: 760px)");
let active = restoreActive(chats) || newChat();
let imageUpload = null;
let drawer = false, collapsed = false, deletion = null;
try { collapsed = localStorage.getItem("taichi.rag.sidebar") === "closed"; } catch { /* Optional preference. */ }

function persist(chat) {
  if (!saveChat(chat) && chat === active) byId("ask-status").textContent = "浏览器存储不可用，当前页面仍可查看本次对话。";
}

function syncSidebar() {
  const overlay = narrow.matches && drawer;
  byId("app").classList.toggle("rail-closed", !narrow.matches && collapsed);
  byId("app").classList.toggle("drawer-open", overlay);
  byId("sidebar").inert = narrow.matches ? !drawer : collapsed;
  byId("main-panel").inert = overlay;
  byId("scrim").hidden = !overlay;
  byId("open-sidebar").setAttribute("aria-expanded", String(narrow.matches ? drawer : !collapsed));
}

function sidebar(open) {
  if (narrow.matches) drawer = open;
  else {
    collapsed = !open;
    try { localStorage.setItem("taichi.rag.sidebar", open ? "open" : "closed"); } catch { /* Optional preference. */ }
  }
  syncSidebar();
  byId(open ? "close-sidebar" : "open-sidebar").focus();
}

function closeDrawer() {
  if (drawer) { drawer = false; syncSidebar(); }
}

function attachMenu(open) {
  byId("attach-menu").hidden = !open;
  byId("attach-toggle").setAttribute("aria-expanded", String(open));
  if (open) byId("choose-practice").focus();
}

function layoutComposer() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, parseFloat(getComputedStyle(input).maxHeight)) + "px";
}

function composer() {
  const busy = running.has(active.id);
  if (!active.practice && !active.attachmentCleared) active.practice = previousAttachment(active);
  const attachment = imageUpload || active.practice;
  send.type = busy ? "button" : "submit";
  send.disabled = !busy && (!!imageUpload || !input.value.trim());
  send.title = busy ? "停止等待" : "发送消息";
  send.setAttribute("aria-label", send.title);
  send.firstElementChild.className = "icon i-" + (busy ? "stop" : "send");
  byId("attachment-row").hidden = !attachment;
  byId("attachment-name").textContent = attachment?.name || "";
  const thumbnail = byId("attachment-thumbnail");
  const src = imageUpload?.url || (attachment?.kind === "image" ? practicePreviewUrl(attachment) : "");
  thumbnail.hidden = !src;
  if (!src) thumbnail.removeAttribute("src");
  else if (thumbnail.getAttribute("src") !== src) thumbnail.src = src;
  byId("edit-practice").disabled = busy || !!imageUpload;
  byId("clear-file").disabled = busy;
  byId("attach-toggle").disabled = busy || !!imageUpload;
  byId("choose-image").disabled = busy;
  input.placeholder = attachment ? "问问这张图或这段视频里在做什么…" : "输入问题或粘贴图片";
  layoutComposer();
}

function cancelImageUpload() {
  if (!imageUpload) return;
  imageUpload.controller.abort();
  imageUpload = null;
  byId("ask-status").textContent = "";
}

function setAttachment(chat, practice) {
  chat.practice = practice;
  chat.attachmentCleared = false;
  persist(chat);
  if (active === chat) {
    composer(); input.focus();
    byId("announcement").textContent = "已添加练习 " + practice.name;
  }
}

async function attachImage(chat, file) {
  if (active.id !== chat.id || byId("ask-pane").hidden) return;
  const status = byId("ask-status");
  if (running.has(chat.id)) {
    status.textContent = "请等当前回答结束后再添加图片。";
    return;
  }
  attachMenu(false);
  cancelImageUpload();
  const job = {controller: new AbortController(), name: file.name, url: URL.createObjectURL(file)};
  imageUpload = job;
  status.textContent = "正在添加图片…";
  composer(); input.focus();
  try {
    const {id, name, kind} = await media.uploadImage(file, job.controller.signal);
    if (imageUpload !== job) return;
    imageUpload = null;
    status.textContent = "";
    setAttachment(active, {id, name, kind});
  } catch (error) {
    if (imageUpload !== job) return;
    imageUpload = null;
    status.textContent = error.message;
    composer();
  } finally {
    URL.revokeObjectURL(job.url);
  }
}

const media = setupMedia(async (owner, practice, turnId, repeat) => {
  const chat = chats.get(owner.id) || owner;
  if (repeat) {
    const previous = running.get(chat.id);
    if (previous) {
      if (!chat.turns.find(item => item.id === previous.turnId)?.result?.assessment) return;
      previous.controller.abort(); await previous.finished;
    }
    if (!chats.has(chat.id)) return;
    const now = Date.now();
    const turn = {id: crypto.randomUUID(), question: "给这一遍评分，和上一遍的同一式比较。", practice,
      status: "sending", createdAt: now, updatedAt: now};
    chat.turns.push(turn); chat.practice = practice; chat.attachmentCleared = false; chat.updatedAt = now; persist(chat);
    runTurn(chat, turn);
    return;
  }
  if (turnId) {
    const turn = chat.turns.find(item => item.id === turnId);
    if (!chats.has(chat.id) || !turn || running.has(chat.id)) return;
    if (chat.practice?.id === practice.id) chat.practice = practice;
    turn.practice = practice;
    runTurn(chat, turn);
    return;
  }
  setAttachment(chat, practice);
}, attachment => {
  active.practice = attachment;
  active.attachmentCleared = false;
  persist(active);
  openChat(active);
}, attachImage);

function sortedChats() {
  return [...chats.values()].filter(chat => chat.turns.length).sort((a, b) => b.updatedAt - a.updatedAt);
}

function historyList() {
  const list = byId("chat-list");
  list.replaceChildren();
  const saved = sortedChats();
  byId("history").hidden = !saved.length;
  for (const chat of saved) {
    const current = chat.id === active.id && !byId("ask-pane").hidden;
    const row = element("div", null, "history-row" + (current ? " current" : ""));
    const label = titleOf(chat), open = element("button", label, "history-link");
    open.type = "button"; open.title = label;
    if (current) open.setAttribute("aria-current", "page");
    open.onclick = () => openChat(chat);
    const del = element("button", null, "icon-button delete-chat");
    del.type = "button"; del.title = "删除对话"; del.setAttribute("aria-label", "删除对话 " + label);
    del.append(icon("trash"));
    del.onclick = () => {
      deletion = chat.id;
      byId("delete-name").textContent = label;
      byId("delete-dialog").returnValue = "cancel";
      byId("delete-dialog").showModal();
    };
    row.append(open, del); list.append(row);
  }
}

function showPane(library) {
  cancelImageUpload();
  closeDrawer(); attachMenu(false); byId("model-info").open = false;
  byId("ask-pane").hidden = library;
  byId("library-pane").hidden = !library;
  if (library) byId("library-tab").setAttribute("aria-current", "page");
  else byId("library-tab").removeAttribute("aria-current");
  historyList();
  if (library) media.openLibrary();
}

function readTurn(chat, index, existing) {
  const turn = chat.turns[index], run = running.get(chat.id);
  let display = turn;
  if (run?.turnId === turn.id && run.observation) display = {...turn, observation: run.observation};
  if (turn.status === "sending" && run?.turnId !== turn.id && !turn.taskId) {
    display = {...turn, status: "error", error: "上一次等待已中断，可以重新获取回答。"};
  }
  const actions = {
    retry() { if (!running.has(chat.id)) runTurn(chat, turn); },
    repeat() {
      const settings = turn.result?.assessment?.repeat_settings;
      const current = running.get(chat.id);
      if (settings && (!current || current.turnId === turn.id)) media.pick(chat, settings);
    },
  };
  if (turn.result?.assessment?.status === "needs_practice" && !turn.clearAttachment
      && (turn.practice || previousAttachment(chat, index))) actions.resumeAttachment = actions.retry;
  return turnNode(display, chat.turns[index - 1]?.practice?.id, run?.turnId === turn.id ? run.label : null, actions, existing);
}

function transcript(chat) {
  byId("ask-pane").classList.toggle("empty", !chat.turns.length);
  byId("transcript").replaceChildren(...chat.turns.map((_, i) => readTurn(chat, i)));
}

function updateTurn(chat, turn, forceScroll = false) {
  if (active.id !== chat.id || byId("ask-pane").hidden) return;
  const follow = forceScroll || scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop < 75;
  byId("ask-pane").classList.remove("empty");
  const index = chat.turns.findIndex(item => item.id === turn.id);
  const previous = byId("turn-" + turn.id), hadPictures = previous?.querySelector(".frame-review");
  const next = readTurn(chat, index, previous);
  if (!previous) byId("transcript").append(next);
  if (follow) {
    const pictures = next.querySelector(".frame-review");
    if (pictures && !hadPictures) pictures.scrollIntoView({block: "start"});
    else scroll.scrollTop = scroll.scrollHeight;
  }
}

function openChat(chat, focus = true) {
  active.draft = input.value;
  persist(active);
  active = chat;
  rememberActive(chat.id);
  showPane(false);
  input.value = chat.draft || "";
  byId("ask-status").textContent = "";
  document.title = chat.turns.length ? titleOf(chat) + " · 太极问答" : "太极问答";
  transcript(chat); composer();
  const last = chat.turns.at(-1), pictures = last && byId("turn-" + last.id)?.querySelector(".frame-review");
  if (pictures) pictures.scrollIntoView({block: "start"});
  else scroll.scrollTop = scroll.scrollHeight;
  if (focus && !narrow.matches) input.focus();
  // Resume an already submitted scoring job after a refresh without submitting another.
  const pending = chat.turns.find(turn => (turn.status === "pending" && turn.taskId) ||
    (turn.status === "sending" && turn.reportId));
  if (pending && !running.has(chat.id)) runTurn(chat, pending);
  else {
    if (last?.status === "complete" && last.result?.assessment?.status === "needs_reference"
        && !last.clearAttachment && (last.practice || previousAttachment(chat))?.kind === "video"
        && !running.has(chat.id)) runTurn(chat, last);
  }
}

function searchChats() {
  const query = byId("chat-search").value.trim().toLocaleLowerCase();
  const matches = sortedChats().filter(chat => !query || chat.turns.some(turn =>
    (turn.question + "\n" + (turn.result?.answer || "")).toLocaleLowerCase().includes(query)));
  const results = byId("search-results");
  results.replaceChildren();
  for (const chat of matches) {
    const button = element("button", titleOf(chat));
    button.onclick = () => { byId("search-dialog").close(); openChat(chat); };
    results.append(button);
  }
  if (!matches.length) results.append(element("p", query ? "没有找到相关对话。" : "还没有历史对话。"));
}

function openSearch() {
  closeDrawer(); attachMenu(false);
  byId("chat-search").value = "";
  searchChats(); byId("search-dialog").showModal(); byId("chat-search").focus();
}

function waitForPoll(signal) {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const abort = () => { clearTimeout(timer); reject(signal.reason); };
    const timer = setTimeout(() => { signal.removeEventListener("abort", abort); resolve(); }, 1800);
    signal.addEventListener("abort", abort, {once: true});
  });
}

async function runTurn(chat, turn) {
  if (running.has(chat.id)) return;
  const controller = new AbortController(), signal = controller.signal;
  const run = {controller, turnId: turn.id, label: turn.taskId ? "正在读取评分进度…" : "正在准备回复…"};
  if (turn.result?.assessment?.status === "needs_reference") {
    turn.result = null;
    run.label = "正在自动匹配示范…";
  }
  let finished;
  run.finished = new Promise(resolve => { finished = resolve; });
  running.set(chat.id, run);
  const body = {question: turn.question, conversation_id: chat.id, turn_id: turn.id};
  if (!turn.practice && !turn.clearAttachment && !turn.reportId)
    turn.practice = previousAttachment(chat, chat.turns.indexOf(turn));
  if (turn.clearAttachment) body.clear_attachment = true;
  if (turn.reportId) body.assessment_id = turn.reportId;
  const history = contextFor(chat, turn);
  if (history.length) body.history = history;
  if (!turn.reportId && turn.practice) {
    if (turn.practice.scope === "library") body.library_media_id = turn.practice.id;
    else {
      body.practice_id = turn.practice.id;
      body.comparison = turn.practice.comparison || null;
    }
  }
  const ask = payload => streamAnswer(payload, signal, text => {
    run.observation = text;
    turn.observation = text;
    turn.updatedAt = Date.now(); persist(chat);
    run.label = "正在比对动作示范和教学内容…";
    updateTurn(chat, turn);
  }, (assessment, answer) => {
    turn.result = {answer, assessment, sources: []};
    if (assessment.task_id) { turn.taskId = assessment.task_id; turn.status = "pending"; }
    run.label = "评分已就绪，正在整理练习提示…";
    turn.updatedAt = Date.now(); persist(chat); updateTurn(chat, turn);
  });
  turn.status = turn.taskId ? "pending" : "sending";
  turn.error = "";
  turn.updatedAt = Date.now();
  persist(chat);
  updateTurn(chat, turn, true);
  if (active.id === chat.id) composer();
  try {
    let result = turn.taskId ? null : await ask(body);
    while (!result || result.assessment?.status === "pending") {
      turn.taskId = result?.assessment?.task_id || turn.taskId;
      if (!turn.taskId) throw new Error("未收到评分任务编号，请重试。");
      turn.status = "pending"; turn.updatedAt = Date.now(); persist(chat);
      let task;
      do {
        task = await api("tasks/" + turn.taskId, {signal});
        run.label = task.stage || "正在等待评分…";
        updateTurn(chat, turn);
        if (!task.score_ready && ["queued", "running"].includes(task.status)) await waitForPoll(signal);
      } while (!task.score_ready && ["queued", "running"].includes(task.status));
      run.label = "正在解释评分结果…"; updateTurn(chat, turn);
      result = await ask({...body, task_id: turn.taskId});
    }
    turn.result = result;
    if (!turn.practice && result.attachment) turn.practice = result.attachment;
    turn.status = "complete";
  } catch (error) {
    turn.status = signal.aborted ? "stopped" : "error";
    turn.error = signal.aborted
      ? (turn.taskId ? "已停止等待，可继续查看这次评分。" : "已停止等待本次回答。")
      : error.message;
  } finally {
    running.delete(chat.id);
    finished();
    if (chats.has(chat.id)) {
      turn.updatedAt = Date.now(); chat.updatedAt = turn.updatedAt;
      persist(chat); updateTurn(chat, turn); historyList();
      if (active.id === chat.id) {
        composer();
        byId("announcement").textContent = turn.status === "complete" ? "已收到回答" : turn.error;
      }
    }
  }
}

byId("ask-form").onsubmit = event => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question || imageUpload || running.has(active.id)) return;
  attachMenu(false);
  const now = Date.now();
  const practice = active.practice || (!active.attachmentCleared && previousAttachment(active)) || null;
  const turn = {id: crypto.randomUUID(), question, practice, clearAttachment: !practice && !!active.attachmentCleared,
    status: "sending", createdAt: now, updatedAt: now};
  active.turns.push(turn);
  active.updatedAt = now; active.draft = ""; input.value = "";
  chats.set(active.id, active); rememberActive(active.id);
  document.title = titleOf(active) + " · 太极问答";
  byId("ask-status").textContent = "";
  historyList(); runTurn(active, turn); input.focus();
};
send.onclick = () => { running.get(active.id)?.controller.abort(); };
input.oninput = () => { active.draft = input.value; composer(); };
input.onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!running.has(active.id)) byId("ask-form").requestSubmit();
  }
};
byId("new-chat").onclick = byId("quick-new").onclick = () => openChat(newChat());
byId("brand-home").onclick = byId("ask-tab").onclick = () => openChat(active);
byId("library-tab").onclick = byId("choose-library").onclick = () => showPane(true);
byId("attach-toggle").onclick = () => attachMenu(byId("attach-menu").hidden);
byId("choose-image").onclick = () => { attachMenu(false); media.pick(active, null, true); };
document.addEventListener("paste", event => { if (!drawer) media.paste(event, active); });
byId("choose-practice").onclick = byId("suggest-practice").onclick = () => { attachMenu(false); media.pick(active); };
byId("suggest-search").onclick = () => {
  input.value = "帮我找几张在公园练太极的照片。"; active.draft = input.value; composer(); input.focus();
};
byId("edit-practice").onclick = () => media.edit(active);
byId("clear-file").onclick = () => {
  cancelImageUpload();
  active.practice = null; active.attachmentCleared = true; persist(active); composer(); input.focus();
};
byId("find-chat").onclick = openSearch;
byId("chat-search").oninput = searchChats;
byId("open-sidebar").onclick = () => sidebar(true);
byId("close-sidebar").onclick = byId("scrim").onclick = () => sidebar(false);
narrow.addEventListener("change", () => { drawer = false; syncSidebar(); });
document.addEventListener("click", event => {
  if (!event.target.closest(".attach-anchor")) attachMenu(false);
  if (!event.target.closest("#model-info")) byId("model-info").open = false;
  const close = event.target.closest("[data-close]");
  if (close) close.closest("dialog").close();
});
document.addEventListener("keydown", event => {
  if (event.isComposing || document.querySelector("dialog[open]")) return;
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") { event.preventDefault(); openSearch(); }
  if (event.key === "Escape") {
    if (drawer) sidebar(false);
    else if (!byId("attach-menu").hidden) { attachMenu(false); byId("attach-toggle").focus(); }
    else byId("model-info").open = false;
  }
});
byId("delete-dialog").onclose = async () => {
  const id = deletion;
  deletion = null;
  if (id && byId("delete-dialog").returnValue === "delete") {
    running.get(id)?.controller.abort();
    try {
      const res = await fetch("/api/rag/conversations/" + encodeURIComponent(id), {method: "DELETE"});
      if (!res.ok && res.status !== 404) throw new Error();
    } catch {
      byId("ask-status").textContent = "未能删除对话记忆，请重试删除。";
      return;
    }
    chats.delete(id); removeChat(id);
    if (active.id === id) {
      // A deleted conversation must not be saved again while navigating away.
      active = newChat(); input.value = ""; openChat(active);
    } else historyList();
  }
};
watchChats((id, chat) => {
  if (chat) {
    if (!running.has(id)) {
      chats.set(id, chat);
      if (active.id === id) {
        active = chat; transcript(active); composer();
      }
    }
  } else {
    running.get(id)?.controller.abort(); chats.delete(id);
    if (active.id === id) { active = newChat(); input.value = ""; openChat(active); }
  }
  historyList();
});
window.addEventListener("pagehide", () => { active.draft = input.value; persist(active); });

async function openPracticeReport(id) {
  for (const chat of chats.values()) {
    const turn = chat.turns.find(item => assessmentId(item.result?.assessment) === id);
    if (turn) {
      openChat(chat, false);
      const bubble = byId("turn-" + turn.id);
      (bubble?.querySelector(".frame-review") || bubble)?.scrollIntoView({block: "start"});
      if (turn.result.assessment.frame_pairs === undefined || turn.result.assessment.repeat_settings === undefined) {
        const restored = await api("assessments/" + id + "/practice");
        Object.assign(turn.result.assessment, restored.assessment);
        if (restored.assessment.frame_pairs?.length) turn.result.answer = restored.answer;
        turn.updatedAt = Date.now();
        if (chats.has(chat.id)) { persist(chat); if (active.id === chat.id) transcript(chat); }
      }
      return;
    }
  }
  const previous = active;
  const result = await api("assessments/" + id + "/practice");
  const chat = newChat(), now = Date.now();
  chat.id = "assessment-" + id;
  const turn = {id, reportId: id, question: "跟练本次评分的示范动作", status: "complete", result, createdAt: now, updatedAt: now};
  chat.turns.push(turn);
  chats.set(chat.id, chat); persist(chat);
  if (active === previous) openChat(chat, false);
  else historyList();
  if (result.assessment.demonstration?.name_verified) runTurn(chat, turn);
}

syncSidebar();
input.value = active.draft || "";
openChat(active, false);
const entry = new URL(location.href), requested = entry.searchParams.get("assessment");
if (requested && /^[a-f0-9]{32}$/.test(requested)) {
  openPracticeReport(requested).then(() => {
    entry.searchParams.delete("assessment");
    history.replaceState(null, "", entry);
  }).catch(error => { byId("ask-status").textContent = error.message; });
}
