const PREFIX = "taichi.rag.chat.v1.";
const ACTIVE_KEY = "taichi.rag.active-chat";
const DRAFT_KEY = "taichi.rag.unsent";

export function newChat() {
  return {id: crypto.randomUUID(), updatedAt: Date.now(), turns: [], practice: null, draft: ""};
}

export function titleOf(chat) {
  return chat.turns[0]?.question.replace(/\s+/g, " ").trim().slice(0, 45) || "新对话";
}

function parseChat(text) {
  try {
    const chat = JSON.parse(text);
    if (typeof chat?.id === "string" && Array.isArray(chat.turns) &&
        chat.turns.every(turn => typeof turn?.question === "string" && typeof turn.id === "string")) return chat;
  } catch { /* Ignore incomplete or unsupported records. */ }
  return null;
}

export function loadChats() {
  const chats = new Map();
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (!key?.startsWith(PREFIX)) continue;
      const chat = parseChat(localStorage.getItem(key));
      if (chat?.turns.length) chats.set(chat.id, chat);
    }
  } catch { /* The current tab can still hold the conversation in memory. */ }
  return chats;
}

export function saveChat(chat) {
  try {
    if (!chat.turns.length) {
      if (chat.practice || chat.draft) sessionStorage.setItem(DRAFT_KEY, JSON.stringify(chat));
      else if (parseChat(sessionStorage.getItem(DRAFT_KEY))?.id === chat.id) sessionStorage.removeItem(DRAFT_KEY);
      return true;
    }
    // Separate records and stable turn IDs preserve replies written by other tabs.
    const key = PREFIX + chat.id, previous = parseChat(localStorage.getItem(key));
    if (previous) {
      const turns = new Map(chat.turns.map(turn => [turn.id, turn]));
      for (const other of previous.turns) {
        const local = turns.get(other.id);
        if (!local) turns.set(other.id, other);
        else if (other.updatedAt > local.updatedAt) Object.assign(local, other);
      }
      chat.turns = [...turns.values()].sort((a, b) => a.createdAt - b.createdAt);
    }
    localStorage.setItem(key, JSON.stringify(chat));
    if (parseChat(sessionStorage.getItem(DRAFT_KEY))?.id === chat.id) sessionStorage.removeItem(DRAFT_KEY);
    return true;
  } catch { return false; }
}

export function removeChat(id) {
  try { localStorage.removeItem(PREFIX + id); } catch { /* Memory-only session. */ }
}

export function restoreActive(chats) {
  try {
    const id = sessionStorage.getItem(ACTIVE_KEY);
    const draft = parseChat(sessionStorage.getItem(DRAFT_KEY));
    return chats.get(id) || (draft?.id === id ? draft : null);
  } catch { return null; }
}

export function rememberActive(id) {
  try { sessionStorage.setItem(ACTIVE_KEY, id); } catch { /* Memory-only session. */ }
}

export function watchChats(onChange) {
  window.addEventListener("storage", event => {
    if (event.key?.startsWith(PREFIX)) onChange(event.key.slice(PREFIX.length), parseChat(event.newValue));
  });
}

export function previousAttachment(chat, before = chat.turns.length) {
  for (let i = before - 1; i >= 0; i--) {
    const turn = chat.turns[i];
    if (turn.practice) return turn.practice;
    if (turn.clearAttachment || turn.reportId) break;
  }
  return null;
}

export function contextFor(chat, turn) {
  const at = chat.turns.findIndex(item => item.id === turn.id);
  const recent = chat.turns.slice(0, at).filter(item => item.result?.answer || item.observation).slice(-4);
  let remaining = 3600;
  const history = [];
  for (const item of recent.reverse()) {
    const question = item.question.slice(0, Math.min(700, remaining));
    const answer = (item.result?.answer || item.observation).slice(0, Math.min(1100, remaining - question.length));
    if (!question || !answer) break;
    const sources = (Array.isArray(item.result?.sources) ? item.result.sources : [])
      .filter(source => source?.kind === "page" || source?.kind === "text")
      .slice(0, 8)
      .map(source => ({
        kind: source.kind,
        title: typeof source.title === "string" ? source.title.slice(0, 200) : "",
        page: Number.isInteger(source.page) && source.page > 0 ? source.page : null,
      }));
    const entry = {question, answer};
    if (sources.length) entry.sources = sources;
    if (item.practice) entry.attachment_id = item.practice.id;
    const observation = item.result?.observation || item.observation;
    if (observation) entry.observation = observation.slice(0, 550);
    history.unshift(entry);
    remaining -= question.length + answer.length;
  }
  return history;
}
