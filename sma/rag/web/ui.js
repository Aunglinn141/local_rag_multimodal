export const byId = id => document.getElementById(id);

export function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

export function icon(name) {
  const node = element("span", null, "icon i-" + name);
  node.setAttribute("aria-hidden", "true");
  return node;
}

export function practicePreviewUrl(practice) {
  if (!/^[a-f0-9]{32}$/.test(practice?.id)) return "";
  return practice.scope === "library" ? "/api/rag/sources/" + practice.id + "/0" : "/api/rag/practices/" + practice.id + "/preview";
}

export function linkUrl(value) {
  if (typeof value !== "string" || !value) return "";
  try {
    const url = new URL(value, location.href);
    if (url.protocol === "http:" || url.protocol === "https:") return url.href;
  } catch { /* A stale link may have come from a saved conversation. */ }
  return "";
}

export function figure(name, preview, prefix = "", href = preview, excerpt = "") {
  const item = element("figure");
  const url = linkUrl(href);
  if (!url) return item;
  const link = element("a");
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener";
  if (linkUrl(preview)) {
    const image = element("img");
    image.src = linkUrl(preview);
    image.alt = name;
    image.loading = "lazy";
    link.append(image);
  } else if (excerpt) {
    link.append(element("span", excerpt.slice(0, 100), "page-excerpt"));
  }
  link.append(element("figcaption", prefix + name));
  item.append(link);
  return item;
}

export async function api(path, options) {
  const response = await fetch("/api/rag/" + path, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "请求失败，请检查输入后重试。");
  }
  return data;
}

export async function streamAnswer(payload, signal, onObservation, onAssessment) {
  const options = {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload), signal};
  let response = await fetch("/api/rag/ask/stream", options);
  // Static files can update while an older launcher is still serving requests.
  if (response.status === 422 && payload.conversation_id) {
    const validation = await response.clone().json().catch(() => ({}));
    if (Array.isArray(validation.detail) && validation.detail.some(e =>
      e.type === "extra_forbidden" && e.loc?.at(-1) === "conversation_id")) {
      const {conversation_id, turn_id, clear_attachment, ...legacy} = payload;
      if (legacy.history) legacy.history = legacy.history.map(({question, answer, sources}) => ({question, answer, sources}));
      options.body = JSON.stringify(legacy);
      response = await fetch("/api/rag/ask/stream", options);
    }
  }
  if (response.status === 404 || response.status === 405) return api("ask", options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "请求失败，请检查输入后重试。");
  }
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let pending = "", result;
  function receive(line) {
    if (!line.trim()) return;
    const event = JSON.parse(line);
    if (event.type === "error") throw new Error(event.detail);
    if (event.type === "observation") onObservation(event.text);
    if (event.type === "assessment_ready" || event.type === "practice_tip") onAssessment?.(event.assessment, event.answer);
    if (event.type === "result") result = event.result;
  }
  try {
    while (true) {
      const {value, done} = await reader.read();
      pending += decoder.decode(value, {stream: !done});
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) receive(line);
      if (done) break;
    }
    receive(pending);
    if (!result) throw new Error("连接已中断，尚未收到完整回答。");
    return result;
  } finally {
    reader.releaseLock();
  }
}
