"use strict";
const $ = (id) => document.getElementById(id);
let history = [];
let pending = false;
let revision = 0;
let controller = null;
const node = (tag, text, className) => {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
};
function clearResults() {
  $("results").hidden = true;
  for (const id of ["answer", "sources", "receipt", "asked"]) $(id).replaceChildren();
}
function notice(text = "", error = false) {
  $("notice").textContent = text;
  $("notice").className = error ? "notice error" : "notice";
}
function busy(value) {
  pending = value;
  $("send").disabled = value;
  $("search").disabled = value;
  $("send").textContent = value ? "Reading evidence…" : "Ask with evidence ↗";
  $("question-form").setAttribute("aria-busy", String(value));
}
async function request(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    const detail = data.detail;
    throw new Error(typeof detail?.message === "string"
      ? `${detail.message} (${detail.code || response.status})`
      : `Request failed (${response.status}). Please try again.`);
  }
  return data;
}
function sourceURL(raw, page) {
  try {
    const url = new URL(raw);
    if (url.protocol !== "https:" || !["arxiv.org", "www.arxiv.org"].includes(url.hostname)) return null;
    if (page) {
      url.pathname = url.pathname.replace(/^\/abs\//, "/pdf/");
      url.hash = `page=${Number(page) || 1}`;
    }
    return url.href;
  } catch { return null; }
}
function renderSources(hits) {
  const citations = new Map();
  $("source-count").textContent = `${hits.length} passage${hits.length === 1 ? "" : "s"}`;
  if (!hits.length) $("sources").append(node("p", "No matching evidence in this collection.", "empty"));
  hits.forEach((hit, position) => {
    const chunk = hit.chunk;
    const id = `evidence-${position + 1}`;
    citations.set(chunk.id, { id, number: position + 1 });
    const card = node("article", undefined, "source");
    card.id = id;
    card.tabIndex = -1;
    card.append(node("span", `SOURCE ${String(position + 1).padStart(2, "0")}`, "eyebrow"));
    card.append(node("h3", chunk.title));
    const pages = chunk.page_end === chunk.page_start
      ? `PDF page ${chunk.page_start}` : `PDF pages ${chunk.page_start}–${chunk.page_end}`;
    card.append(node("div", [chunk.paper_id, pages, chunk.section].filter(Boolean).join(" · "), "source-meta"));
    card.append(node("blockquote", chunk.text));
    const url = sourceURL(chunk.source_url, chunk.page_start);
    if (url) {
      const link = node("a", "Open original on arXiv ↗", "source-link");
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      card.append(link);
    }
    if (chunk.license) card.append(node("p", `License: ${chunk.license}`, "source-meta"));
    $("sources").append(card);
  });
  return citations;
}
function renderAnswer(result) {
  const citations = renderSources(result.sources);
  result.answer.claims.forEach((claim) => {
    const paragraph = node("p", claim.text, "claim");
    claim.citations.forEach((sourceId) => {
      const source = citations.get(sourceId);
      if (!source) return;
      const link = node("a", `[${source.number}]`, "citation");
      link.href = `#${source.id}`;
      link.setAttribute("aria-label", `Read source ${source.number}`);
      link.addEventListener("click", () => $(source.id).focus({ preventScroll: true }));
      paragraph.append(link);
    });
    $("answer").append(paragraph);
  });
  if (result.answer.missing_evidence) {
    $("answer").append(node("p", result.answer.missing_evidence, "claim"));
  }
  $("result-kind").textContent = result.answer.status === "answered" ? "Citation IDs checked" : "Evidence insufficient";
  const receipt = result.receipt || {};
  const calls = Array.isArray(receipt.calls) ? receipt.calls : [];
  const call = calls.at(-1) || receipt;
  const requested = call.requested_model || call.model_requested;
  const observed = call.observed_model || call.model_observed || call.model;
  const parts = [
    receipt.retrieval?.mode ? `Retrieval: ${receipt.retrieval.mode}` : null,
    requested ? `Requested: ${requested}` : null,
    observed ? `Observed: ${observed}` : "Observed model: not reported",
    ...Object.entries(result.timings || {}).filter(([, value]) => typeof value === "number")
      .map(([key, value]) => `${key.replace(/_(ms|seconds|s)$/, "").replaceAll("_", " ")}: ${value.toFixed(2)}${key.endsWith("_ms") ? "ms" : "s"}`)
  ].filter(Boolean);
  $("receipt").textContent = parts.join(" · ");
}
async function run(searchOnly) {
  if (pending) return;
  clearResults();
  const question = $("question").value.trim();
  if (!question) { $("question").focus(); notice("Enter a question first.", true); return; }
  notice(searchOnly ? "Searching the local collection…" : "Finding sources and checking the answer…");
  busy(true);
  const current = ++revision;
  controller = new AbortController();
  try {
    const result = searchOnly
      ? await request(`/api/search?${new URLSearchParams({ q: question, mode: $("mode").value, limit: "8" })}`, { signal: controller.signal })
      : await request("/api/ask", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal,
        body: JSON.stringify({ question, history: history.slice(-4), mode: $("mode").value })
      });
    if (current !== revision) return;
    $("asked").textContent = question;
    $("result-heading").textContent = searchOnly ? "Search results" : "Answer";
    if (searchOnly) {
      renderSources(result);
      $("result-kind").textContent = `${$("mode").value} retrieval`;
    } else {
      renderAnswer(result);
      const answer = result.answer.claims.map((claim) => claim.text).join("\n");
      history.push({ role: "user", content: question }, {
        role: "assistant", content: (answer || result.answer.missing_evidence || "Insufficient evidence.").slice(0, 4000)
      });
      history = history.slice(-4);
      loadHealth();
    }
    $("results").hidden = false;
    notice(searchOnly ? "Search complete. Open a source passage to inspect the evidence." : "Answer complete. Follow the citations to verify each claim.");
  } catch (error) {
    if (current !== revision) return;
    clearResults();
    notice(error.name === "AbortError" ? "Request cancelled." : error.message, true);
  } finally {
    if (current === revision) { busy(false); controller = null; }
  }
}
$("question-form").addEventListener("submit", (event) => { event.preventDefault(); run(false); });
$("question").addEventListener("invalid", () => { clearResults(); notice("Enter a question first.", true); });
$("search").addEventListener("click", () => run(true));
$("reset").addEventListener("click", () => {
  revision++;
  controller?.abort();
  controller = null;
  history = [];
  $("question").value = "";
  clearResults();
  busy(false);
  notice("Session cleared. No chat history is stored on the server.");
  $("question").focus();
});
document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => { $("question").value = button.dataset.example; $("question").focus(); });
});
async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    const corpus = data.corpus || {};
    const count = corpus.indexed_papers ?? corpus.paper_count ?? corpus.papers ?? 0;
    const metadata = typeof corpus.papers === "number" && corpus.papers !== count
      ? ` · ${corpus.papers} metadata records` : "";
    const ready = corpus.ready;
    $("status-dot").classList.toggle("ready", !!ready);
    $("corpus-status").textContent = ready
      ? `${count} indexed papers${metadata} · ${data.generator?.ready ? "Generator responded" : data.generator?.configured ? "Generator configured; checked on first answer" : "Search ready · Generator unavailable"}`
      : "Collection not ready · Build the local index to begin";
    if (data.scope) $("scope").textContent = data.scope;
  } catch {
    $("corpus-status").textContent = "Cannot reach the local service. Check the server and reload.";
  }
}
loadHealth();
