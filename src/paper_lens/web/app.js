"use strict";
const $ = (id) => document.getElementById(id);
let history = [];
let pending = false;
let revision = 0;
let controller = null;
let csrfToken = null;
const node = (tag, text, className) => {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
};
function clearResults() {
  $("results").hidden = true;
  for (const id of ["answer", "sources", "receipt", "asked"]) $(id).replaceChildren();
  $("extraction-notice").hidden = true;
  $("extraction-notice").textContent = "";
  $("answer-caveat").hidden = true;
  $("result-heading").removeAttribute("aria-describedby");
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
  const headers = new Headers(options.headers || {});
  if (csrfToken && options.method && options.method !== "GET") headers.set("X-CSRF-Token", csrfToken);
  const response = await fetch(path, { ...options, headers, credentials: "same-origin" });
  const data = await response.json();
  if (!response.ok) {
    if (response.status === 401) { $("login-form").hidden = false; $("access-token").focus(); }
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
    if (url.protocol !== "https:" || url.username || url.password) return null;
    if (Number.isInteger(page) && page > 0) {
      if (["arxiv.org", "www.arxiv.org"].includes(url.hostname)) {
        url.pathname = url.pathname.replace(/^\/abs\//, "/pdf/");
        url.hash = `page=${page}`;
      } else if (url.pathname.endsWith(".pdf")) url.hash = `page=${page}`;
    }
    return url.href;
  } catch { return null; }
}
function answerRelease(result) {
  const receipt = result.receipt || {};
  const id = (receipt.retrieval?.corpus_release
    || receipt.retrieval?.trace?.corpus_release || receipt.corpus_release)?.release_id;
  return typeof id === "string" && /^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$/.test(id) ? id : null;
}
function renderSources(hits, releaseId = null) {
  const citations = new Map();
  $("source-count").textContent = `${hits.length} passage${hits.length === 1 ? "" : "s"}`;
  if (!hits.length) $("sources").append(node("p", "No matching evidence in this collection.", "empty"));
  hits.forEach((hit, position) => {
    const chunk = hit.chunk;
    const id = `evidence-${position + 1}`;
    const card = node("article", undefined, "source");
    card.id = id;
    card.tabIndex = -1;
    card.append(node("span", `SOURCE ${String(position + 1).padStart(2, "0")}`, "eyebrow"));
    card.append(node("h3", chunk.title));
    const pages = Number.isInteger(chunk.page_start)
      ? chunk.page_end === chunk.page_start || !Number.isInteger(chunk.page_end)
        ? `PDF page ${chunk.page_start}` : `PDF pages ${chunk.page_start}–${chunk.page_end}`
      : chunk.section ? null : "Section/paragraph locator unavailable";
    card.append(node("div", [chunk.paper_id, pages, chunk.section].filter(Boolean).join(" · "), "source-meta"));
    if (hit.extraction) {
      const quality = hit.extraction;
      const qualification = ["complete", "partial"].includes(quality.paper_qualification)
        ? `Paper extraction marked ${quality.paper_qualification}` : "Paper extraction qualification unknown";
      const note = node("aside", undefined, "extraction-note source-meta");
      note.setAttribute("aria-label", "Extraction notes");
      note.append(node("p", `${qualification} · Parser: ${quality.parser || "unknown"}`));
      const warnings = Array.isArray(quality.warnings)
        ? quality.warnings.filter((warning) => typeof warning === "string").slice(0, 8) : [];
      if (warnings.length) {
        note.append(node("p", Number.isInteger(chunk.page_start)
          ? "Selected-page/global warnings:" : "Passage/global warnings:"));
        const list = node("ul");
        warnings.forEach((warning) => list.append(node("li", warning)));
        note.append(list);
      }
      if (Number.isInteger(quality.omitted_warnings) && quality.omitted_warnings > 0) {
        note.append(node("p", `Additional extraction warnings omitted: ${quality.omitted_warnings}.`));
      }
      card.append(note);
    }
    card.append(node("blockquote", chunk.text));
    const verification = node("details", undefined, "source-verification");
    verification.append(node("summary", releaseId ? "Load archived indexed passage" : "Load current indexed passage"));
    const verificationText = node("div");
    verification.append(verificationText);
    let loading = null;
    const load = () => {
      verification.open = true;
      if (!loading) loading = (async () => {
        verificationText.replaceChildren(node("p", "Loading indexed evidence…", "source-meta"));
        try {
          const suffix = releaseId ? `?${new URLSearchParams({ release_id: releaseId })}` : "";
          const evidence = await request(`/api/chunks/${encodeURIComponent(chunk.id)}${suffix}`);
          verificationText.replaceChildren(
            node("p", releaseId ? `Archived corpus release: ${releaseId}`
              : "Current index at load time; this result has no pinned historical release.", "source-meta"),
            node("p", evidence.text)
          );
        } catch (error) {
          verificationText.replaceChildren(node("p", error.message, "notice error"));
          loading = null;
        }
      })();
      return loading;
    };
    verification.addEventListener("toggle", () => { if (verification.open) load(); });
    card.append(verification);
    citations.set(chunk.id, { id, number: position + 1, load });
    const url = sourceURL(chunk.source_url, chunk.page_start);
    if (url) {
      const link = node("a", new URL(url).hostname.endsWith("arxiv.org")
        ? "Open original on arXiv ↗" : "Open original source ↗", "source-link");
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
  $("answer-caveat").hidden = false;
  $("result-heading").setAttribute("aria-describedby", "answer-caveat");
  const qualifications = result.sources.map((hit) => hit.extraction?.paper_qualification);
  const partial = qualifications.filter((value) => value === "partial").length;
  const unknown = qualifications.filter((value) => !["complete", "partial"].includes(value)).length;
  const caveats = [];
  if (partial) caveats.push(`${partial} source${partial === 1 ? "" : "s"} marked partial`);
  if (unknown) caveats.push(`${unknown} source${unknown === 1 ? "" : "s"} with unknown extraction qualification`);
  if (caveats.length) {
    $("extraction-notice").textContent = `Extraction coverage caveat: ${caveats.join("; ")}. Check source notes. This does not establish that all relevant evidence was extracted.`;
    $("extraction-notice").hidden = false;
  }
  const releaseId = answerRelease(result);
  const citations = renderSources(result.sources, releaseId);
  result.answer.claims.forEach((claim) => {
    const paragraph = node("p", claim.text, "claim");
    claim.citations.forEach((sourceId) => {
      const source = citations.get(sourceId);
      if (!source) return;
      const link = node("a", `[${source.number}]`, "citation");
      link.href = `#${source.id}`;
      link.setAttribute("aria-label", `Read source ${source.number}`);
      link.addEventListener("click", () => {
        $(source.id).focus({ preventScroll: true });
        source.load();
      });
      paragraph.append(link);
    });
    $("answer").append(paragraph);
    if (claim.support?.length) {
      const details = node("details", undefined, "witnesses");
      details.append(node("summary", "Source witness quotes"));
      claim.support.forEach((witness) => {
        const source = citations.get(witness.chunk_id);
        details.append(node("blockquote", `[${source?.number ?? "?"}] ${witness.quote}`));
      });
      $("answer").append(details);
    }
  });
  if (result.answer.missing_evidence) {
    $("answer").append(node("p", result.answer.missing_evidence, "claim"));
  }
  $("result-kind").textContent = result.answer.status === "answered"
    ? result.answer.claims.some((claim) => claim.support?.length)
      ? "Inspect source witnesses" : "Citation IDs checked"
    : "Evidence insufficient";
  const receipt = result.receipt || {};
  const calls = Array.isArray(receipt.calls) ? receipt.calls : [];
  const call = calls.at(-1) || receipt;
  const requested = call.requested_model || call.model_requested;
  const observed = call.observed_model || call.model_observed || call.model;
  const parts = [
    releaseId ? `Corpus release: ${releaseId}` : null,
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
    notice(searchOnly ? "Search complete. Open a source passage to inspect the evidence." : "Answer complete. AI responses are drafts; verify every claim against its linked source(s) before use.");
    $("result-heading").focus();
  } catch (error) {
    if (current !== revision) return;
    clearResults();
    notice(error.name === "AbortError" ? "Request cancelled." : error.message, true);
    if ($("login-form").hidden) $("notice").focus();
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
  notice("Conversation reset. Local results and follow-up context cleared; you are still signed in if applicable.");
  $("question").focus();
});
document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => { $("question").value = button.dataset.example; $("question").focus(); });
});
$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const token = $("access-token").value;
  $("access-token").value = "";
  try {
    const session = await request("/api/session", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token })
    });
    csrfToken = session.csrf_token;
    $("login-form").hidden = true;
    $("logout").hidden = false;
    notice("Signed in. Session expires automatically.");
    $("question").focus();
    loadHealth();
  } catch (error) { notice(error.message, true); }
});
$("logout").addEventListener("click", async () => {
  try {
    await request("/api/session", { method: "DELETE" });
    csrfToken = null;
    $("logout").hidden = true;
    $("login-form").hidden = false;
    $("reset").click();
    notice("Signed out. Browser history cleared.");
  } catch (error) { notice(error.message, true); }
});
async function loadSession() {
  try {
    const session = await request("/api/session");
    csrfToken = session.csrf_token;
    $("login-form").hidden = session.mode !== "service" || session.authenticated;
    $("logout").hidden = !session.csrf_token;
  } catch (error) { notice(error.message, true); }
}
async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (data.mode === "service") loadSession();
    const corpus = data.corpus || {};
    const count = corpus.indexed_papers ?? corpus.paper_count ?? corpus.papers ?? 0;
    const metadata = typeof corpus.papers === "number" && corpus.papers !== count
      ? ` · ${corpus.papers} metadata records` : "";
    const ready = corpus.ready;
    if (corpus.dense === false && $("mode").value !== "lexical") {
      $("mode").value = "lexical";
    }
    $("status-dot").classList.toggle("ready", !!ready);
    $("corpus-status").textContent = ready
      ? `${count} indexed papers${metadata} · ${data.generator?.ready ? "Generator last observed successful (not a live probe)" : data.generator?.configured ? "Generator configured; checked on answer" : "Search ready · Generator unavailable"}`
      : "Collection not ready · Build the local index to begin";
    if (data.scope) $("scope").textContent = data.scope;
  } catch {
    $("corpus-status").textContent = "Cannot reach the local service. Check the server and reload.";
  }
}
loadHealth();
