const { test, expect } = require("@playwright/test");

// UI contract fixtures only: these tests never request hosted inference or a live corpus.
const QUESTION = "How does reciprocal rank fusion work?";
const CLAIM = "Reciprocal rank fusion combines ranked results using reciprocal ranks.";
const CHUNK = {
  id: "fixture-rrf-v1-p2",
  paper_id: "2401.00001v1",
  title: "Fixture paper: combining retrieval results",
  text: "The fusion score sums reciprocal ranks from each ranked retrieval list.",
  section: "3. Rank fusion",
  page_start: 2,
  page_end: 3,
  source_url: "https://arxiv.org/abs/2401.00001v1",
  license: "https://creativecommons.org/licenses/by/4.0/"
};
const HIT = { chunk: CHUNK, score: 0.032, scores: { bm25: 0.7, dense: 0.8 } };
const STATS = {
  papers: 50,
  indexed_papers: 6,
  chunks: 1200,
  statuses: { indexed: 50 },
  topics: { retrieval: 50 },
  years: { "2024": 50 },
  dense: "ready"
};
const HEALTH = {
  status: "degraded",
  corpus: { ready: true, ...STATS },
  generator: { configured: false, ready: false, model: "fixture-requested-model" },
  scope: "Browser test fixture collection · Local indexed passages · Not a live web search"
};

function answer(question = QUESTION) {
  return {
    answer: {
      status: "answered",
      claims: [{ text: CLAIM, citations: [CHUNK.id] }],
      missing_evidence: ""
    },
    sources: [structuredClone(HIT)],
    query: question,
    resolved_query: question,
    timings: { retrieval_ms: 12.5, generation_ms: 130 },
    receipt: {
      calls: [{
        phase: "answer",
        requested_model: "fixture-requested-model",
        observed_model: "fixture-observed-model",
        diagnostic_noise: "Do not render the whole receipt"
      }],
      citation_validation: { valid: true }
    }
  };
}

async function fixtureAPI(page, respond = ({ question }) => answer(question)) {
  const asks = [];
  const searches = [];
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    let status = 200;
    let body;
    switch (url.pathname) {
      case "/api/health":
        body = HEALTH;
        break;
      case "/api/stats":
        body = { ...STATS, scope: HEALTH.scope };
        break;
      case "/api/search":
        searches.push(Object.fromEntries(url.searchParams));
        body = [HIT];
        break;
      case `/api/chunks/${CHUNK.id}`:
        body = CHUNK;
        break;
      case "/api/ask": {
        expect(request.method()).toBe("POST");
        const payload = request.postDataJSON();
        asks.push(payload);
        const response = await respond(payload, asks.length);
        if (response.httpStatus) {
          status = response.httpStatus;
          body = response.body;
        } else {
          body = response;
        }
        break;
      }
      default:
        throw new Error(`Unexpected API request: ${request.method()} ${url.pathname}`);
    }
    await route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
  });
  await page.goto("/");
  await expect(page.locator("#corpus-status")).toContainText("6 indexed papers · 50 metadata records");
  await expect(page.locator("#scope")).toHaveText(HEALTH.scope);
  await expect(page.getByRole("combobox", { name: "Search method" })).toHaveValue("dense");
  const icon = page.locator('link[rel="icon"]');
  await expect(icon).toHaveAttribute("type", "image/svg+xml");
  const iconResponse = await page.request.get(await icon.getAttribute("href"));
  expect(iconResponse.status()).toBe(200);
  expect(iconResponse.headers()["content-type"].split(";")[0]).toBe("image/svg+xml");
  return { asks, searches };
}

async function ask(page, question = QUESTION) {
  await page.getByRole("textbox", { name: "What are you investigating?" }).fill(question);
  await page.getByRole("button", { name: "Ask with evidence" }).click();
  await expect(page.locator("#results")).toBeVisible();
  await expect(page.locator("#notice")).toContainText("Answer complete.");
}

test("fixture answer has keyboard-accessible citations, model receipt, and a 390px layout", async ({
  page
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const { asks } = await fixtureAPI(page);
  const question = page.getByRole("textbox", { name: "What are you investigating?" });
  await question.focus();
  await page.keyboard.type(QUESTION);
  await page.keyboard.press("Tab");
  await expect(page.getByRole("combobox", { name: "Search method" })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Search papers" })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Ask with evidence" })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.locator("#answer")).toContainText(CLAIM);
  await expect(page.locator("#result-kind")).toHaveText("Citation IDs checked");
  await expect(page.locator("#answer-caveat")).toBeVisible();
  await expect(page.locator("#answer-caveat")).toHaveText("AI responses are drafts, not expert-verified conclusions. Verify every claim against its linked source(s) before use.");
  await expect(page.locator("#notice")).toContainText("AI responses are drafts");
  await expect(page.locator("#result-heading")).toBeFocused();
  await expect(page.getByText("Witness quotes preserve exact source text.", { exact: false })).toBeVisible();
  expect(asks).toEqual([{ question: QUESTION, history: [], mode: "dense" }]);
  await expect(page.locator("#receipt")).toContainText("Requested: fixture-requested-model");
  await expect(page.locator("#receipt")).toContainText("Observed: fixture-observed-model");
  await expect(page.locator("#receipt")).toContainText("retrieval: 12.50ms");
  await expect(page.locator("#receipt")).not.toContainText("diagnostic_noise");
  await expect(page.locator("#receipt")).not.toContainText("Do not render the whole receipt");

  const citation = page.getByRole("link", { name: "Read source 1" });
  await citation.focus();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/#evidence-1$/);
  const source = page.locator("#evidence-1");
  await expect(source).toBeFocused();
  await expect(source.getByRole("heading")).toHaveText(CHUNK.title);
  await expect(source).toContainText("PDF pages 2–3");
  await expect(source).toContainText(CHUNK.section);
  await expect(source.locator("blockquote")).toHaveText(CHUNK.text);
  const original = source.getByRole("link", { name: "Open original on arXiv" });
  await expect(original).toHaveAttribute("href", "https://arxiv.org/pdf/2401.00001v1#page=2");
  await expect(original).toHaveAttribute("target", "_blank");
  await expect(original).toHaveAttribute("rel", "noopener noreferrer");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.setViewportSize({ width: 320, height: 740 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("fixture insufficient evidence is explicit and all four search modes need no generator", async ({
  page
}) => {
  const missing = "This fixture collection contains no evidence for that comparison.";
  const { asks, searches } = await fixtureAPI(page, ({ question }) => ({
    ...answer(question),
    answer: { status: "insufficient_evidence", claims: [], missing_evidence: missing },
    sources: [],
    receipt: { calls: [], citation_validation: { valid: true } }
  }));
  await ask(page, "Compare an out-of-collection method.");
  await expect(page.locator("#result-kind")).toHaveText("Evidence insufficient");
  await expect(page.locator("#answer-caveat")).toBeVisible();
  await expect(page.locator("#answer-caveat")).toContainText("AI responses are drafts");
  await expect(page.locator("#notice")).toContainText("verify every claim against its linked source(s) before use");
  await expect(page.locator("#answer")).toHaveText(missing);
  await expect(page.locator("#sources")).toHaveText("No matching evidence in this collection.");
  await expect(page.getByRole("link", { name: "Read source 1" })).toHaveCount(0);

  await page.getByRole("textbox", { name: "What are you investigating?" }).fill("rank fusion");
  const modes = ["lexical", "dense", "hybrid", "rerank"];
  for (const mode of modes) {
    await page.getByRole("combobox", { name: "Search method" }).selectOption(mode);
    await page.getByRole("button", { name: "Search papers" }).click();
    await expect(page.locator("#result-kind")).toHaveText(`${mode} retrieval`);
    await expect(page.getByRole("heading", { name: "Search results", exact: true })).toBeVisible();
    await expect(page.locator("#notice")).toContainText("Search complete.");
    await expect(page.locator("#evidence-1 blockquote")).toHaveText(CHUNK.text);
    await expect(page.locator("#answer")).toBeEmpty();
    await expect(page.locator("#receipt")).toBeEmpty();
  }
  expect(searches).toEqual(modes.map((mode) => ({ q: "rank fusion", mode, limit: "8" })));
  expect(asks).toHaveLength(1);
});

test("the selected retrieval method also controls answers", async ({ page }) => {
  const { asks } = await fixtureAPI(page, ({ question, mode }) => ({
    ...answer(question),
    receipt: { ...answer(question).receipt, retrieval: { mode } }
  }));
  await page.getByRole("combobox", { name: "Search method" }).selectOption("rerank");
  await ask(page);
  expect(asks[0].mode).toBe("rerank");
  await expect(page.locator("#receipt")).toContainText("Retrieval: rerank");
});

test("recent client history is bounded and reset clears answers, evidence, and follow-up state", async ({
  page
}) => {
  const { asks } = await fixtureAPI(page);
  await ask(page, "First fixture question");
  await ask(page, "Second fixture question");
  expect(asks[1].history).toEqual([
    { role: "user", content: "First fixture question" },
    { role: "assistant", content: CLAIM }
  ]);
  await ask(page, "Third fixture question");
  await ask(page, "Fourth fixture question");
  expect(asks[3].history).toEqual([
    { role: "user", content: "Second fixture question" },
    { role: "assistant", content: CLAIM },
    { role: "user", content: "Third fixture question" },
    { role: "assistant", content: CLAIM }
  ]);
  await page.getByRole("button", { name: "Reset conversation" }).click();
  await expect(page.locator("#results")).toBeHidden();
  await expect(page.locator("#sources")).toBeEmpty();
  await expect(page.locator("#answer")).toBeEmpty();
  await expect(page.locator("#receipt")).toBeEmpty();
  await expect(page.getByRole("textbox", { name: "What are you investigating?" })).toBeFocused();
  await expect(page.locator("#notice")).toContainText("still signed in if applicable");
  await expect(page.getByRole("textbox", { name: "What are you investigating?" })).toHaveValue("");
  await ask(page, "Fresh fixture session");
  expect(asks[4].history).toEqual([]);
  await page.reload();
  await expect(page.locator("#corpus-status")).toContainText("6 indexed papers · 50 metadata records");
  await ask(page, "After browser reload");
  expect(asks[5].history).toEqual([]);
});

test("malicious fixture user, model, and source HTML stays text and unsafe source URLs stay inert", async ({
  page
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const payload = '<img src=x onerror="window.__paperLensInjected=true"><svg onload="window.__paperLensInjected=true"></svg>';
  const title = '<script>window.__paperLensInjected=true</script>';
  await page.addInitScript(() => { window.__paperLensInjected = false; });
  const { asks } = await fixtureAPI(page, ({ question }) => {
    const result = answer(question);
    result.answer.claims[0].text = payload;
    Object.assign(result.sources[0].chunk, {
      title,
      section: payload,
      text: payload,
      license: payload,
      source_url: "javascript:window.__paperLensInjected=true"
    });
    return result;
  });
  await ask(page, payload);
  expect(asks[0].question).toBe(payload);
  await expect(page.locator("#asked")).toHaveText(payload);
  await expect(page.locator("#answer .claim")).toContainText(payload);
  await expect(page.locator("#evidence-1 h3")).toHaveText(title);
  await expect(page.locator("#evidence-1 blockquote")).toHaveText(payload);
  await expect(page.locator("#results img, #results svg, #results script")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "Open original on arXiv" })).toHaveCount(0);
  expect(await page.evaluate(() => window.__paperLensInjected)).toBe(false);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("fixture provider 503 is visible and clears the previous answer and source state", async ({
  page
}) => {
  await fixtureAPI(page, ({ question }, count) => count === 1 ? answer(question) : ({
    httpStatus: 503,
    body: {
      detail: {
        code: "generator_unavailable",
        message: "Copilot is unavailable. Check local authentication."
      }
    }
  }));
  await ask(page);
  await expect(page.locator("#answer")).toContainText(CLAIM);
  await page.getByRole("textbox", { name: "What are you investigating?" }).fill("Another question");
  await page.getByRole("button", { name: "Ask with evidence" }).click();
  await expect(page.locator("#notice")).toHaveText(
    "Copilot is unavailable. Check local authentication. (generator_unavailable)"
  );
  await expect(page.locator("#notice")).toHaveClass("notice error");
  await expect(page.locator("#notice")).toBeFocused();
  await expect(page.locator("#results")).toBeHidden();
  await expect(page.locator("#answer")).toBeEmpty();
  await expect(page.locator("#sources")).toBeEmpty();
  await expect(page.locator("#receipt")).toBeEmpty();
  await expect(page.locator("#asked")).toBeEmpty();
  await expect(page.getByRole("button", { name: "Ask with evidence" })).toBeEnabled();
  await expect(page.getByRole("button", { name: "Search papers" })).toBeEnabled();
});

test("answer surfaces partial and unknown extraction qualification and reset live state", async ({ page }) => {
  await fixtureAPI(page, ({ question }) => {
    const result = answer(question);
    result.sources[0].extraction = { parser: "fixture", paper_qualification: "partial", warnings: [], omitted_warnings: 0 };
    result.sources.push({ chunk: { ...CHUNK, id: "unknown-qualification", title: "Unknown fixture" }, score: 0.1 });
    return result;
  });
  await ask(page);
  await expect(page.locator("#extraction-notice")).toBeVisible();
  await expect(page.locator("#extraction-notice")).toContainText("1 source marked partial");
  await expect(page.locator("#extraction-notice")).toContainText("1 source with unknown extraction qualification");
  await expect(page.locator("#extraction-notice")).toContainText("does not establish that all relevant evidence was extracted");
  await page.getByRole("button", { name: "Reset conversation" }).click();
  await expect(page.locator("#extraction-notice")).toBeHidden();
  await expect(page.locator("#answer-caveat")).toBeHidden();
});

test("rapid reset and resubmit ignores stale response and completes the fresh request", async ({ page }) => {
  let releaseFirst;
  let startedFirst;
  const firstStarted = new Promise((resolve) => { startedFirst = resolve; });
  const firstResponse = new Promise((resolve) => { releaseFirst = resolve; });
  let askCount = 0;
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === "/api/health") return route.fulfill({ json: HEALTH });
    if (url.pathname === "/api/stats") return route.fulfill({ json: STATS });
    if (url.pathname === "/api/ask") {
      askCount++;
      if (askCount === 1) {
        startedFirst();
        await firstResponse;
        try { return await route.fulfill({ json: answer("Stale response") }); } catch { return; }
      }
      return route.fulfill({ json: answer("Fresh response") });
    }
    throw new Error(`Unexpected API request: ${url.pathname}`);
  });
  await page.goto("/");
  await page.locator("#question").fill("First pending question");
  await page.locator("#send").click();
  await firstStarted;
  await page.getByRole("button", { name: "Reset conversation" }).click();
  await page.locator("#question").fill("Fresh question");
  await page.locator("#send").click();
  await expect(page.locator("#results")).toBeVisible();
  await expect(page.locator("#asked")).toHaveText("Fresh question");
  expect(askCount).toBe(2);
  releaseFirst();
  await expect(page.locator("#asked")).toHaveText("Fresh question");
  await expect(page.locator("#notice")).toContainText("Answer complete.");
});
