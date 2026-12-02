const { test, expect } = require("@playwright/test");

// UI-only service fixtures. No credentials, real provider calls, or remote pages.
test("browser login keeps credentials out of URLs/storage and attaches in-memory CSRF", async ({ page }) => {
  const token = "offline-fixture-token-not-a-real-credential";
  const csrf = "offline-fixture-csrf";
  const calls = [];
  let signedIn = false;
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    calls.push({ url: request.url(), method: request.method(), headers: request.headers() });
    let data;
    if (path === "/api/health") {
      data = { mode: "service", corpus: { ready: true, papers: 1 }, generator: { configured: true } };
    } else if (path === "/api/session" && request.method() === "GET") {
      data = { mode: "service", authenticated: signedIn, csrf_token: signedIn ? csrf : null };
    } else if (path === "/api/session" && request.method() === "POST") {
      expect(request.postDataJSON()).toEqual({ token });
      signedIn = true;
      data = { authenticated: true, csrf_token: csrf };
    } else if (path === "/api/session" && request.method() === "DELETE") {
      expect(request.headers()["x-csrf-token"]).toBe(csrf);
      signedIn = false;
      data = { authenticated: false };
    } else if (path === "/api/ask") {
      expect(request.headers()["x-csrf-token"]).toBe(csrf);
      expect(request.headers().authorization).toBeUndefined();
      data = {
        answer: { status: "insufficient_evidence", claims: [], missing_evidence: "Fixture abstention." },
        sources: [], receipt: { calls: [] }, timings: {}
      };
    } else throw new Error(`Unexpected operation: ${request.method()} ${path}`);
    await route.fulfill({ json: data });
  });
  await page.goto("/");
  await expect(page.locator("#login-form")).toBeVisible();
  await page.getByLabel("Service access token").fill(token);
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(page.locator("#login-form")).toBeHidden();
  await expect(page.locator("#access-token")).toHaveValue("");
  await page.locator("#question").fill("Offline service question");
  await page.locator("#send").click();
  await expect(page.locator("#answer")).toHaveText("Fixture abstention.");
  expect(calls.every((call) => !call.url.includes(token) && !call.url.includes(csrf))).toBe(true);
  expect(await page.evaluate(() => [localStorage.length, sessionStorage.length])).toEqual([0, 0]);
  await page.getByRole("button", { name: "Sign out", exact: true }).click();
  await expect(page.locator("#login-form")).toBeVisible();
  await expect(page.locator("#results")).toBeHidden();
  await expect(page.locator("#question")).toHaveValue("");
});

test("section-only sources have honest locators and exact witness quotes", async ({ page }) => {
  const quote = "A source witness with <untrusted markup>.";
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    await route.fulfill({ json: path === "/api/health"
      ? { corpus: { ready: true, papers: 1 }, generator: { configured: true } }
      : {
        answer: {
          status: "answered",
          claims: [{ text: "A fixture claim.", citations: ["section-1"],
            support: [{ chunk_id: "section-1", quote }] }]
        },
        sources: [{ chunk: {
          id: "section-1", paper_id: "benchmark-paper", title: "Section fixture",
          page_start: null, page_end: null, section: "Methods, paragraph 4",
          text: quote, source_url: "https://aclanthology.org/fixture/"
        } }],
        receipt: { calls: [] }, timings: {}
      }
    });
  });
  await page.goto("/");
  await page.locator("#question").fill("Section question");
  await page.locator("#send").click();
  await expect(page.locator("#source-count")).toHaveText("1 passage");
  await expect(page.locator("#evidence-1")).toContainText("Methods, paragraph 4");
  await expect(page.locator("#evidence-1")).not.toContainText("PDF page");
  await expect(page.locator("#evidence-1 a")).toHaveAttribute("href", "https://aclanthology.org/fixture/");
  await expect(page.locator("#evidence-1 a")).not.toHaveAttribute("href", /page=/);
  await page.getByText("Source witness quotes", { exact: true }).click();
  await expect(page.locator("#answer blockquote")).toHaveText(`[1] ${quote}`);
  await expect(page.locator("#answer untrusted")).toHaveCount(0);
});

for (const placement of ["retrieval", "trace", "receipt"]) {
  test(`citations retain ${placement} release provenance, while bare search loads current evidence`, async ({ page }) => {
    const release = { release_id: "offline-release-1" };
    const receipt = placement === "receipt" ? { corpus_release: release }
      : { retrieval: placement === "trace" ? { trace: { corpus_release: release } } : { corpus_release: release } };
    const loads = [];
    const chunk = {
      id: "shared-chunk-id", paper_id: "fixture-paper", title: "Versioned fixture",
      page_start: 2, page_end: 2, text: "Evidence provided with the answer.",
      source_url: "https://arxiv.org/abs/2401.00001v1"
    };
    await page.route("**/api/**", async (route) => {
      const url = new URL(route.request().url());
      let data;
      if (url.pathname === "/api/health") {
        data = { corpus: { ready: true, papers: 1 }, generator: { configured: true } };
      } else if (url.pathname.startsWith("/api/chunks/")) {
        loads.push(url.searchParams.get("release_id"));
        data = { ...chunk, text: url.searchParams.has("release_id") ? "Archived fixture passage." : "Current fixture passage." };
      } else if (url.pathname === "/api/search") {
        data = [{ chunk }];
      } else if (url.pathname === "/api/ask") {
        data = {
          answer: { status: "answered", short_answer: "UNCITED SHORT ANSWER MUST NOT BE DISPLAYED",
            claims: [{ text: "A cited fixture claim.", citations: [chunk.id] }] },
          sources: [{ chunk }], receipt, timings: {}
        };
      } else throw new Error(`Unexpected operation: ${url.pathname}`);
      await route.fulfill({ json: data });
    });
    await page.goto("/");
    await page.locator("#question").fill("Versioned fixture question");
    await page.locator("#send").click();
    await expect(page.locator("#receipt")).toContainText("Corpus release: offline-release-1");
    await expect(page.locator("#answer")).not.toContainText("UNCITED SHORT ANSWER");
    await page.getByRole("link", { name: "Read source 1" }).click();
    await expect(page.locator(".source-verification")).toContainText("Archived fixture passage.");
    expect(loads).toEqual(["offline-release-1"]);
    await page.locator("#search").click();
    await expect(page.locator("#receipt")).toBeEmpty();
    await page.getByText("Load current indexed passage", { exact: true }).click();
    await expect(page.locator(".source-verification")).toContainText("Current fixture passage.");
    await expect(page.locator(".source-verification")).toContainText("no pinned historical release");
    expect(loads).toEqual(["offline-release-1", null]);
  });
}

test("search and answer extraction warnings remain literal text and unknown quality stays unknown", async ({ page }) => {
  const warning = '<img src="https://attacker.invalid/probe" onerror="window.warningExecuted=true"> Table layout may be unreliable.';
  await page.addInitScript(() => { window.warningExecuted = false; });
  const chunk = {
    id: "partial-source", paper_id: "partial-paper", title: "Partial extraction fixture",
    page_start: 2, page_end: 2, text: "A synthetic source passage.",
    source_url: "https://arxiv.org/abs/2401.00001v1"
  };
  const hits = [
    { chunk, extraction: { parser: "fixture-parser", paper_qualification: "partial",
      warnings: [warning], omitted_warnings: 2 } },
    { chunk: { ...chunk, id: "unknown-source", title: "Unknown extraction fixture" } }
  ];
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    await route.fulfill({ json: path === "/api/health"
      ? { corpus: { ready: true, papers: 2 }, generator: { configured: true } }
      : path === "/api/search" ? hits : {
        answer: { status: "answered", claims: [{
          text: "A cited fixture statement.", citations: [chunk.id],
          support: [{ chunk_id: chunk.id, quote: chunk.text }]
        }] }, sources: hits, receipt: { calls: [] }, timings: {}
      }
    });
  });
  await page.goto("/");
  await page.locator("#question").fill("Extraction fixture question");
  for (const button of ["#search", "#send"]) {
    await page.locator(button).click();
    await expect(page.locator("#result-heading")).toHaveText(button === "#search" ? "Search results" : "Answer");
    const note = page.locator("#evidence-1 .extraction-note");
    await expect(note).toContainText("Paper extraction marked partial");
    await expect(note).toContainText("Parser: fixture-parser");
    await expect(note).toContainText("Selected-page/global warnings:");
    await expect(note.locator("li")).toHaveText(warning);
    await expect(note).toContainText("Additional extraction warnings omitted: 2.");
    await expect(note.locator("img, script")).toHaveCount(0);
    await expect(page.locator("#evidence-2 .extraction-note")).toHaveCount(0);
    expect(await page.evaluate(() => window.warningExecuted)).toBe(false);
  }
});
