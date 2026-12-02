const { defineConfig } = require("@playwright/test");

module.exports = defineConfig({
  testDir: "./tests/browser",
  workers: 1,
  timeout: 30000,
  use: {
    baseURL: "http://127.0.0.1:8091",
    channel: process.env.CI ? undefined : "chrome",
    headless: true,
    trace: "off",
    video: "off"
  },
  webServer: {
    command: "uv run --no-sync paper-lens serve --port 8091",
    url: "http://127.0.0.1:8091/",
    reuseExistingServer: false,
    timeout: 30000
  }
});
