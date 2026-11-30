import { defineConfig } from "@playwright/test";

// 3100을 다른 프로세스가 쓰고 있으면 KAVA_E2E_WEB_PORT로 바꿔 띄운다. 목 API는 이 출처만 CORS로 허용한다.
const WEB_PORT = Number(process.env.KAVA_E2E_WEB_PORT ?? 3100);
const WEB_ORIGIN = `http://127.0.0.1:${WEB_PORT}`;

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  fullyParallel: false,
  use: {
    baseURL: WEB_ORIGIN,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  webServer: [
    {
      command: `KAVA_E2E_WEB_ORIGIN=${WEB_ORIGIN} node e2e/mock-kava-api.mjs`,
      url: "http://127.0.0.1:8100/readyz",
      reuseExistingServer: false,
    },
    {
      command: `NEXT_PUBLIC_KAVA_API_URL=http://127.0.0.1:8100 pnpm exec vinext dev --port ${WEB_PORT} --hostname 127.0.0.1`,
      url: WEB_ORIGIN,
      reuseExistingServer: false,
    },
  ],
});
