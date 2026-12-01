import { writeFile } from "node:fs/promises";

import { expect, test, type APIRequestContext, type Page } from "@playwright/test";

const MOCK_API = "http://127.0.0.1:8100";

/**
 * 완성된 답변 버블을 문구로 찾는다.
 *
 * `getByText`와 달리 `hasText`는 버블 전체의 텍스트를 보므로, 마크다운 렌더링이 문장을
 * 여러 DOM 노드로 쪼개도 놓치지 않는다. `:not(.streaming)`으로 좁히는 것도 중요하다.
 * 짧은 답변은 델타 한 조각으로 다 도착하기 때문에, 이 조건이 없으면 done이 오기 전
 * (즉 history_reset이 아직 적용되지 않은 시점)에 어서션이 통과해 뒤따르는 "이전 답변이
 * 사라졌다" 검사가 경합으로 깨진다.
 */
function answerBubble(page: Page, text: string) {
  return page.locator("article.message.assistant:not(.pending):not(.streaming)", { hasText: text });
}

const PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9Z4h8AAAAASUVORK5CYII=";

/** 이름만 다른 1x1 PNG. 업로드마다 목이 새 image_id를 주므로 이름이 같아도 서로 다른 이미지다. */
function png(name: string) {
  return { name, mimeType: "image/png", buffer: Buffer.from(PNG_BASE64, "base64") };
}

/** 미리보기 패널에 보이는 이미지들의 이름을 화면 순서대로 읽는다. */
async function previewNames(page: Page) {
  const alts = await page.locator("#current-image-panel .image-card img").evaluateAll((images) =>
    images.map((image) => image.getAttribute("alt") ?? ""),
  );
  return alts.map((alt) => alt.replace(/ 미리보기$/, ""));
}

/**
 * 접힌 이미지 패널을 펼친다. 턴이 성공하면 패널이 답을 가리지 않게 접히므로, 보낸 뒤에
 * 이미지를 살펴보거나 빼려면 먼저 이걸 부른다. 접혀 있었다는 것 자체도 함께 확인한다.
 */
async function openImagePanel(page: Page) {
  await expect(page.locator("#current-image-panel")).toHaveCount(0);
  // 접근 가능한 이름은 탭 글자("이미지" 또는 "이미지 N장")로 시작한다.
  await page.getByRole("button", { name: /^이미지( \d장)? 미리보기 열기$/ }).click();
  await expect(page.locator("#current-image-panel")).toBeVisible();
}

/** 화면의 세션 목록 행들. */
function sessionRows(page: Page) {
  return page.getByRole("navigation", { name: "저장된 대화" }).locator(".session-row");
}

/**
 * 메시지를 보내고, 그 턴의 스트림 요청 본문을 돌려준다. 화면만 봐서는 후속 질문이 이미지를
 * 다시 보냈는지 알 수 없으므로 요청 본문으로 계약(images, clear_images)을 직접 확인한다.
 */
async function sendAndCapture(page: Page, text: string) {
  const turnRequest = page.waitForRequest(
    (request) => request.method() === "POST" && request.url().endsWith("/turns/stream"),
  );
  await page.getByLabel("메시지 입력").fill(text);
  await page.getByLabel("메시지 보내기").click();
  return (await turnRequest).postDataJSON() as {
    request_id: string;
    question: string;
    images?: Array<{ image_id: string }>;
    clear_images?: boolean;
  };
}

test("텍스트 멀티 턴과 새 대화를 처리한다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();

  const composer = page.getByLabel("메시지 입력");
  await composer.fill("내 이름은 민수야");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 내 이름은 민수야")).toHaveCount(1);

  await composer.fill("내 이름을 기억해?");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 내 이름을 기억해?")).toHaveCount(1);
  await expect(page.locator("article.message.user")).toHaveCount(2);
  // pending 버블도 article.message.assistant라서, 스트리밍 중에 세면 카운트가 어긋난다.
  await expect(page.locator("article.message.assistant:not(.pending)")).toHaveCount(2);

  await page.getByRole("button", { name: "새 대화" }).click();
  await expect(page.getByText("무엇을 함께 살펴볼까요?")).toBeVisible();
});

test("이미지 등록, 문맥 초기화, 이미지 해제를 처리한다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  const composer = page.getByLabel("메시지 입력");
  await composer.fill("먼저 텍스트 질문");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 먼저 텍스트 질문")).toHaveCount(1);

  await page.getByLabel("이미지 첨부").click();
  await page.locator('input[type="file"]').setInputFiles({
    name: "sample.png",
    mimeType: "image/png",
    buffer: Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9Z4h8AAAAASUVORK5CYII=",
      "base64",
    ),
  });
  const imagePreview = page.getByRole("img", { name: "sample.png 미리보기" });
  await expect(imagePreview).toBeVisible();
  const localPreviewUrl = await imagePreview.getAttribute("src");
  expect(localPreviewUrl).toMatch(/^blob:/);
  await expect(page.getByText("이미지 묶음을 바꿔 보내면 이전 대화 문맥이 초기화됩니다.")).toBeVisible();
  await composer.fill("이 이미지가 뭐야?");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "이미지 문맥에서 답변했습니다: 이 이미지가 뭐야?")).toHaveCount(1);
  await expect(answerBubble(page, "로컬 모델 답변: 먼저 텍스트 질문")).toHaveCount(0);
  // 답을 가리지 않게 패널은 접히고, 다시 펼치면 브라우저가 그렸던 미리보기를 그대로 쓴다.
  await expect(imagePreview).toHaveCount(0);
  await openImagePanel(page);
  await expect(imagePreview).toBeVisible();
  await expect(imagePreview).toHaveAttribute("src", localPreviewUrl!);
  await expect(page.getByText("KLaVA가 보는 현재 이미지")).toBeVisible();

  await page.getByRole("button", { name: "이미지 미리보기 닫기" }).click();
  await expect(imagePreview).toHaveCount(0);
  await page.getByRole("button", { name: "이미지 미리보기 열기" }).click();
  await expect(imagePreview).toBeVisible();

  await page.getByRole("button", { name: "해제" }).click();
  await composer.fill("이제 텍스트로 답해줘");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 이제 텍스트로 답해줘")).toHaveCount(1);
  await expect(answerBubble(page, "이미지 문맥에서 답변했습니다: 이 이미지가 뭐야?")).toHaveCount(0);
});

test("마크다운 답변을 표, 제목, 리스트로 렌더한다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.getByLabel("메시지 입력").fill("마크다운으로 정리해줘");
  await page.getByLabel("메시지 보내기").click();

  const bubble = answerBubble(page, "로컬 모델 답변: 마크다운으로 정리해줘");
  await expect(bubble).toHaveCount(1);

  // 마크다운 문법이 태그로 바뀌었는지 본다.
  await expect(bubble.locator(".markdown h3")).toHaveText("온디바이스 모델 비교");
  await expect(bubble.locator(".markdown-table-scroll")).toHaveCount(1);
  await expect(bubble.locator("table thead th")).toHaveCount(5);
  await expect(bubble.locator("table thead th").first()).toHaveText("모델");
  await expect(bubble.locator("table tbody tr")).toHaveCount(3);
  await expect(bubble.locator(".markdown > ul > li")).toHaveCount(2);
  // 들여쓴 줄이 중첩 리스트로 살아남았다는 뜻이다. SSE 파서가 선행 공백을 깎아 버리면
  // 이 리스트가 평평해져서 카운트가 0이 된다.
  await expect(bubble.locator(".markdown ul ul > li")).toHaveCount(1);
  await expect(bubble.locator(".markdown blockquote")).toContainText("문서용 예시 값");
  await expect(bubble.locator(".markdown code")).toHaveText("--ocr-merge");

  // 원문 문법 문자가 화면 텍스트로 새지 않는다.
  const shown = await bubble.innerText();
  expect(shown).not.toContain("###");
  expect(shown).not.toContain("|---");
  expect(shown).not.toContain("| 모델 |");
  expect(shown).not.toContain("`--ocr-merge`");

  // 표는 래퍼 안에서만 넘친다. 레이아웃 전체가 옆으로 밀리면 안 된다.
  const tableScrolls = await bubble
    .locator(".markdown-table-scroll")
    .evaluate((element) => element.scrollWidth > element.clientWidth);
  expect(tableScrolls).toBe(true);
  const pageOverflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(pageOverflow).toBeLessThanOrEqual(1);
});

test("델타를 이어붙여 답변이 완성되기 전에 보여준다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.getByLabel("메시지 입력").fill("마크다운으로 스트리밍을 확인하자");
  await page.getByLabel("메시지 보내기").click();

  // 첫 델타가 오기 전에는 pending 버블이 진행 단계를 대신 보여준다. 목이 progress 두 개를
  // 90ms 간격으로 먼저 보내므로 이 구간이 200ms 가까이 열려 있다.
  await expect(page.locator("article.message.assistant.pending")).toBeVisible();

  // 델타가 도착하면 pending은 물러나고, 아직 자라는 중인 버블이 부분 텍스트를 들고 나온다.
  // 이 어서션이 통과하는 것 자체가 "답변이 완성되기 전에 화면에 보였다"는 증거다.
  // .streaming 클래스는 done 이벤트가 오는 순간 사라지기 때문이다.
  const streaming = page.locator("article.message.assistant.streaming");
  await expect(streaming).toContainText("로컬 모델 답변: 마크다운으로 스트리밍을 확인하자");
  await expect(page.locator("article.message.assistant.pending")).toHaveCount(0);

  // 아직 자라는 중인 텍스트만으로도 중첩 리스트가 만들어진다. 즉 들여쓰기 공백이 SSE
  // 전송 구간에서 살아남았다는 뜻이다. 이 검사는 done이 오기 전에만 의미가 있다. done의
  // answer가 최종 진실이라 스트리밍이 끝나면 어차피 온전한 원문으로 교체되기 때문이다.
  await expect(streaming.locator(".markdown ul ul > li")).toHaveCount(1);
  // 부분 마크다운도 렌더된다. 표가 아직 다 오지 않았어도 앞쪽 블록은 이미 태그가 되어 있다.
  await expect(streaming.locator(".markdown h3")).toHaveText("온디바이스 모델 비교");

  // done이 오면 표식이 내려가고 answer로 확정된다. 마지막 조각까지 도착했는지 함께 본다.
  await expect(streaming).toHaveCount(0);
  await expect(answerBubble(page, "위 수치는 문서용 예시 값이다")).toHaveCount(1);
});

test("CRLF 프레임과 빈 줄 없이 끝나는 스트림도 답변으로 받는다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  // 목이 이 질문에만 CRLF로 프레임을 끊고, done 프레임 뒤 빈 줄을 빼고 연결을 닫는다.
  await page.getByLabel("메시지 입력").fill("거친 스트림으로 답해줘");
  await page.getByLabel("메시지 보내기").click();

  await expect(answerBubble(page, "로컬 모델 답변: 거친 스트림으로 답해줘")).toHaveCount(1);
  // done을 놓치면 이 배너가 뜬다. 스트림을 정상 종료로 인식했는지 함께 확인한다.
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("모바일에서 대화 목록을 열고 닫는다", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.getByLabel("대화 목록 열기").click();
  await expect(page.getByRole("complementary", { name: "대화 목록" })).toHaveClass(/sidebar-open/);
  await page.getByLabel("대화 목록 닫기").first().click();
  await expect(page.getByRole("complementary", { name: "대화 목록" })).not.toHaveClass(/sidebar-open/);
});

test("여러 장을 한 번에 또는 한 장씩 넣고, 후속 질문은 같은 이미지로 이어 간다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  const fileInput = page.locator('input[type="file"]');

  // 파일 선택 창에서 두 장을 함께 고른 뒤, 한 장을 더 넣는다.
  await fileInput.setInputFiles([png("first.png"), png("second.png")]);
  await expect(page.getByRole("img", { name: "second.png 미리보기" })).toBeVisible();
  await fileInput.setInputFiles(png("third.png"));
  await expect(page.getByRole("img", { name: "third.png 미리보기" })).toBeVisible();
  expect(await previewNames(page)).toEqual(["first.png", "second.png", "third.png"]);
  await expect(page.getByText("보낼 이미지 3장")).toBeVisible();
  await expect(page.getByText("이미지 3/3")).toBeVisible();

  const first = await sendAndCapture(page, "세 장을 비교해줘");
  expect(first.images).toHaveLength(3);
  expect(new Set(first.images!.map((image) => image.image_id)).size).toBe(3);
  expect(first).not.toHaveProperty("clear_images");
  await expect(answerBubble(page, "이미지 문맥에서 답변했습니다: 세 장을 비교해줘 (이미지 3장)")).toHaveCount(1);
  const userBubble = page.locator("article.message.user").first();
  await expect(userBubble.locator(".inline-image-chip")).toHaveText(["▧ first.png", "▧ second.png", "▧ third.png"]);

  // 보낸 뒤에도 같은 순서로 남고, 목이 돌려준 종류가 장마다 붙는다.
  await openImagePanel(page);
  expect(await previewNames(page)).toEqual(["first.png", "second.png", "third.png"]);
  await expect(page.getByText("KLaVA가 보는 현재 이미지 3장")).toBeVisible();
  await expect(page.locator("#current-image-panel .image-card-meta span")).toHaveText(["사진", "문서", "차트"]);
  await expect(page.getByText("이미지 3장 문맥 사용 중")).toBeVisible();

  // 후속 질문은 이미지를 다시 보내지 않고, 대화도 이어진다.
  const followUp = await sendAndCapture(page, "두 번째 이미지만 다시 설명해줘");
  expect(followUp).not.toHaveProperty("images");
  expect(followUp).not.toHaveProperty("clear_images");
  await expect(answerBubble(page, "두 번째 이미지만 다시 설명해줘 (이미지 3장)")).toHaveCount(1);
  await expect(answerBubble(page, "세 장을 비교해줘 (이미지 3장)")).toHaveCount(1);
  await expect(page.locator("article.message.user").nth(1).locator(".inline-image-chip")).toHaveCount(0);

  // 세 장을 한꺼번에 해제하면 clear_images만 보내고, 서버의 history_reset에 맞춰 대화가 비워진다.
  await openImagePanel(page);
  await page.getByRole("button", { name: "해제" }).click();
  await expect(page.getByText("다음 턴부터 이미지 문맥 해제")).toBeVisible();
  const cleared = await sendAndCapture(page, "이제 텍스트로만 답해줘");
  expect(cleared.clear_images).toBe(true);
  expect(cleared).not.toHaveProperty("images");
  await expect(answerBubble(page, "로컬 모델 답변: 이제 텍스트로만 답해줘")).toHaveCount(1);
  await expect(answerBubble(page, "세 장을 비교해줘")).toHaveCount(0);
  await expect(page.getByRole("complementary", { name: "현재 이미지" })).toHaveCount(0);
  await expect(page.getByText("텍스트 대화")).toBeVisible();
});

test("보내기 전에 한 장을 빼고, 네 번째 이미지는 받지 않는다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  const fileInput = page.locator('input[type="file"]');

  await fileInput.setInputFiles([png("a.png"), png("b.png"), png("c.png")]);
  await expect(page.getByRole("img", { name: "c.png 미리보기" })).toBeVisible();

  // 이미 세 장이면 첨부 버튼은 파일 창 대신 안내를 띄운다.
  await page.getByLabel("이미지 첨부").click();
  await expect(page.getByRole("status")).toHaveText(/최대 3장까지/);
  // 파일 창을 거쳐 네 번째가 들어와도 받지 않는다.
  await fileInput.setInputFiles(png("d.png"));
  await expect(page.getByRole("status")).toHaveText(/최대 3장까지/);
  expect(await previewNames(page)).toEqual(["a.png", "b.png", "c.png"]);

  // 가운데 한 장을 키보드로 빼면 나머지 순서는 그대로고, 안내는 비고, 초점은 다음 카드의 빼기 버튼으로 간다.
  await page.getByRole("button", { name: "b.png 빼기" }).press("Enter");
  expect(await previewNames(page)).toEqual(["a.png", "c.png"]);
  await expect(page.getByRole("status")).toHaveText("");
  await expect(page.getByRole("button", { name: "c.png 빼기" })).toBeFocused();

  const sent = await sendAndCapture(page, "두 장만 봐줘");
  expect(sent.images).toHaveLength(2);
  await expect(answerBubble(page, "두 장만 봐줘 (이미지 2장)")).toHaveCount(1);

  // 붙어 있는 묶음에서 한 장을 빼면 새 목록을 보내고, 서버의 history_reset에 맞춰 이전 대화가 사라진다.
  await openImagePanel(page);
  await page.getByRole("button", { name: "a.png 빼기" }).click();
  await expect(page.getByText("이미지 묶음을 바꿔 보내면 이전 대화 문맥이 초기화됩니다.")).toBeVisible();
  const narrowed = await sendAndCapture(page, "남은 한 장만 설명해줘");
  expect(narrowed.images).toEqual([sent.images![1]]);
  await expect(answerBubble(page, "남은 한 장만 설명해줘 (이미지 1장)")).toHaveCount(1);
  await expect(answerBubble(page, "두 장만 봐줘")).toHaveCount(0);
  await openImagePanel(page);
  expect(await previewNames(page)).toEqual(["c.png"]);

  // 고른 파일 중 자리가 남는 만큼만 받는다.
  await fileInput.setInputFiles([png("e.png"), png("f.png"), png("g.png")]);
  await expect(page.getByRole("status")).toHaveText(/앞의 2장만/);
  expect(await previewNames(page)).toEqual(["c.png", "e.png", "f.png"]);

  // 붙어 있던 c 뒤에 두 장을 이어 붙인 묶음을 보내면 세 id가 순서대로 가고 대화는 새로 시작한다.
  const extended = await sendAndCapture(page, "세 장으로 늘려서 봐줘");
  expect(extended.images).toHaveLength(3);
  expect(extended.images![0]).toEqual(narrowed.images![0]);
  expect(new Set(extended.images!.map((image) => image.image_id)).size).toBe(3);
  await expect(answerBubble(page, "세 장으로 늘려서 봐줘 (이미지 3장)")).toHaveCount(1);
  await expect(answerBubble(page, "남은 한 장만 설명해줘")).toHaveCount(0);
  await openImagePanel(page);
  expect(await previewNames(page)).toEqual(["c.png", "e.png", "f.png"]);
  await expect(page.getByText("KLaVA가 보는 현재 이미지 3장")).toBeVisible();
});

test("여러 장이 붙은 대화를 다시 열면 모든 이미지를 순서대로 보여 준다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.locator('input[type="file"]').setInputFiles([png("left.png"), png("right.png")]);
  const sent = await sendAndCapture(page, "두 장의 차이를 알려줘");
  await expect(answerBubble(page, "두 장의 차이를 알려줘 (이미지 2장)")).toHaveCount(1);

  await page.reload();
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await expect(answerBubble(page, "두 장의 차이를 알려줘 (이미지 2장)")).toHaveCount(1);
  await expect(page.getByText("이미지 2장 문맥 사용 중")).toBeVisible();

  await page.getByRole("button", { name: "이미지 2장 미리보기 열기" }).click();
  expect(await previewNames(page)).toEqual(["연결된 이미지 1", "연결된 이미지 2"]);
  for (const [index, image] of sent.images!.entries()) {
    await expect(page.getByRole("img", { name: `연결된 이미지 ${index + 1} 미리보기` })).toHaveAttribute(
      "src",
      new RegExp(`/v1/assets/${image.image_id}$`),
    );
  }
  await expect(page.locator("#current-image-panel .image-card-meta span")).toHaveText(["사진", "문서"]);

  // 복원한 묶음을 바꾸지 않은 후속 질문은 이미지를 보내지 않고 그대로 이어 간다.
  const followUp = await sendAndCapture(page, "왼쪽 이미지만 다시 봐줘");
  expect(followUp).not.toHaveProperty("images");
  await expect(answerBubble(page, "왼쪽 이미지만 다시 봐줘 (이미지 2장)")).toHaveCount(1);
  await expect(answerBubble(page, "두 장의 차이를 알려줘 (이미지 2장)")).toHaveCount(1);

  // 이름을 모르는 이미지는 자리로 부르므로, 첫 장을 빼면 남은 장이 "연결된 이미지 1"이 된다.
  await openImagePanel(page);
  await page.getByRole("button", { name: "1번째 이미지 연결된 이미지 1 빼기" }).click();
  expect(await previewNames(page)).toEqual(["연결된 이미지 1"]);
  await expect(page.getByRole("img", { name: "연결된 이미지 1 미리보기" })).toHaveAttribute(
    "src",
    new RegExp(`/v1/assets/${sent.images![1].image_id}$`),
  );
  const narrowed = await sendAndCapture(page, "오른쪽 이미지만 봐줘");
  expect(narrowed.images).toEqual([sent.images![1]]);
  await expect(answerBubble(page, "오른쪽 이미지만 봐줘 (이미지 1장)")).toHaveCount(1);
  await expect(page.locator("article.message.user .inline-image-chip")).toHaveText(["▧ 연결된 이미지 1"]);
});

test("목 API가 실제 계약처럼 잘못된 이미지 목록과 모르는 필드를 422로 거절한다", async ({ request }) => {
  const api = MOCK_API;
  const turn = (body: Record<string, unknown>) =>
    request.post(`${api}/v1/sessions/contract-check/turns`, { data: { request_id: crypto.randomUUID(), question: "확인", ...body } });

  const fourImages = await turn({ images: ["a", "b", "c", "d"].map((id) => ({ image_id: id })) });
  expect(fourImages.status()).toBe(422);
  expect((await fourImages.json()).code).toBe("invalid_request");

  const duplicated = await turn({ images: [{ image_id: "a" }, { image_id: "a" }] });
  expect(duplicated.status()).toBe(422);

  const legacy = await turn({ image: { image_id: "a" } });
  expect(legacy.status()).toBe(422);
  const legacyClear = await turn({ clear_image: true });
  expect(legacyClear.status()).toBe(422);

  const streamed = await request.post(`${api}/v1/sessions/contract-check/turns/stream`, {
    data: { request_id: crypto.randomUUID(), question: "확인", images: [{ image_id: "a" }, { image_id: "a" }] },
  });
  expect(streamed.status()).toBe(422);

  // 올라온 적 없는 id는 실제 서버처럼 JSON 경로는 404, 스트림 경로는 error 이벤트다.
  const unknown = await turn({ images: [{ image_id: "never-uploaded" }] });
  expect(unknown.status()).toBe(404);
  expect((await unknown.json()).code).toBe("asset_not_found");
  const unknownStream = await request.post(`${api}/v1/sessions/contract-check/turns/stream`, {
    data: { request_id: crypto.randomUUID(), question: "확인", images: [{ image_id: "never-uploaded" }] },
  });
  expect(await unknownStream.text()).toContain("event: error");
  expect((await request.get(`${api}/v1/assets/never-uploaded`)).status()).toBe(404);

  const ids: string[] = [];
  for (const name of ["x.png", "y.png", "z.png"]) {
    const uploaded = await request.post(`${api}/v1/assets`, { multipart: { file: png(name) } });
    expect(uploaded.status()).toBe(201);
    ids.push((await uploaded.json()).image_id);
  }
  expect((await request.get(`${api}/v1/assets/${ids[0]}`)).status()).toBe(200);
  const threeImages = await turn({ images: ids.map((id) => ({ image_id: id })) });
  expect(threeImages.status()).toBe(200);
  expect((await threeImages.json()).active_images.map((image: { image_id: string }) => image.image_id)).toEqual(ids);
});

test("보내는 동안에는 대화 전환, 새 대화, 삭제를 잠그고 끝나면 풀고 패널을 접는다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.getByLabel("메시지 입력").fill("첫 대화");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 첫 대화")).toHaveCount(1);
  await page.locator("button.new-chat").click();
  await expect(sessionRows(page)).toHaveCount(2);

  // 목은 이 이름의 업로드를 1.5초 붙잡아 둔다. 그동안 잠금 상태를 확인한다.
  await page.locator('input[type="file"]').setInputFiles(png("slow-upload-lock.png"));
  await expect(page.locator("#current-image-panel")).toBeVisible();
  await page.getByLabel("메시지 입력").fill("잠금 확인");
  // 보내기와 같은 틱에 다른 대화를 눌러도(버튼이 잠기기 직전) 대화가 바뀌지 않는다.
  const firstConversation = sessionRows(page).filter({ hasText: "첫 대화" }).locator("button").first();
  await expect(page.getByLabel("메시지 보내기")).toBeEnabled();
  await page.evaluate(() => {
    document.querySelector<HTMLButtonElement>('[aria-label="메시지 보내기"]')!.click();
    const rows = Array.from(document.querySelectorAll<HTMLElement>(".session-row"));
    rows.find((row) => row.textContent?.includes("첫 대화"))!.querySelector("button")!.click();
  });
  await expect(page.locator(".session-row.active")).toHaveText(/새 대화/);
  await expect(firstConversation).toBeDisabled();
  // 진행 문구의 분모는 이번에 올리는 파일 수다.
  await expect(page.getByText("이미지를 올리는 중 (1/1)")).toBeVisible();

  // 숨은 파일 입력은 탭 순서와 낭독 대상에서 빠져 있고, 보내는 중에는 잠긴다.
  const fileInput = page.locator('input[type="file"]');
  await expect(fileInput).toBeDisabled();
  await expect(fileInput).toHaveAttribute("tabindex", "-1");
  await expect(fileInput).toHaveAttribute("aria-hidden", "true");
  await expect(page.getByLabel("이미지 첨부")).toBeDisabled();

  const locked = "답변을 받는 동안에는 대화를 바꾸거나 지울 수 없습니다.";
  await expect(page.locator("button.new-chat")).toBeDisabled();
  await expect(page.locator("button.new-chat")).toHaveAttribute("title", locked);
  await expect(page.getByText(locked)).toBeVisible();
  for (const row of await sessionRows(page).all()) {
    await expect(row.locator("button").first()).toBeDisabled();
    await expect(row.locator("button.delete-chat")).toBeDisabled();
  }

  // 답이 끝나면 모두 풀리고, 답을 가리지 않게 이미지 패널은 접힌다.
  await expect(answerBubble(page, "잠금 확인 (이미지 1장)")).toHaveCount(1);
  await expect(page.locator("button.new-chat")).toBeEnabled();
  await expect(page.getByText(locked)).toHaveCount(0);
  for (const row of await sessionRows(page).all()) {
    await expect(row.locator("button").first()).toBeEnabled();
    await expect(row.locator("button.delete-chat")).toBeEnabled();
  }
  await expect(page.locator("#current-image-panel")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "이미지 미리보기 열기" })).toBeVisible();
  await expect(fileInput).toBeEnabled();

  // 다른 대화를 열면 이전 대화의 메시지와 이미지가 남지 않는다.
  await sessionRows(page).filter({ hasText: "첫 대화" }).locator("button").first().click();
  await expect(answerBubble(page, "로컬 모델 답변: 첫 대화")).toHaveCount(1);
  await expect(answerBubble(page, "잠금 확인")).toHaveCount(0);
  await expect(page.getByRole("complementary", { name: "현재 이미지" })).toHaveCount(0);
});

test("보내기 버튼을 같은 순간 두 번 눌러도 턴은 한 번만 보낸다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  let turnRequests = 0;
  page.on("request", (sent) => {
    if (sent.url().endsWith("/turns/stream")) turnRequests += 1;
  });
  await page.getByLabel("메시지 입력").fill("두 번 누르기 확인");
  await expect(page.getByLabel("메시지 보내기")).toBeEnabled();
  // 같은 틱 안의 두 클릭이다. 상태 값으로만 막으면 둘째 클릭도 아직 낡은 값을 보고 통과한다.
  await page.getByLabel("메시지 보내기").evaluate((button: HTMLButtonElement) => {
    button.click();
    button.click();
  });
  await expect(answerBubble(page, "로컬 모델 답변: 두 번 누르기 확인")).toHaveCount(1);
  await expect(page.getByLabel("메시지 입력")).toBeEnabled();
  expect(turnRequests).toBe(1);
  await expect(page.locator("article.message.user")).toHaveCount(1);
});

test("대화의 첫 조회가 끝나기 전에는 보낼 수 없고, 끝나면 이전 기록 뒤에 이어 보낸다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.getByLabel("메시지 입력").fill("이전 기록");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 이전 기록")).toHaveCount(1);

  // 새로고침 뒤 첫 세션 조회를 붙잡아 둔다. 이 조회가 끝나기 전에 보내면 조회 결과가 낡은 것으로
  // 버려져 "이전 기록"이 화면에서 영영 사라지므로, 그동안 보내기 버튼을 잠근다.
  let release = () => {};
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const sessionUrl = /\/v1\/sessions\/[^/]+$/;
  await page.route(sessionUrl, async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    await gate;
    await route.continue();
  });
  const heldGet = page.waitForRequest((request) => request.method() === "GET" && sessionUrl.test(request.url()));
  await page.reload();
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await heldGet;

  const send = page.getByLabel("메시지 보내기");
  await page.getByLabel("메시지 입력").fill("조회 뒤 질문");
  await expect(send).toBeDisabled();
  await expect(send).toHaveAttribute("title", "대화를 불러오는 중입니다.");

  release();
  await expect(answerBubble(page, "로컬 모델 답변: 이전 기록")).toHaveCount(1);
  await expect(send).toBeEnabled();
  await send.click();
  await expect(answerBubble(page, "로컬 모델 답변: 조회 뒤 질문")).toHaveCount(1);
  await expect(answerBubble(page, "로컬 모델 답변: 이전 기록")).toHaveCount(1);
  await expect(page.locator("article.message.user")).toHaveCount(2);
});

test("대화를 지우는 동안에는 보내기와 다른 삭제를 막는다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.getByLabel("메시지 입력").fill("지워질 대화");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 지워질 대화")).toHaveCount(1);
  await page.locator("button.new-chat").click();
  await page.getByLabel("메시지 입력").fill("남는 대화");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 남는 대화")).toHaveCount(1);

  // 삭제 응답을 붙잡아 둔다. 그동안 보내면 지워질 대화에 턴이 들어가 서버에만 남는다.
  let release = () => {};
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const sessionUrl = /\/v1\/sessions\/[^/]+$/;
  await page.route(sessionUrl, async (route) => {
    if (route.request().method() !== "DELETE") return route.continue();
    await gate;
    await route.continue();
  });
  await page.getByRole("button", { name: "지워질 대화 삭제" }).click();

  const send = page.getByLabel("메시지 보내기");
  await page.getByLabel("메시지 입력").fill("삭제 중 질문");
  await expect(send).toBeDisabled();
  await expect(send).toHaveAttribute("title", "대화를 지우는 동안에는 보낼 수 없습니다.");
  for (const row of await sessionRows(page).all()) {
    await expect(row.locator("button.delete-chat")).toBeDisabled();
  }

  release();
  await expect(sessionRows(page).filter({ hasText: "지워질 대화" })).toHaveCount(0);
  await expect(send).toBeEnabled();
  await send.click();
  await expect(answerBubble(page, "로컬 모델 답변: 삭제 중 질문")).toHaveCount(1);
  await expect(sessionRows(page).locator("button.delete-chat").first()).toBeEnabled();
});

test("서버가 삭제를 거절하면 목록에 남기고 오류를 보여 준다", async ({ page, request }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.getByLabel("메시지 입력").fill("지울 대화");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 지울 대화")).toHaveCount(1);
  const sessionId = await page.evaluate(
    () => (JSON.parse(localStorage.getItem("kava.local.sessions.v1") ?? "[]") as Array<{ id: string }>)[0].id,
  );

  // 다른 창구(API)가 같은 대화에 느린 턴을 보내 서버에서 처리 중으로 만든다.
  const slowTurn = request.post(`${MOCK_API}/v1/sessions/${sessionId}/turns`, {
    data: { request_id: crypto.randomUUID(), question: "느린 답변 부탁해" },
  });
  await expect
    .poll(async () => (await (await request.get(`${MOCK_API}/__e2e/busy`)).json()) as string[])
    .toContain(sessionId);
  // 처리 중인 대화에 두 번째 턴을 보내면 실제 서버처럼 409다.
  const second = await request.post(`${MOCK_API}/v1/sessions/${sessionId}/turns`, {
    data: { request_id: crypto.randomUUID(), question: "동시에 하나 더" },
  });
  expect(second.status()).toBe(409);
  expect((await second.json()).code).toBe("session_busy");

  await page.getByRole("button", { name: "지울 대화 삭제" }).click();
  await expect(page.getByRole("alert")).toContainText("\"지울 대화\" 대화를 지우지 못했습니다.");
  await expect(page.getByRole("alert")).toContainText("이미 처리 중입니다");
  await expect(sessionRows(page)).toHaveCount(1);
  await expect(sessionRows(page).filter({ hasText: "지울 대화" })).toHaveCount(1);
  await expect(answerBubble(page, "로컬 모델 답변: 지울 대화")).toHaveCount(1);

  // 서버에 없는 대화(404 session_not_found)는 이미 지워진 것으로 보고 목록에서 뺀다.
  await page.locator("button.new-chat").click();
  await expect(sessionRows(page)).toHaveCount(2);
  const sessionUrl = /\/v1\/sessions\/[^/]+$/;
  await page.route(sessionUrl, (route) =>
    route.request().method() === "DELETE"
      ? route.fulfill({
          status: 404,
          contentType: "application/json",
          headers: { "access-control-allow-origin": "*" },
          body: JSON.stringify({ code: "session_not_found", detail: "세션이 없습니다." }),
        })
      : route.continue(),
  );
  await page.getByRole("button", { name: "새 대화 삭제" }).click();
  await expect(sessionRows(page)).toHaveCount(1);
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.unroute(sessionUrl);

  // 서버에 닿지 못하면(백엔드가 꺼진 경우) 예전처럼 화면 목록에서는 지운다. 서버의 대화는 그대로다.
  await page.route(sessionUrl, (route) => (route.request().method() === "DELETE" ? route.abort() : route.continue()));
  await page.getByRole("button", { name: "지울 대화 삭제" }).click();
  await expect(sessionRows(page).filter({ hasText: "지울 대화" })).toHaveCount(0);
  await expect(sessionRows(page)).toHaveCount(1);
  await expect(page.getByText("무엇을 함께 살펴볼까요?")).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.unroute(sessionUrl);
  expect((await slowTurn).status()).toBe(200);
  expect((await request.get(`${MOCK_API}/v1/sessions/${sessionId}`)).status()).toBe(200);
});

test("업로드가 실패하면 실패한 파일부터 다시 올리고 id를 순서대로 보낸다", async ({ page, request }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  const names = ["retry-first.png", "flaky-upload-retry.png", "retry-last.png"];
  const uploadLog = async () =>
    ((await (await request.get(`${MOCK_API}/__e2e/uploads`)).json()) as Array<{
      name: string;
      status: number;
      image_id: string | null;
    }>).filter((entry) => names.includes(entry.name));
  let turnRequests = 0;
  page.on("request", (sent) => {
    if (sent.url().endsWith("/turns/stream")) turnRequests += 1;
  });

  await page.locator('input[type="file"]').setInputFiles(names.map(png));
  await page.getByLabel("메시지 입력").fill("다시 보내기 확인");
  await page.getByLabel("메시지 보내기").click();
  await expect(page.getByRole("alert")).toContainText("서버 내부 오류");
  // 질문은 입력창으로 돌아오고, 턴 요청은 나가지 않았으며, 세 번째 파일은 시도조차 하지 않았다.
  await expect(page.getByLabel("메시지 입력")).toHaveValue("다시 보내기 확인");
  expect(turnRequests).toBe(0);
  expect((await uploadLog()).map((entry) => [entry.name, entry.status])).toEqual([
    ["retry-first.png", 201],
    ["flaky-upload-retry.png", 500],
  ]);
  await expect(page.locator("article.message")).toHaveCount(0);

  const retried = await sendAndCapture(page, "다시 보내기 확인");
  await expect(answerBubble(page, "다시 보내기 확인 (이미지 3장)")).toHaveCount(1);
  const log = await uploadLog();
  // 첫 파일은 다시 올리지 않았다. 실패한 파일과 아직 안 올린 파일만 올렸다.
  expect(log.map((entry) => [entry.name, entry.status])).toEqual([
    ["retry-first.png", 201],
    ["flaky-upload-retry.png", 500],
    ["flaky-upload-retry.png", 201],
    ["retry-last.png", 201],
  ]);
  const successful = log.filter((entry) => entry.status === 201).map((entry) => entry.image_id);
  expect(retried.images!.map((image) => image.image_id)).toEqual(successful);
  await openImagePanel(page);
  expect(await previewNames(page)).toEqual(names);
});

test("같은 파일을 다시 고르면 건너뛰고 알려 준다", async ({ page }, testInfo) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  // 디스크의 파일을 써야 이름, 크기, 수정 시각이 매번 같다. 버퍼로 넘기면 수정 시각이 매번 바뀐다.
  const duplicate = testInfo.outputPath("dup.png");
  const other = testInfo.outputPath("other.png");
  await writeFile(duplicate, Buffer.from(PNG_BASE64, "base64"));
  await writeFile(other, Buffer.from(PNG_BASE64, "base64"));
  const fileInput = page.locator('input[type="file"]');

  await fileInput.setInputFiles(duplicate);
  expect(await previewNames(page)).toEqual(["dup.png"]);
  await fileInput.setInputFiles([duplicate, other]);
  await expect(page.getByRole("status")).toHaveText("이미 넣은 이미지는 건너뛰었습니다: dup.png.");
  expect(await previewNames(page)).toEqual(["dup.png", "other.png"]);

  // 같은 안내를 다시 띄워도 안내 영역은 그대로 있고 글자만 다시 채워진다.
  await fileInput.setInputFiles(duplicate);
  await expect(page.getByRole("status")).toHaveText("이미 넣은 이미지는 건너뛰었습니다: dup.png.");
  expect(await previewNames(page)).toEqual(["dup.png", "other.png"]);

  // 이름만 같은 다른 파일(버퍼라 수정 시각이 다르다)은 받고, 빼기 버튼은 자리로 구별된다.
  await fileInput.setInputFiles(png("dup.png"));
  expect(await previewNames(page)).toEqual(["dup.png", "other.png", "dup.png"]);
  await page.getByRole("button", { name: "3번째 이미지 dup.png 빼기", exact: true }).click();
  expect(await previewNames(page)).toEqual(["dup.png", "other.png"]);
  await expect(page.getByRole("button", { name: "1번째 이미지 dup.png 빼기", exact: true })).toHaveCount(1);
});

/**
 * 목이 멈춰 둔 스트림을 하나 푼다. 목은 멈춘 스트림이 없으면 409로 답하므로, 스트림이 멈춤 자리에
 * 닿을 때까지 다시 시도한다. 409는 아무것도 바꾸지 않아 여러 번 보내도 안전하다.
 */
async function releaseHeldStream(request: APIRequestContext) {
  await expect.poll(async () => (await request.post(`${MOCK_API}/__e2e/release`)).status()).toBe(200);
}

test("생각 과정과 도구 사용을 실시간으로 펼쳐 보여 주고, 끝나면 확정된 trace로 바꿔 접는다", async ({ page, request }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  // 목은 이 질문의 스트림을 두 번 멈춘다. 첫 도구(zoom_in)의 tool_end 앞과 done 바로 앞이다.
  await page.getByLabel("메시지 입력").fill("도구를 써서 확인하고 결과를 기다려줘");
  await page.getByLabel("메시지 보내기").click();

  // 생각 글이 오면 pending 버블은 물러나고, 자라는 답변 버블이 펼친 생각 과정을 들고 나온다.
  const live = page.locator("article.message.assistant.streaming");
  const liveToggle = live.getByRole("button", { name: /생각하는 중/ });
  await expect(liveToggle).toHaveAttribute("aria-expanded", "true");
  await expect(page.locator("article.message.assistant.pending")).toHaveCount(0);
  const firstThought = live.locator(".trace-thought").first();
  await expect(firstThought).toHaveText("질문의 숫자가 작아서 확대해서 볼 필요가 있다.\n먼저 오른쪽 위를 확대한다.");

  // 첫 번째 멈춤: tool_start와 tool_end 사이라 도구가 "실행 중"이고, 진행 문구는 생각 과정 머리글에 보인다.
  const zoomStep = live.locator(".trace-tool").first();
  await expect(zoomStep).toContainText("이미지 확대");
  await expect(zoomStep).toContainText("zoom_in");
  await expect(zoomStep.locator(".trace-state")).toHaveText("실행 중");
  // zoom_in 인자는 풀어 쓴 문장으로 보인다. image는 장 수가 아니라 몇 번째 이미지인지다.
  await expect(zoomStep.locator(".trace-zoom-summary")).toHaveText("2번 이미지에서 이 영역을 확대");
  await expect(zoomStep.locator(".trace-zoom-area")).toContainText("가로 520~980, 세로 40~420");
  await expect(zoomStep.locator(".trace-zoom-area")).toContainText("0~1000");
  await expect(zoomStep.locator(".trace-args")).toHaveCount(0);
  await expect(liveToggle).toContainText("도구를 사용하는 중");
  // 도구를 부르기 전에 모델이 먼저 낸 답변 글은 일단 보인다. done이 오면 answer로 바뀌어 사라진다.
  await expect(live.locator(".markdown")).toContainText("확대해서 확인해 볼게요.");

  await releaseHeldStream(request);
  await expect(zoomStep.locator(".trace-state")).toHaveText("완료");
  await expect(zoomStep.getByRole("img", { name: "도구가 확대한 이미지" })).toHaveAttribute("src", /\/v1\/assets\/zoom-\d+$/);

  // 두 번째 멈춤(done 바로 앞): 실시간 이벤트는 모두 왔다. 도구 결과 뒤에 온 생각 글은 앞 블록에
  // 이어 붙지 않고 새 블록으로 열린다. 이 검사는 done이 trace를 바꾸기 전에만 의미가 있다.
  await expect(live.locator(".trace-thought")).toHaveText([
    "질문의 숫자가 작아서 확대해서 볼 필요가 있다.\n먼저 오른쪽 위를 확대한다.",
    "확대본에서 42가 보인다. 출처를 검색해 한 번 더 확인한다.",
    "검색은 실패했지만 확대본만으로 답할 수 있다.",
  ]);
  await expect(live.locator(".trace-steps > li")).toHaveCount(5);
  // 목은 실시간 스트림에서 web_search의 tool_end를 일부러 빼먹었다. 그래서 지금은 "실행 중"이고,
  // done의 trace로 바꿔야만 "실패"가 된다.
  const liveSearch = live.locator(".trace-tool").nth(1);
  await expect(liveSearch).toContainText("web_search");
  await expect(liveSearch.locator(".trace-state")).toHaveText("실행 중");
  await expect(liveSearch.locator(".trace-result")).toHaveCount(0);

  await releaseHeldStream(request);

  // 사용자가 손대지 않았으므로 done이 오면 생각 과정은 요약 한 줄로 접히고, 확정된 trace로 바뀐다.
  const bubble = answerBubble(page, "로컬 모델 답변: 도구를 써서 확인하고 결과를 기다려줘");
  await expect(bubble).toHaveCount(1);
  const toggle = bubble.getByRole("button", { name: /생각 과정/ });
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await expect(toggle).toContainText("도구 2번 사용, 1번 실패");
  await expect(bubble.locator(".trace-steps")).toHaveCount(0);
  await expect(bubble.locator(".markdown")).not.toContainText("확대해서 확인해 볼게요.");

  // 펼치면 생각 글 세 블록과 도구 두 개가 순서대로 있다. 조각으로 온 생각 글이 겹쳐 쌓이지 않았다.
  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(bubble.locator(".trace-steps > li")).toHaveCount(5);
  await expect(bubble.locator(".trace-thought")).toHaveText([
    "질문의 숫자가 작아서 확대해서 볼 필요가 있다.\n먼저 오른쪽 위를 확대한다.",
    "확대본에서 42가 보인다. 출처를 검색해 한 번 더 확인한다.",
    "검색은 실패했지만 확대본만으로 답할 수 있다.",
  ]);

  // 실시간으로는 끝나지 않았던 검색 도구가 done의 trace로 실패가 됐다. 실행 중으로 남은 도구는 없다.
  await expect(bubble.locator(".trace-state.running")).toHaveCount(0);
  const searchStep = bubble.locator(".trace-tool.failed");
  await expect(searchStep).toContainText("web_search");
  await expect(searchStep.locator(".trace-state")).toHaveText("실패");
  // 실패한 도구는 오류 결과가 처음부터 펼쳐져 있고, 성공한 도구의 결과는 눌러야 보인다.
  await expect(searchStep.getByRole("button", { name: "결과 접기" })).toHaveAttribute("aria-expanded", "true");
  await expect(searchStep.locator(".trace-result-body")).toContainText("TAVILY_API_KEY");
  const doneZoom = bubble.locator(".trace-tool.ok");
  const resultToggle = doneZoom.getByRole("button", { name: "결과 보기" });
  await expect(resultToggle).toHaveAttribute("aria-expanded", "false");
  await resultToggle.click();
  await expect(doneZoom.getByRole("button", { name: "결과 접기" })).toHaveAttribute("aria-expanded", "true");
  // 원래 결과 JSON은 결과 토글 안에 그대로 있다.
  await expect(doneZoom.locator(".trace-result-body")).toContainText('"image": 2');
  await expect(doneZoom.locator(".trace-result-body")).toContainText('"width": 460');

  // 확대본은 눌러 크게 보거나 새 탭으로 연다. 링크 이름에는 어느 도구의 결과인지가 들어 있다.
  await doneZoom.getByRole("button", { name: "확대 이미지 크게 보기" }).click();
  await expect(doneZoom.getByRole("button", { name: "확대 이미지 작게 보기" })).toBeVisible();
  await expect(doneZoom.locator(".trace-crop")).toHaveClass(/enlarged/);
  const newTab = doneZoom.getByRole("link", { name: "도구 1 이미지 확대 결과를 새 탭에서 열기" });
  await expect(newTab).toHaveAttribute("target", "_blank");
  await expect(newTab).toHaveAttribute("href", /\/v1\/assets\/zoom-\d+$/);
  const loaded = await doneZoom.locator("img").evaluate((image: HTMLImageElement) => image.complete && image.naturalWidth > 0);
  expect(loaded).toBe(true);
});

test("스트리밍 중에 직접 펼침을 고른 생각 과정은 끝나도 그대로 둔다", async ({ page, request }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.getByLabel("메시지 입력").fill("도구를 써서 다시 보고 결과를 기다려줘");
  await page.getByLabel("메시지 보내기").click();

  const live = page.locator("article.message.assistant.streaming");
  const liveToggle = live.getByRole("button", { name: /생각하는 중/ });
  await expect(live.locator(".trace-tool .trace-state")).toHaveText("실행 중");
  // 접었다가 다시 펼친다. 결과는 처음과 같지만 "사용자가 골랐다"는 사실이 남는다.
  await liveToggle.click();
  await expect(liveToggle).toHaveAttribute("aria-expanded", "false");
  await liveToggle.click();
  await expect(liveToggle).toHaveAttribute("aria-expanded", "true");

  await releaseHeldStream(request);
  await expect(live.locator(".trace-thought")).toHaveCount(3);
  await releaseHeldStream(request);

  const bubble = answerBubble(page, "로컬 모델 답변: 도구를 써서 다시 보고 결과를 기다려줘");
  await expect(bubble).toHaveCount(1);
  const toggle = bubble.getByRole("button", { name: /생각 과정/ });
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(toggle).toBeFocused();
  await expect(bubble.locator(".trace-steps > li")).toHaveCount(5);
});

test("스트리밍 중에 목록 안에서 펼친 결과와 크게 본 확대본은 끝나도 그대로 둔다", async ({ page, request }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.getByLabel("메시지 입력").fill("도구를 써서 살펴보고 결과를 기다려줘");
  await page.getByLabel("메시지 보내기").click();

  const live = page.locator("article.message.assistant.streaming");
  await expect(live.locator(".trace-tool .trace-state")).toHaveText("실행 중");
  await releaseHeldStream(request);
  // done 바로 앞에서 멈춘 동안, 머리글은 건드리지 않고 목록 안에서만 결과를 펼치고 확대본을 키운다.
  await expect(live.locator(".trace-thought")).toHaveCount(3);
  const liveZoom = live.locator(".trace-tool").first();
  await liveZoom.getByRole("button", { name: "결과 보기" }).click();
  await liveZoom.getByRole("button", { name: "확대 이미지 크게 보기" }).click();
  await releaseHeldStream(request);

  // 목록 안에서 손댄 것도 사용자의 선택이다. done이 와도 접지 않고, 펼친 결과와 키운 확대본도 그대로다.
  const bubble = answerBubble(page, "로컬 모델 답변: 도구를 써서 살펴보고 결과를 기다려줘");
  await expect(bubble).toHaveCount(1);
  await expect(bubble.getByRole("button", { name: /생각 과정/ })).toHaveAttribute("aria-expanded", "true");
  const doneZoom = bubble.locator(".trace-tool.ok");
  await expect(doneZoom.getByRole("button", { name: "결과 접기" })).toHaveAttribute("aria-expanded", "true");
  await expect(doneZoom.getByRole("button", { name: "확대 이미지 작게 보기" })).toBeVisible();
  await expect(doneZoom.locator(".trace-crop")).toHaveClass(/enlarged/);
  // 크게 보기 버튼에 있던 초점도 body로 떨어지지 않았다.
  await expect(doneZoom.getByRole("button", { name: "확대 이미지 작게 보기" })).toBeFocused();
});

test("생각 과정은 새로고침한 뒤에도 접힌 채로 되살아나고, 좁은 화면에서도 넘치지 않는다", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.getByLabel("메시지 입력").fill("도구를 써서 확인해줘");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 도구를 써서 확인해줘")).toHaveCount(1);
  // 생각 과정이 없는 답은 칸 자체가 없다.
  await page.getByLabel("메시지 입력").fill("평범한 질문");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 평범한 질문")).toHaveCount(1);

  await page.reload();
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  const bubble = answerBubble(page, "로컬 모델 답변: 도구를 써서 확인해줘");
  await expect(bubble).toHaveCount(1);
  await expect(answerBubble(page, "로컬 모델 답변: 평범한 질문").locator(".trace")).toHaveCount(0);
  await expect(page.locator("article.message.user .trace")).toHaveCount(0);

  const toggle = bubble.getByRole("button", { name: /생각 과정/ });
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await expect(toggle).toContainText("도구 2번 사용, 1번 실패");
  await toggle.click();
  await expect(bubble.locator(".trace-steps > li")).toHaveCount(5);
  await expect(bubble.locator(".trace-tool.ok img")).toHaveAttribute("src", /\/v1\/assets\/zoom-\d+$/);

  // 긴 검색어와 결과, 크게 본 확대본이 모두 펼쳐져도 화면이 옆으로 밀리지 않는다.
  await bubble.locator(".trace-tool.ok").getByRole("button", { name: "결과 보기" }).click();
  await bubble.getByRole("button", { name: "확대 이미지 크게 보기" }).click();
  await expect(bubble.locator(".trace-tool.failed .trace-args")).toContainText("memory-usage-comparison-2026");
  const pageOverflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(pageOverflow).toBeLessThanOrEqual(1);
  const argsFit = await bubble
    .locator(".trace-tool.failed")
    .evaluate((element) => element.scrollWidth <= element.clientWidth + 1);
  expect(argsFit).toBe(true);
});

test("생각 과정을 받던 중 오류가 나면 질문과 생각 과정을 함께 되돌린다", async ({ page, request }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  // 목은 첫 도구를 시작한 뒤 멈췄다가, 풀어 주면 error 이벤트로 턴을 끝낸다.
  await page.getByLabel("메시지 입력").fill("도구를 써서 하다가 도구 오류를 내고 결과를 기다려줘");
  await page.getByLabel("메시지 보내기").click();

  // 오류 전에는 생각 과정과 실행 중인 도구가 실제로 화면에 있었다. 그래야 아래 검사가 "되돌렸다"는 뜻이 된다.
  const live = page.locator("article.message.assistant.streaming");
  await expect(live.locator(".trace")).toBeVisible();
  await expect(live.locator(".trace-thought").first()).toContainText("확대해서 볼 필요가 있다");
  await expect(live.locator(".trace-tool .trace-state")).toHaveText("실행 중");

  await releaseHeldStream(request);
  await expect(page.getByRole("alert")).toContainText("모델 응답이 중간에 끊겼습니다.");
  await expect(page.locator("article.message")).toHaveCount(0);
  await expect(page.locator(".trace")).toHaveCount(0);
  await expect(page.getByLabel("메시지 입력")).toHaveValue("도구를 써서 하다가 도구 오류를 내고 결과를 기다려줘");
});

test("보낸 사진의 blob 미리보기가 해제돼도 서버의 같은 이미지로 다시 불러온다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.locator('input[type="file"]').setInputFiles(png("revoked.png"));
  const sent = await sendAndCapture(page, "이 사진을 봐줘");
  await expect(answerBubble(page, "이 사진을 봐줘 (이미지 1장)")).toHaveCount(1);

  // 보낸 뒤에도 미리보기는 브라우저가 그린 blob: 주소를 쓴다. 개발 중 Fast Refresh가 정리 effect를
  // 돌리면 이 주소가 해제되는데, 상태에는 그대로 남는다. 그 상황을 직접 만든다.
  const blobUrl = await page.locator(".image-tab-thumb img").getAttribute("src");
  expect(blobUrl).toMatch(/^blob:/);
  await page.evaluate((url) => URL.revokeObjectURL(url), blobUrl!);

  // 패널을 다시 열면 새로 그리는 미리보기가 해제된 주소를 못 열고, 서버의 같은 이미지로 바꿔 불러온다.
  await openImagePanel(page);
  const preview = page.getByRole("img", { name: "revoked.png 미리보기" });
  await expect(preview).toHaveAttribute("src", new RegExp(`/v1/assets/${sent.images![0].image_id}$`));
  await expect
    .poll(() => preview.evaluate((image: HTMLImageElement) => image.complete && image.naturalWidth > 0))
    .toBe(true);
  await expect(preview).toBeVisible();
  await expect(page.getByText("미리보기를 불러올 수 없습니다")).toBeHidden();
});

/**
 * 열린 대화의 첫 세션 조회가 끝날 때까지 기다린다. 보내기 버튼은 그 조회가 끝나야 켜지고, 기록 없음
 * 안내도 같은 렌더에서 정해지므로 이것을 신호로 쓴다. 입력창이 비어 있으면 잠깐 글을 넣었다가 비운다.
 */
async function waitForHistoryLoaded(page: Page) {
  const composer = page.getByLabel("메시지 입력");
  const empty = !(await composer.inputValue());
  if (empty) await composer.fill("조회 확인");
  await expect(page.getByLabel("메시지 보내기")).toBeEnabled();
  if (empty) await composer.fill("");
}

/** 세션 조회(GET /v1/sessions/{id})를 풀어 줄 때까지 붙잡아 둔다. 돌려준 함수를 부르면 모두 풀린다. */
async function holdSessionGets(page: Page) {
  let release = () => {};
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route(/\/v1\/sessions\/[^/]+$/, async (route) => {
    if (route.request().method() === "GET") await gate;
    await route.continue();
  });
  return release;
}

test("서버에 기록이 없는 대화는 이유를 알리고 목록에서 지울 수 있게 한다", async ({ page, request }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  const notice = page.getByText("이 대화 기록을 서버에서 찾을 수 없습니다. 서버가 저장 기능을 쓰기 전에 나눈 대화일 수 있습니다.");
  const emptyState = page.getByText("무엇을 함께 살펴볼까요?");
  // 막 만든 대화는 서버에 아직 없어 404지만, 턴을 끝낸 적이 없으므로 안내 없이 첫 화면을 보인다.
  // 조회가 끝나기 전에는 어느 쪽이든 안내가 없으므로, 조회가 끝난 뒤에 확인해야 의미가 있다.
  await waitForHistoryLoaded(page);
  await expect(emptyState).toBeVisible();
  await expect(notice).toHaveCount(0);

  // 턴을 끝낸 대화는 목록에 "썼다"는 표시가 남는다. 그 뒤 서버가 이 대화를 잃어버린다.
  await page.getByLabel("메시지 입력").fill("서버가 잊을 대화");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 서버가 잊을 대화")).toHaveCount(1);
  const stored = await page.evaluate(
    () => JSON.parse(localStorage.getItem("kava.local.sessions.v1") ?? "[]") as Array<{ id: string; used?: boolean }>,
  );
  expect(stored[0].used).toBe(true);
  expect((await (await request.post(`${MOCK_API}/__e2e/forget-session/${stored[0].id}`)).json()).forgotten).toBe(true);

  // used 칸이 생기기 전에 저장된 예전 목록도 넣는다. 제목이 바뀐 대화는 쓴 대화, "새 대화"는 안 쓴 대화다.
  await page.evaluate(() => {
    const list = JSON.parse(localStorage.getItem("kava.local.sessions.v1") ?? "[]");
    list.push(
      { id: "session_legacy-missing", title: "예전에 나눈 대화", updatedAt: 2 },
      { id: "session_legacy-unused", title: "새 대화", updatedAt: 1 },
    );
    localStorage.setItem("kava.local.sessions.v1", JSON.stringify(list));
  });
  await page.reload();
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();

  // 맨 위(서버가 잃어버린 대화)가 열린다. 빈 첫 화면 대신 이유를 알린다.
  await expect(notice).toBeVisible();
  await expect(emptyState).toHaveCount(0);
  await expect(page.getByRole("alert")).toHaveCount(0);

  const openRow = (title: string) => sessionRows(page).filter({ hasText: title }).locator("button").first().click();
  await openRow("예전에 나눈 대화");
  await expect(notice).toBeVisible();
  await openRow("새 대화");
  await waitForHistoryLoaded(page);
  await expect(emptyState).toBeVisible();
  await expect(notice).toHaveCount(0);

  // 안내의 버튼으로 목록에서 지운다. 지우면 남은 맨 위 대화가 열리고, 그것도 서버에 없으면 같은 안내가 뜬다.
  await openRow("예전에 나눈 대화");
  await page.getByRole("button", { name: "목록에서 지우기" }).click();
  await expect(sessionRows(page).filter({ hasText: "예전에 나눈 대화" })).toHaveCount(0);
  // 누른 버튼이 사라지므로 초점은 입력창으로 간다.
  await expect(page.getByLabel("메시지 입력")).toBeFocused();
  await expect(page.locator(".session-row.active")).toHaveText(/서버가 잊을 대화/);
  await expect(notice).toBeVisible();
  await page.getByRole("button", { name: "목록에서 지우기" }).click();
  await expect(sessionRows(page).filter({ hasText: "서버가 잊을 대화" })).toHaveCount(0);
  await expect(sessionRows(page)).toHaveCount(1);
  await waitForHistoryLoaded(page);
  await expect(emptyState).toBeVisible();
  await expect(notice).toHaveCount(0);

  // 새 대화 버튼으로 만든 대화도 턴을 끝내기 전에는 안내 없이 첫 화면이다.
  await page.locator("button.new-chat").click();
  await waitForHistoryLoaded(page);
  await expect(emptyState).toBeVisible();
  await expect(notice).toHaveCount(0);
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("기록이 없던 대화에 턴이 생긴 뒤 다시 열면, 조회 중에도 기록 없음 안내를 보이지 않는다", async ({ page, request }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  const notice = page.getByText("이 대화 기록을 서버에서 찾을 수 없습니다. 서버가 저장 기능을 쓰기 전에 나눈 대화일 수 있습니다.");
  await page.getByLabel("메시지 입력").fill("다시 살릴 대화");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 다시 살릴 대화")).toHaveCount(1);
  const sessionId = await page.evaluate(
    () => (JSON.parse(localStorage.getItem("kava.local.sessions.v1") ?? "[]") as Array<{ id: string }>)[0].id,
  );
  await request.post(`${MOCK_API}/__e2e/forget-session/${sessionId}`);
  await page.reload();
  await expect(notice).toBeVisible();

  // 안내가 뜬 대화에서 다시 질문하면 서버에 대화가 생긴다.
  await page.getByLabel("메시지 입력").fill("다시 살린 뒤 질문");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 다시 살린 뒤 질문")).toHaveCount(1);
  await expect(notice).toHaveCount(0);

  // 세션 조회를 붙잡아 둔 채 새 대화로 갔다가 곧바로 돌아온다. 돌아온 대화의 조회가 아직 끝나지 않았다.
  const release = await holdSessionGets(page);
  await page.locator("button.new-chat").click();
  await sessionRows(page).filter({ hasText: "다시 살릴 대화" }).locator("button").first().click();
  await expect(page.locator(".session-row.active")).toHaveText(/다시 살릴 대화/);
  // 조회 전이라 서버에 기록이 있는지 모른다. 예전 판단(기록 없음)을 꺼내 보이지 않는다.
  await expect(notice).toHaveCount(0);
  await page.getByLabel("메시지 입력").fill("조회 중 질문");
  await expect(page.getByLabel("메시지 보내기")).toBeDisabled();

  release();
  await expect(answerBubble(page, "로컬 모델 답변: 다시 살린 뒤 질문")).toHaveCount(1);
  await waitForHistoryLoaded(page);
  await expect(notice).toHaveCount(0);
  await page.unroute(/\/v1\/sessions\/[^/]+$/);
});

test("다른 대화에 갔다가 곧바로 돌아오면, 돌아온 대화의 조회가 끝나기 전에는 보낼 수 없다", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("KAVA 준비됨")).toBeVisible();
  await page.getByLabel("메시지 입력").fill("먼저 나눈 대화");
  await page.getByLabel("메시지 보내기").click();
  await expect(answerBubble(page, "로컬 모델 답변: 먼저 나눈 대화")).toHaveCount(1);

  // 이 대화는 이미 한 번 조회를 마쳤다. 그 기억이 남아 있으면 돌아오자마자 보내기가 켜지고, 보낸 뒤
  // 도착한 조회 결과가 낡은 것으로 버려져 "먼저 나눈 대화"가 화면에서 사라진다.
  const release = await holdSessionGets(page);
  await page.locator("button.new-chat").click();
  await sessionRows(page).filter({ hasText: "먼저 나눈 대화" }).locator("button").first().click();
  const send = page.getByLabel("메시지 보내기");
  await page.getByLabel("메시지 입력").fill("돌아와서 질문");
  await expect(send).toBeDisabled();
  await expect(send).toHaveAttribute("title", "대화를 불러오는 중입니다.");

  release();
  await expect(answerBubble(page, "로컬 모델 답변: 먼저 나눈 대화")).toHaveCount(1);
  await expect(send).toBeEnabled();
  await send.click();
  await expect(answerBubble(page, "로컬 모델 답변: 돌아와서 질문")).toHaveCount(1);
  await expect(answerBubble(page, "로컬 모델 답변: 먼저 나눈 대화")).toHaveCount(1);
  await expect(page.locator("article.message.user")).toHaveCount(2);
  await page.unroute(/\/v1\/sessions\/[^/]+$/);
});
