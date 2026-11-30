import { writeFile } from "node:fs/promises";

import { expect, test, type Page } from "@playwright/test";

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
