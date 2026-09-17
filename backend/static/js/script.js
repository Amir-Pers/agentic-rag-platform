/* =========================================================================
 * دستیار مهمان‌نوازی — chat client
 * Plain JS, no build step, no framework.
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * PRODUCTION CONFIG
 * Adjust this for deployment: point it at your real host (and use "wss://"
 * once the app is served over HTTPS — browsers block ws:// from an https
 * page). You may also want to derive it from window.location instead of
 * hardcoding, e.g.:
 *   const WS_HOST = window.location.host;
 *   const WS_PROTOCOL = window.location.protocol === "https:" ? "wss:" : "ws:";
 * ---------------------------------------------------------------------- */
const WS_HOST = "localhost:8000";           // <-- change for production
const WS_URL = `ws://${WS_HOST}/ws/chat/`;  // <-- change to wss:// behind TLS

/* Reconnect tuning — adjust for production (backoff cap, max attempts, etc.) */
const RECONNECT_BASE_DELAY_MS = 1000;
const RECONNECT_MAX_DELAY_MS = 15000;

/* -------------------------------------------------------------------------
 * Persian labels for known tools.
 * Unknown tool names fall back to a generic "در حال اجرای ابزار: <name>".
 * ---------------------------------------------------------------------- */
const TOOL_LABELS = {
  search_hotels: { icon: "🏨", loading: "در حال جستجوی هتل‌ها...", done: "جستجوی هتل‌ها انجام شد" },
  search_rooms: { icon: "🛏️", loading: "در حال جستجوی اتاق‌ها...", done: "جستجوی اتاق‌ها انجام شد" },
  check_room_availability: { icon: "📆", loading: "در حال بررسی موجودی اتاق...", done: "بررسی موجودی اتاق انجام شد" },
  get_customer_bookings: { icon: "📋", loading: "در حال دریافت رزروهای شما...", done: "رزروهای شما دریافت شد" },
  get_booking: { icon: "🧾", loading: "در حال دریافت اطلاعات رزرو...", done: "اطلاعات رزرو دریافت شد" },
  get_weather_tool: { icon: "☁️", loading: "در حال بررسی وضعیت آب‌وهوا...", done: "وضعیت آب‌وهوا دریافت شد" },
  search_hotel_knowledge_tool: { icon: "📖", loading: "در حال جستجو در پایگاه دانش هتل...", done: "جستجو در پایگاه دانش انجام شد" },
  convert_date_to_gregorian_tool: { icon: "🗓️", loading: "در حال تبدیل تاریخ...", done: "تبدیل تاریخ انجام شد" },
  query_database_tool: { icon: "🗄️", loading: "در حال پرس‌وجو از پایگاه داده...", done: "پرس‌وجوی پایگاه داده انجام شد" },
  search_knowledge_base_tool: { icon: "📚", loading: "در حال جستجو در پایگاه دانش...", done: "جستجوی پایگاه دانش انجام شد" },
};

function getToolMeta(toolName) {
  if (TOOL_LABELS[toolName]) return TOOL_LABELS[toolName];
  return {
    icon: "⚙️",
    loading: `در حال اجرای ابزار: ${toolName}`,
    done: `ابزار «${toolName}» اجرا شد`,
  };
}

/* -------------------------------------------------------------------------
 * When the same tool is called more than once in a turn (e.g. converting
 * both a check-in and a check-out date), the cards otherwise show an
 * identical label and are impossible to tell apart. This pulls a short,
 * human-readable value out of that specific call's `input` object — a
 * date, a city, a hotel/room name — to append to the label. Returns null
 * when nothing obviously nameable is present, so the caller can fall back
 * to the plain label instead of forcing a hint.
 * ---------------------------------------------------------------------- */
const HINT_KEY_PRIORITY = [
  "date", "gregorian_date", "shamsi_date", "jalali_date", "persian_date",
  "check_in_date", "check_out_date", "checkin_date", "checkout_date",
  "city", "city_name", "location",
  "hotel_name", "hotel", "room_name", "room_type", "room",
  "query", "name", "title",
];

function extractInputHint(input) {
  if (!input || typeof input !== "object" || Array.isArray(input)) return null;

  for (const key of HINT_KEY_PRIORITY) {
    if (!(key in input)) continue;
    const value = input[key];
    if (typeof value !== "string" && typeof value !== "number") continue;
    const text = String(value).trim();
    if (!text) continue;
    return text.length > 40 ? text.slice(0, 40) + "…" : text;
  }
  return null;
}

function labelWithHint(baseLabel, hint) {
  return hint ? `${baseLabel} (${hint})` : baseLabel;
}

/* -------------------------------------------------------------------------
 * DOM references
 * ---------------------------------------------------------------------- */
const chatLog = document.getElementById("chatLog");
const chatScroll = document.getElementById("chatScroll");
const emptyState = document.getElementById("emptyState");
const composerForm = document.getElementById("composerForm");
const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const connStatusEl = document.getElementById("connStatus");
const connStatusText = document.getElementById("connStatusText");
const newChatBtn = document.getElementById("newChatBtn");
const scrollToBottomWrap = document.getElementById("scrollToBottomWrap");
const scrollToBottomBtn = document.getElementById("scrollToBottomBtn");

/* -------------------------------------------------------------------------
 * Markdown rendering (marked.js + DOMPurify, both loaded via CDN in index.html)
 * ---------------------------------------------------------------------- */
marked.setOptions({ breaks: true, gfm: true });

function renderMarkdown(rawText) {
  const html = marked.parse(rawText || "");
  return DOMPurify.sanitize(html);
}

/* -------------------------------------------------------------------------
 * Turn / response state
 * One "turn" = one user message + the assistant's live response beneath it.
 * `activeTurn` tracks the turn currently receiving WebSocket events.
 * ---------------------------------------------------------------------- */
let activeTurn = null;

function scrollToBottom() {
  chatScroll.scrollTop = chatScroll.scrollHeight;
}

// "Stick to bottom" pattern: only auto-scroll on new content if the user
// was already at (or very near) the bottom. Otherwise a long streamed
// answer would yank the view back down on every chunk and make it
// impossible to scroll up to read earlier messages while it's typing.
const STICK_THRESHOLD_PX = 48;

function isNearBottom() {
  return (
    chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight <=
    STICK_THRESHOLD_PX
  );
}

// Floating "پیام جدید ↓" button. This tracks *unseen* content, not just
// "not at the bottom right now": it turns on only when something new
// arrives while the user is away, and turns off once they've actually
// been back at the bottom — scrolling away again afterward (with nothing
// new arriving) must NOT bring it back.
let hasUnseenContent = false;

function updateJumpButton() {
  scrollToBottomBtn.classList.toggle("visible", hasUnseenContent);
}

// New content arrived: if the user was already at the bottom, follow it
// down (and there's nothing "unseen"); otherwise flag it as unseen so
// the jump button appears.
function followOrMarkUnseen(wasStickingToBottom) {
  if (wasStickingToBottom) {
    scrollToBottom();
  } else {
    hasUnseenContent = true;
  }
  updateJumpButton();
}

// Being back at (or near) the bottom — by any means: manual scroll,
// the jump button, or sending a message — marks everything as seen.
function markSeenIfAtBottom() {
  if (isNearBottom()) hasUnseenContent = false;
  updateJumpButton();
}

chatScroll.addEventListener("scroll", markSeenIfAtBottom, { passive: true });

scrollToBottomBtn.addEventListener("click", () => {
  scrollToBottom();
  hasUnseenContent = false;
  updateJumpButton();
});

function hideEmptyState() {
  if (emptyState) emptyState.remove();
}

function createUserMessage(text) {
  hideEmptyState();

  const turnEl = document.createElement("div");
  turnEl.className = "turn";

  const userRow = document.createElement("div");
  userRow.className = "msg-row user";
  const bubble = document.createElement("div");
  bubble.className = "bubble user";
  bubble.textContent = text;
  userRow.appendChild(bubble);

  const assistantBlock = document.createElement("div");
  assistantBlock.className = "assistant-block";
  const assistantStack = document.createElement("div");
  assistantStack.className = "assistant-stack";
  assistantBlock.appendChild(assistantStack);

  turnEl.appendChild(userRow);
  turnEl.appendChild(assistantBlock);
  chatLog.insertBefore(turnEl, scrollToBottomWrap); // keep the sticky anchor row last

  // Typing indicator shown until the first server event for this turn arrives.
  const typingEl = document.createElement("div");
  typingEl.className = "typing-indicator";
  typingEl.innerHTML = "<span></span><span></span><span></span>";
  assistantStack.appendChild(typingEl);

  scrollToBottom();
  hasUnseenContent = false;
  updateJumpButton();

  return {
    stack: assistantStack,
    typingEl,
    answerRuns: new Map(), // run_id (string) -> { bubbleEl, text }
    toolCards: new Map(), // call_id (string) -> { cardEl, labelEl, badgeEl, ... }
  };
}

function clearTypingIndicator(turn) {
  if (turn.typingEl) {
    turn.typingEl.remove();
    turn.typingEl = null;
  }
}

/* ---------------------- tool_call / tool_result ---------------------- */

function handleToolCall(turn, msg) {
  const stick = isNearBottom();
  clearTypingIndicator(turn);

  const meta = getToolMeta(msg.tool);
  const hint = extractInputHint(msg.input);

  const card = document.createElement("div");
  card.className = "tool-card";
  card.dataset.status = "loading";

  const header = document.createElement("div");
  header.className = "tool-card-header";
  header.tabIndex = 0;
  header.setAttribute("role", "button");
  header.setAttribute("aria-expanded", "false");

  const iconEl = document.createElement("span");
  iconEl.className = "tool-icon";
  iconEl.textContent = meta.icon;

  const labelEl = document.createElement("span");
  labelEl.className = "tool-label";
  labelEl.textContent = labelWithHint(meta.loading, hint);

  const badgeEl = document.createElement("span");
  badgeEl.className = "tool-status-badge";
  badgeEl.textContent = "در حال انجام";

  const chevron = document.createElement("span");
  chevron.className = "tool-chevron";
  chevron.innerHTML =
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none"><path d="M6 9l6 6 6-6" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  header.append(iconEl, labelEl, badgeEl, chevron);

  const body = document.createElement("div");
  body.className = "tool-card-body";
  const bodyInner = document.createElement("div");
  bodyInner.className = "tool-card-body-inner";

  // Raw backend function name (e.g. "search_hotels"), shown verbatim —
  // never translated or hardcoded — as a small ltr monospace tag next
  // to the "ورودی" (input) section heading.
  const toolNameEl = document.createElement("span");
  toolNameEl.className = "tool-name-tag";
  toolNameEl.dir = "ltr";
  toolNameEl.textContent = msg.tool;

  const inputHeaderRow = document.createElement("div");
  inputHeaderRow.className = "tool-section-header";
  const inputLabel = document.createElement("span");
  inputLabel.className = "tool-section-label";
  inputLabel.textContent = "ورودی";
  inputHeaderRow.append(inputLabel, toolNameEl);

  const inputPre = document.createElement("pre");
  inputPre.className = "tool-pre";
  inputPre.textContent = safePrettyJSON(msg.input);

  bodyInner.appendChild(inputHeaderRow);
  bodyInner.appendChild(inputPre);
  body.appendChild(bodyInner);

  card.appendChild(header);
  card.appendChild(body);

  const toggle = () => {
    const expanded = card.classList.toggle("expanded");
    header.setAttribute("aria-expanded", String(expanded));
    body.style.maxHeight = expanded ? body.scrollHeight + "px" : "0px";
  };
  header.addEventListener("click", toggle);
  header.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      toggle();
    }
  });

  turn.stack.appendChild(card);
  followOrMarkUnseen(stick);

  // call_id is an opaque string (e.g. a UUID) from the backend — never
  // assume it's numeric/sequential, and key the map on it verbatim so
  // lookups use plain string equality. It is never shown to the user.
  turn.toolCards.set(String(msg.call_id), {
    cardEl: card,
    labelEl,
    toolNameEl,
    badgeEl,
    body,
    bodyInner,
    tool: msg.tool,
    hint,
  });
}

function handleToolResult(turn, msg) {
  const entry = turn.toolCards.get(String(msg.call_id));
  if (!entry) return; // result for a call_id we never saw a tool_call for

  const meta = getToolMeta(msg.tool || entry.tool);
  entry.cardEl.dataset.status = "done";
  entry.labelEl.textContent = labelWithHint(meta.done, entry.hint);
  entry.toolNameEl.textContent = msg.tool || entry.tool;
  entry.badgeEl.textContent = "انجام شد";

  const outputLabel = document.createElement("p");
  outputLabel.className = "tool-section-label";
  outputLabel.textContent = "خروجی";

  const outputEl = document.createElement("div");
  outputEl.className = "tool-output-text";
  outputEl.textContent = msg.output ?? "";

  entry.bodyInner.appendChild(outputLabel);
  entry.bodyInner.appendChild(outputEl);

  // Keep the expanded height correct if the card is currently open.
  if (entry.cardEl.classList.contains("expanded")) {
    entry.body.style.maxHeight = entry.body.scrollHeight + "px";
  }
}

function safePrettyJSON(value) {
  try {
    return JSON.stringify(value, null, 2);
  } catch (e) {
    return String(value);
  }
}

/* ------------------------- answer_chunk / answer_end -------------------
 * A model "turn" (run_id) streams as plain text first — no markdown
 * parsing while it's still arriving, just a live typing effect. Once
 * answer_end says discard:true, the whole bubble is thrown away (it was
 * intermediate reasoning before a tool call, never meant to be shown as
 * the final answer). discard:false means this is the real answer, so we
 * parse the fully buffered text as markdown exactly once.
 * ---------------------------------------------------------------------- */

function handleAnswerChunk(turn, msg) {
  const stick = isNearBottom();
  clearTypingIndicator(turn);

  const runId = String(msg.run_id);
  let entry = turn.answerRuns.get(runId);
  if (!entry) {
    const bubbleEl = document.createElement("div");
    bubbleEl.className = "answer-bubble streaming";
    turn.stack.appendChild(bubbleEl); // appended at the bottom, in arrival order
    entry = { bubbleEl, text: "" };
    turn.answerRuns.set(runId, entry);
  }

  entry.text += msg.content || "";
  entry.bubbleEl.textContent = entry.text; // plain text during streaming — no markdown yet
  followOrMarkUnseen(stick);
}

function handleAnswerEnd(turn, msg) {
  const stick = isNearBottom();
  const runId = String(msg.run_id);
  const entry = turn.answerRuns.get(runId);
  if (!entry) return; // answer_end for a run we never saw a chunk for

  if (msg.discard) {
    entry.bubbleEl.remove();
    turn.answerRuns.delete(runId);
    return;
  }

  entry.bubbleEl.classList.remove("streaming");
  entry.bubbleEl.innerHTML = renderMarkdown(entry.text); // parsed once, on completion
  addCopyButton(entry.bubbleEl, entry.text);
  followOrMarkUnseen(stick);
}

/* Small "کپی پاسخ" button added to a finished answer bubble. Copies the
 * raw (pre-markdown) text — plain and predictable to paste elsewhere. */
const COPY_ICON = '<svg class="icon-copy" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg>' +
  '<svg class="icon-check" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg>';

function addCopyButton(bubbleEl, rawText) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "copy-answer-btn";
  btn.setAttribute("aria-label", "کپی پاسخ");
  btn.innerHTML = COPY_ICON;
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(rawText);
      btn.classList.add("copied");
      btn.setAttribute("aria-label", "کپی شد");
      setTimeout(() => {
        btn.classList.remove("copied");
        btn.setAttribute("aria-label", "کپی پاسخ");
      }, 1500);
    } catch (e) {
      console.error("Copying the answer failed:", e);
    }
  });
  bubbleEl.appendChild(btn);
}

/* ------------------------------ sources -------------------------------- */

function handleSources(turn, msg) {
  const entries = (msg.sources || []).filter((s) => s && s.file);
  if (entries.length === 0) return;

  const stick = isNearBottom();

  const panel = document.createElement("div");
  panel.className = "sources-panel";

  const title = document.createElement("p");
  title.className = "sources-title";
  title.textContent = "منابع";

  const list = document.createElement("ul");
  list.className = "sources-list";

  entries.forEach((s) => {
    const li = document.createElement("li");
    const pagePart = s.page !== null && s.page !== undefined ? ` — صفحه ${s.page}` : "";
    li.textContent = `📄 ${s.file}${pagePart}`;
    list.appendChild(li);
  });

  panel.appendChild(title);
  panel.appendChild(list);
  turn.stack.appendChild(panel);
  followOrMarkUnseen(stick);
}

/* -------------------------------- error --------------------------------- */

function handleError(turn, msg) {
  const stick = isNearBottom();
  clearTypingIndicator(turn);

  const bubble = document.createElement("div");
  bubble.className = "error-bubble";

  const icon = document.createElement("span");
  icon.className = "err-icon";
  icon.textContent = "⚠️";

  const textWrap = document.createElement("div");
  textWrap.className = "err-text-wrap";

  const textEl = document.createElement("span");
  textEl.textContent = msg.message || "خطایی رخ داد. لطفاً دوباره تلاش کنید.";
  textWrap.appendChild(textEl);

  if (lastUserMessageText) {
    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "err-retry-btn";
    retryBtn.textContent = "تلاش مجدد";
    retryBtn.addEventListener("click", () => {
      if (isGenerating || !socket || socket.readyState !== WebSocket.OPEN) return;
      sendMessage(lastUserMessageText);
    });
    textWrap.appendChild(retryBtn);
  }

  bubble.append(icon, textWrap);
  turn.stack.appendChild(bubble);
  followOrMarkUnseen(stick);
}

/* -------------------------------------------------------------------------
 * Input bar enable/disable + generating/stop mode
 * ---------------------------------------------------------------------- */

let isGenerating = false;

function setComposerEnabled(enabled) {
  messageInput.disabled = !enabled;
  // While a response is generating, the button stays enabled (as Stop)
  // regardless of the text input's state — see enterGeneratingMode().
  if (!isGenerating) sendBtn.disabled = !enabled;
  if (enabled) messageInput.focus();
}

function enterGeneratingMode() {
  isGenerating = true;
  sendBtn.disabled = false;
  sendBtn.classList.add("stop-mode");
  sendBtn.setAttribute("aria-label", "توقف پاسخ");
  sendBtn.title = "توقف پاسخ";
}

function exitGeneratingMode() {
  isGenerating = false;
  sendBtn.classList.remove("stop-mode");
  sendBtn.setAttribute("aria-label", "ارسال پیام");
  sendBtn.removeAttribute("title");
}

/* Stops the UI from displaying any further output for the in-flight turn
 * and immediately frees up the composer. NOTE: this is a client-side-only
 * stop — the WS protocol here has no cancellation message, so the backend
 * agent call may keep running in the background until it finishes on its
 * own; the frontend simply ignores whatever it sends after this point
 * (see the `if (!activeTurn...) return` guard in routeMessage). Wire a
 * real `socket.send(JSON.stringify({type: "stop_generation", ...}))` here
 * once the backend supports cancelling the agent run.
 */
function stopGenerating() {
  if (!activeTurn) return;
  const turn = activeTurn;
  activeTurn = null;

  // Tell the backend to actually cancel the in-flight agent run. This is a
  // no-op today unless the backend consumer is updated to handle it — see
  // the prompt for that change. Guarded so a slow/late click after the
  // socket already closed doesn't throw.
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "stop_generation" }));
  }

  turn.answerRuns.forEach((entry) => {
    if (entry.bubbleEl.classList.contains("streaming")) {
      entry.bubbleEl.classList.remove("streaming");
      entry.bubbleEl.innerHTML = renderMarkdown(entry.text);
      addCopyButton(entry.bubbleEl, entry.text);
    }
  });
  turn.toolCards.forEach((entry) => {
    if (entry.cardEl.dataset.status === "loading") {
      entry.cardEl.dataset.status = "stopped";
      entry.badgeEl.textContent = "متوقف شد";
    }
  });

  exitGeneratingMode();
  setComposerEnabled(true);
}

function finishTurn(turn) {
  if (turn) {
    // Defensive: normally answer_end(discard:false) already removed the
    // "streaming" class, but don't leave a stray blinking caret if the
    // backend ever sends "done" without a matching answer_end.
    turn.answerRuns.forEach((entry) => entry.bubbleEl.classList.remove("streaming"));
  }
  exitGeneratingMode();
  setComposerEnabled(true);
}

/* -------------------------------------------------------------------------
 * WebSocket connection with auto-reconnect (exponential backoff)
 * ---------------------------------------------------------------------- */

let socket = null;
let reconnectAttempts = 0;
let reconnectTimer = null;

function setConnStatus(state, label) {
  connStatusEl.dataset.state = state;
  connStatusText.textContent = label;
}

function connect() {
  // In production, this is also the place to attach auth (e.g. a token
  // query param or a subprotocol) if the backend requires it:
  //   new WebSocket(`${WS_URL}?token=${authToken}`)
  socket = new WebSocket(WS_URL);

  setConnStatus("connecting", "در حال اتصال…");
  setComposerEnabled(false);

  socket.addEventListener("open", () => {
    reconnectAttempts = 0;
    setConnStatus("connected", "متصل");
    setComposerEnabled(true);
  });

  socket.addEventListener("message", (event) => {
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch (e) {
      console.error("Received malformed WebSocket message:", event.data);
      return;
    }
    routeMessage(msg);
  });

  socket.addEventListener("close", () => {
    setConnStatus("disconnected", "اتصال قطع شد — در حال تلاش مجدد…");
    exitGeneratingMode(); // a dropped connection means nothing is generating anymore
    setComposerEnabled(false);
    scheduleReconnect();
  });

  socket.addEventListener("error", () => {
    // "close" fires right after "error" on native WebSocket, so the actual
    // reconnect scheduling happens in the close handler above.
    socket.close();
  });
}

function scheduleReconnect() {
  clearTimeout(reconnectTimer);
  const delay = Math.min(
    RECONNECT_BASE_DELAY_MS * 2 ** reconnectAttempts,
    RECONNECT_MAX_DELAY_MS
  );
  reconnectAttempts += 1;
  reconnectTimer = setTimeout(connect, delay);
}

function routeMessage(msg) {
  // Events are addressed to whichever turn is currently in flight.
  // If a message arrives with no active turn (e.g. stray "done"), ignore it.
  // Every handler below only ever appendChild()s to turn.stack, in the
  // exact order events arrive off the socket — nothing here sorts,
  // reorders, or moves the answer bubble. The backend guarantees the
  // final answer_chunk arrives last, so first-in/appended-last is always
  // the correct visual order.
  if (!activeTurn && msg.type !== "error") return;

  switch (msg.type) {
    case "tool_call":
      handleToolCall(activeTurn, msg);
      break;
    case "tool_result":
      handleToolResult(activeTurn, msg);
      break;
    case "answer_chunk":
      handleAnswerChunk(activeTurn, msg);
      break;
    case "answer_end":
      handleAnswerEnd(activeTurn, msg);
      break;
    case "sources":
      handleSources(activeTurn, msg);
      break;
    case "done":
      finishTurn(activeTurn);
      activeTurn = null;
      break;
    case "error":
      if (activeTurn) handleError(activeTurn, msg);
      exitGeneratingMode();
      setComposerEnabled(true);
      activeTurn = null;
      break;
    default:
      console.warn("Unknown message type from server:", msg.type);
  }
}

/* -------------------------------------------------------------------------
 * Sending a message
 * ---------------------------------------------------------------------- */

let lastUserMessageText = "";

function sendMessage(text) {
  if (!socket || socket.readyState !== WebSocket.OPEN) return;

  lastUserMessageText = text;
  activeTurn = createUserMessage(text);
  setComposerEnabled(false);
  enterGeneratingMode();

  socket.send(JSON.stringify({ message: text }));
}

composerForm.addEventListener("submit", (e) => {
  e.preventDefault();

  if (isGenerating) {
    stopGenerating();
    return;
  }

  const text = messageInput.value.trim();
  if (!text || messageInput.disabled) return;

  sendMessage(text);
  messageInput.value = "";
  autoResizeTextarea();
});

// Enter sends, Shift+Enter inserts a newline.
messageInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    composerForm.requestSubmit();
  }
});

/* -------------------------------------------------------------------------
 * Suggestion chips (empty state) — fill the composer and send immediately.
 * ---------------------------------------------------------------------- */
document.querySelectorAll(".suggestion-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    if (messageInput.disabled || isGenerating) return;
    messageInput.value = chip.textContent.trim();
    composerForm.requestSubmit();
  });
});

/* -------------------------------------------------------------------------
 * New chat — clears the visible conversation and restores the empty state.
 * This only resets the UI; it doesn't reconnect the socket, since the
 * backend consumer here treats every incoming message independently
 * (see run_agent) rather than keeping cross-message history tied to the
 * connection.
 * ---------------------------------------------------------------------- */
function startNewChat() {
  if (isGenerating) stopGenerating();

  chatLog.querySelectorAll(".turn").forEach((el) => el.remove());
  if (!document.body.contains(emptyState)) {
    chatLog.insertBefore(emptyState, scrollToBottomWrap);
  }

  activeTurn = null;
  lastUserMessageText = "";
  hasUnseenContent = false;
  messageInput.value = "";
  autoResizeTextarea();
  setComposerEnabled(!!(socket && socket.readyState === WebSocket.OPEN));
  updateJumpButton();
}

newChatBtn.addEventListener("click", startNewChat);

function autoResizeTextarea() {
  messageInput.style.height = "auto";
  messageInput.style.height = Math.min(messageInput.scrollHeight, 140) + "px";
}
messageInput.addEventListener("input", autoResizeTextarea);

/* -------------------------------------------------------------------------
 * Boot
 * ---------------------------------------------------------------------- */
connect();