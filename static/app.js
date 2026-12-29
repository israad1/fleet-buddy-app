"use strict";
// The whole frontend. All text from the CSV, the user or the model is inserted with
// textContent, never innerHTML, so it can never run as HTML.

// ===================== State =====================
let dataset = null;           // {dataset_id, profile} of the uploaded CSV
let conversation = [];        // every message; the full history is sent with each question
let conversationNumber = 0;   // goes up on upload and New chat, so late replies can be ignored
let chatBusy = false;
let evalsBusy = false;
let traceList = [];           // GET /traces, newest first
let selectedTraceId = null;

// ===================== Helpers =====================
const $ = (id) => document.getElementById(id);

function el(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children.map((child) => (child instanceof Node ? child : String(child))));
  return node;
}

function button(text, className, onClick) {
  const node = el("button", className, text);
  node.type = "button";
  node.onclick = onClick;
  return node;
}

function formatMs(ms) {
  if (ms == null) return "–";
  if (ms === 0) return "0";
  if (ms >= 1000) return (ms / 1000).toFixed(2) + " s";
  return ms >= 10 ? Math.round(ms) + " ms" : ms.toFixed(1) + " ms";
}
const formatNumber = (n) => (n == null ? "–" : n.toLocaleString("en-US"));
const formatCost = (usd) => (usd == null ? "unknown" : "$" + usd.toFixed(4));
const formatPercent = (share) => (share == null ? "–" : (share * 100).toFixed(1) + "%");

// Returns {ok, data}. A failed request becomes {ok: false, data: {detail: "..."}}.
async function api(path, options) {
  try {
    const response = await fetch(path, options);
    const data = await response.json().catch(() => ({ detail: `The server returned status ${response.status}.` }));
    return { ok: response.ok, data };
  } catch (error) {
    return { ok: false, data: { detail: "Could not reach the server. Is it still running?" } };
  }
}

const postJson = (path, body) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// FastAPI sends detail as text, or as a list of {loc, msg} for validation errors.
function errorText(data) {
  if (Array.isArray(data.detail)) return data.detail.map((e) => `${e.loc.join(".")}: ${e.msg}`).join("; ");
  return data.detail || "Unknown error.";
}

function showError(id, text) {
  $(id).textContent = text || "";
  $(id).hidden = !text;
}

// Calls show(seconds) now and every second. Returns a function that stops it.
function startClock(show) {
  const started = Date.now();
  show(0);
  const timer = setInterval(() => show(Math.round((Date.now() - started) / 1000)), 1000);
  return () => clearInterval(timer);
}

const status = (text, look = text) => el("span", "status " + look, text);

function definitionList(pairs) {
  const list = el("dl");
  for (const [name, value] of pairs) list.append(el("dt", "", name), el("dd", "", value));
  return list;
}

// ===================== Tabs =====================
const VIEWS = ["chat", "traces", "evals"];

function showView(name) {
  for (const view of VIEWS) {
    $("view-" + view).hidden = view !== name;
    $("tab-" + view).setAttribute("aria-selected", view === name);
  }
  if (name === "traces") renderCharts();   // a hidden canvas has no size, so draw when shown
}
for (const view of VIEWS) $("tab-" + view).onclick = () => showView(view);

function traceLink(traceId, text) {
  return button(text, "link mono", () => { showView("traces"); selectTrace(traceId); });
}

// ===================== Upload and profile =====================
$("choose-file").onclick = () => $("file-input").click();
$("file-input").onchange = (event) => {
  if (event.target.files[0]) uploadFile(event.target.files[0]);
  event.target.value = "";                 // so choosing the same file again still fires
};
$("drop-area").ondragover = (event) => { event.preventDefault(); $("drop-area").classList.add("over"); };
$("drop-area").ondragleave = () => $("drop-area").classList.remove("over");
$("drop-area").ondrop = (event) => {
  event.preventDefault();
  $("drop-area").classList.remove("over");
  if (event.dataTransfer.files[0] && !$("choose-file").disabled) uploadFile(event.dataTransfer.files[0]);
};

async function uploadFile(file) {
  showError("upload-error", "");
  $("upload-status").textContent = `Uploading ${file.name}…`;
  $("choose-file").disabled = true;
  const form = new FormData();
  form.append("file", file);
  const { ok, data } = await api("/datasets", { method: "POST", body: form });
  $("choose-file").disabled = false;
  $("upload-status").textContent = "";
  if (!ok) {                               // the previous dataset, if any, stays usable
    showError("upload-error", `${file.name} was not loaded. ${errorText(data)}`);
    return;
  }

  dataset = data;
  selectedTraceId = null;
  $("evals-result").replaceChildren();
  showError("evals-error", "");
  $("evals-status").textContent = evalsBusy ? "A run on the previous dataset is still finishing." : "Ready to run.";
  $("header-dataset").textContent = `${data.profile.filename} · ${formatNumber(data.profile.row_count)} rows`;
  renderProfile(data.profile);
  renderWaterfall(null);
  startNewChat();
  renderExamples(data.profile);
  updateControls();
  refreshTraces();
}

function renderProfile(profile) {
  const day = (iso) => iso.replace("T", " ").replace(":00Z", "");
  const missingTotal = Object.values(profile.missing_values).reduce((a, b) => a + b, 0);
  const columns = el("table", "", el("tr", "", el("th", "", "Column"), el("th", "", "Type"), el("th", "num", "Blank")));
  for (const column of profile.columns) {
    columns.append(el("tr", "", el("td", "mono", column.name), el("td", "", column.type),
      el("td", "num", profile.missing_values[column.name])));
  }
  $("profile").replaceChildren(
    definitionList([
      ["File", profile.filename],
      ["Rows", formatNumber(profile.row_count)],
      ["Robots", `${profile.robot_ids.length}: ${profile.robot_ids.join(", ")}`],
      ["From (UTC)", day(profile.time_range.start)],
      ["To (UTC)", day(profile.time_range.end)],
      ["Fields", profile.fields.join(", ")],
    ]),
    ...profile.warnings.map((warning) => el("p", "muted", "Note: " + warning)),
    ...(profile.ignored_columns.length ? [el("p", "muted", "Ignored columns: " + profile.ignored_columns.join(", "))] : []),
    el("details", "", el("summary", "", `Column types and ${missingTotal} blank cell(s)`), columns));
}

// Example questions use the uploaded file's own robots and dates.
function renderExamples(profile) {
  const robots = profile.robot_ids;
  const day = profile.time_range.start.slice(0, 10);
  const questions = [
    `Which robot applied the most nitrogen on ${day}?`,
    `How many times did ${robots[robots.length > 2 ? 2 : 0]} fault, and when?`,
    ...(robots.length > 1 ? [`Compare ${robots[0]} and ${robots[1]} on litres applied per kilometre driven.`] : []),
    `What was the weather on ${day}?`,
  ];
  $("examples").replaceChildren(...questions.map((question) =>
    button(question, "", () => { $("chat-input").value = question; $("chat-input").focus(); })));
}

// ===================== Chat =====================
function updateControls() {
  $("send").disabled = !dataset || chatBusy;
  $("chat-input").disabled = !dataset;
  $("chat-input").placeholder = dataset ? "Ask about this dataset" : "Upload a CSV to start";
  $("run-evals").disabled = !dataset || evalsBusy;
}

function startNewChat() {
  conversation = [];
  conversationNumber += 1;
  chatBusy = false;
  renderChat();
  updateControls();
}
$("new-chat").onclick = startNewChat;

function renderChat(waitingSeconds) {
  const log = $("chat-log");
  log.replaceChildren();
  if (!conversation.length) {
    log.append(el("p", "muted", dataset ? "Ask a question, or pick an example below." : "Upload a CSV of robot run logs to start."));
  }
  for (const message of conversation) {
    const bubble = el("div", `bubble ${message.role} ${message.outcome || ""}`, message.content);
    if (message.trace_id) {
      bubble.append(el("div", "meta", status(message.outcome), traceLink(message.trace_id, message.trace_id)));
    }
    log.append(bubble);
  }
  if (waitingSeconds !== undefined) {
    log.append(el("div", "bubble assistant muted", `Working… ${waitingSeconds} s`));
  }
  log.scrollTop = log.scrollHeight;
}

$("chat-form").onsubmit = async (event) => {
  event.preventDefault();
  const question = $("chat-input").value.trim();
  if (!question || !dataset || chatBusy) return;

  const asked = { role: "user", content: question };
  conversation.push(asked);
  $("chat-input").value = "";
  chatBusy = true;
  updateControls();
  const startedIn = conversationNumber;
  const stopClock = startClock((seconds) => { if (startedIn === conversationNumber) renderChat(seconds); });

  // Failed turns stay visible, but they are not part of the history the model sees.
  const history = conversation.filter((m) => !m.excluded).map(({ role, content }) => ({ role, content }));
  const { data } = await postJson(`/datasets/${dataset.dataset_id}/chat`, { messages: history });
  stopClock();
  refreshTraces();
  if (startedIn !== conversationNumber) return;   // New chat or another upload happened meanwhile

  const reply = data.trace_id
    ? { role: "assistant", content: data.reply, trace_id: data.trace_id, outcome: data.outcome }
    : { role: "assistant", content: errorText(data), outcome: "failed" };
  if (reply.outcome === "failed") {
    asked.excluded = reply.excluded = true;
    if (!$("chat-input").value) $("chat-input").value = question;   // easy to try again
  }
  conversation.push(reply);
  if (reply.trace_id) selectedTraceId = reply.trace_id;
  chatBusy = false;
  updateControls();
  renderChat();
  $("chat-input").focus();
};

// ===================== Traces and analytics =====================
async function refreshTraces() {
  const [traces, analytics] = await Promise.all([api("/traces"), api("/analytics")]);
  if (!traces.ok || !analytics.ok) return;
  renderMetrics(analytics.data);
  const changed = JSON.stringify(traces.data) !== JSON.stringify(traceList);
  traceList = traces.data;
  if (changed) {
    renderTraceTable();
    renderCharts();
  }
  if (selectedTraceId && $("waterfall").dataset.traceId !== selectedTraceId) selectTrace(selectedTraceId);
}
$("refresh").onclick = refreshTraces;

function renderMetrics(a) {
  const tools = Object.entries(a.tool_calls_by_name).map(([name, count]) => `${name} ${count}`).join(", ");
  const cards = [
    ["Turns", formatNumber(a.turns), `${a.chat_turns} chat, ${a.eval_turns} eval`],
    ["Model calls", formatNumber(a.model_calls), `${a.scoring_calls} for eval scoring`],
    ["Tool calls", formatNumber(a.tool_calls), tools || "none yet"],
    ["Input tokens", formatNumber(a.input_tokens), a.calls_without_usage ? `${a.calls_without_usage} call(s) unknown` : ""],
    ["Output tokens", formatNumber(a.output_tokens), ""],
    ["Estimated cost", formatCost(a.cost_usd),
      `${formatCost(a.scoring_cost_usd)} scoring` + (a.calls_without_cost ? `, ${a.calls_without_cost} call(s) unknown` : "")],
    ["Average latency", formatMs(a.average_latency_ms), "per turn"],
    ["p95 latency", formatMs(a.p95_latency_ms), "per turn"],
    ["Failed or capped", formatPercent(a.failed_or_capped_share), `${a.failed_turns} failed, ${a.capped_turns} capped`],
  ];
  $("metrics").replaceChildren(...cards.map(([label, value, detail]) =>
    el("div", "metric", el("div", "label", label), el("div", "value", value), el("div", "detail", detail))));
}

const SOURCE_NAMES = { chat: "Chat", eval: "Eval", eval_score: "Eval scoring" };

function renderTraceTable() {
  const rows = traceList.map((trace) => {
    const question = button(trace.question, "question", null);   // a real button, so the row works from the keyboard
    const time = trace.started_at.slice(11, 19);
    const row = el("tr", trace.trace_id === selectedTraceId ? "selected" : "",
      el("td", "", question, el("small", "", `${SOURCE_NAMES[trace.source]} · ${time} UTC · ${trace.dataset_id}`)),
      el("td", "", status(trace.outcome)),
      el("td", "num", formatMs(trace.duration_ms)),
      el("td", "num", `${formatNumber(trace.input_tokens)} / ${formatNumber(trace.output_tokens)}`),
      el("td", "num", trace.calls_without_cost === trace.model_calls ? "unknown" : formatCost(trace.cost_usd)));
    row.dataset.traceId = trace.trace_id;
    row.onclick = () => selectTrace(trace.trace_id);
    return row;
  });
  if (!rows.length) {
    const empty = el("td", "muted", "No traces yet. Ask a question in Chat.");
    empty.colSpan = 5;
    rows.push(el("tr", "", empty));
  }
  $("trace-rows").replaceChildren(...rows);
}

async function selectTrace(traceId) {
  selectedTraceId = traceId;
  for (const row of $("trace-rows").children) row.classList.toggle("selected", row.dataset.traceId === traceId);
  const { ok, data } = await api(`/traces/${traceId}`);
  if (selectedTraceId !== traceId) return;       // another trace was clicked while this one loaded
  if (ok) renderWaterfall(data);
  else $("waterfall").replaceChildren(el("p", "error-box", errorText(data)));
}

// ===================== Waterfall =====================
// One row per step on a shared time axis:
//   left  = 100 * step.start_ms / trace.duration_ms
//   width = 100 * step.duration_ms / trace.duration_ms
function renderWaterfall(trace) {
  const box = $("waterfall");
  box.dataset.traceId = trace ? trace.trace_id : "";
  if (!trace) {
    box.replaceChildren(el("p", "muted", "Select a trace to see where its time went."));
    return;
  }
  const totals = trace.totals;
  const stepsMs = trace.duration_ms - trace.overhead_ms;
  box.replaceChildren(
    el("div", "wf-title", trace.question),
    definitionList([
      ["Trace", el("span", "mono", trace.trace_id)],
      ["Outcome", status(trace.outcome)],
      ["Time", `${formatMs(trace.duration_ms)} total = ${formatMs(stepsMs)} in steps + ${formatMs(trace.overhead_ms)} between steps`],
      ["Usage", `${totals.model_calls} model and ${totals.tool_calls} tool call(s), ${formatNumber(totals.input_tokens)} tokens in, ` +
        `${formatNumber(totals.output_tokens)} out, ${totals.calls_without_cost === totals.model_calls ? "cost unknown" : formatCost(totals.cost_usd)}`],
      ...(trace.related_trace_id ? [["Scores turn", traceLink(trace.related_trace_id, trace.related_trace_id)]] : []),
      ...(trace.error ? [["Error", trace.error]] : []),
    ]));
  if (trace.slowest) box.append(el("div", "wf-slowest", trace.slowest));

  const percent = (ms) => (trace.duration_ms > 0 ? Math.min(100, (100 * ms) / trace.duration_ms) : 0);
  const detail = el("div");
  detail.id = "step-detail";
  const rows = trace.steps.map((step) => {
    const left = percent(step.start_ms) + "%", width = percent(step.duration_ms) + "%";
    const bar = el("span", `bar ${step.status === "error" ? "failed" : step.kind}`);
    bar.style.left = left;
    bar.style.width = width;
    // The clickable area is a separate button with a minimum width, so very fast steps can
    // still be clicked and focused while the coloured bar keeps its true width.
    const hit = button("", "bar-button", () => {
      for (const other of rows) other.classList.toggle("selected", other === row);
      renderStepDetail(detail, step);
    });
    hit.style.left = `min(${left}, 100% - 16px)`;
    hit.style.width = width;
    hit.setAttribute("aria-label", `${step.kind} step ${step.step_id}, ${step.name}, ${formatMs(step.duration_ms)}, ${step.status}`);
    addTooltip(hit, () => `${step.name}\nstarts at ${formatMs(step.start_ms)}\ntakes ${formatMs(step.duration_ms)}` +
      (step.error ? "\nerror" : ""));
    const label = el("span", "wf-label", (step.kind === "tool" ? "tool: " : "") + step.name + (step.error ? " (error)" : ""));
    label.title = label.textContent;
    const row = el("div", "wf-row", label, el("div", "wf-track", bar, hit), el("span", "num", formatMs(step.duration_ms)));
    return row;
  });
  const axis = el("div", "wf-axis", ...[0, 0.25, 0.5, 0.75, 1].map((part) => {
    const tick = el("span", "", formatMs(part * trace.duration_ms));
    tick.style.left = 100 * part + "%";
    return tick;
  }));
  box.append(...rows, el("div", "wf-row", el("span"), axis, el("span")));
  if (!rows.length) box.append(el("p", "muted", "This turn failed before its first step."));

  detail.append(el("p", "muted", "Click a bar to see that step's arguments, result, tokens and cost."));
  box.append(detail,
    el("div", "actions", copyButton("Copy trace ID", trace.trace_id), copyButton("Copy trace JSON", JSON.stringify(trace, null, 2))),
    jsonDetails("Conversation and reply", { messages: trace.messages, reply: trace.reply }),
    jsonDetails("Raw trace JSON", trace));
}

function renderStepDetail(box, step) {
  const facts = [
    ["Status", status(step.status, step.status === "ok" ? "answered" : "failed")],
    ["Timing", `starts at ${formatMs(step.start_ms)}, takes ${formatMs(step.duration_ms)}, ends at ${formatMs(step.start_ms + step.duration_ms)}`],
  ];
  const blocks = [];
  if (step.kind === "model") {
    facts.push(["Model", step.model], ["Input", step.sees],
      ["Tokens", step.usage ? `${formatNumber(step.usage.input_tokens)} in, ${formatNumber(step.usage.output_tokens)} out` : "unknown"],
      ["Cost", step.cost_usd == null ? "unknown" : `$${step.cost_usd.toFixed(6)} at $${step.usd_per_million_tokens[0]} in / $${step.usd_per_million_tokens[1]} out per million tokens`]);
    if (step.output) blocks.push(el("h3", "", "Model output"), jsonBlock(step.output));
  } else if (step.kind === "tool") {
    facts.push(["Call ID", el("span", "mono", step.call_id)]);
    blocks.push(el("h3", "", "Arguments"), jsonBlock(step.arguments), el("h3", "", "Result"), jsonBlock(step.result));
  }
  if (step.error) facts.push(["Error", step.error]);
  box.replaceChildren(el("h3", "", `Step ${step.step_id}: ${step.name}`), definitionList(facts), ...blocks,
    jsonDetails("Raw step JSON", step));
}

const jsonBlock = (value) => el("pre", "", JSON.stringify(value, null, 2));
const jsonDetails = (title, value) => el("details", "", el("summary", "", title), jsonBlock(value));

function copyButton(text, value) {
  const node = button(text, "", async () => {
    try {
      await navigator.clipboard.writeText(value);
      node.textContent = "Copied";
    } catch (error) {
      node.textContent = "Copy was blocked by the browser";
    }
    setTimeout(() => { node.textContent = text; }, 1500);
  });
  return node;
}

// ===================== Tooltip =====================
function showTooltip(text, x, y) {
  const tip = $("tooltip");
  tip.textContent = text;
  tip.hidden = false;
  tip.style.left = Math.min(x + 12, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.min(y + 12, innerHeight - tip.offsetHeight - 8) + "px";
}
const hideTooltip = () => { $("tooltip").hidden = true; };

function addTooltip(node, getText) {
  node.onmousemove = (event) => showTooltip(getText(), event.clientX, event.clientY);
  node.onmouseleave = hideTooltip;
}

// ===================== Charts =====================
function renderCharts() {
  if ($("view-traces").hidden) return;
  const turns = traceList.filter((trace) => trace.source !== "eval_score").reverse();   // oldest first
  drawBars($("latency-chart"), turns, [{ name: "Latency", color: "#475569", value: (t) => t.duration_ms / 1000 }],
    (v) => (v ? +v.toFixed(2) + " s" : "0"));
  drawBars($("tokens-chart"), turns, [
    { name: "Input", color: "#2a78d6", value: (t) => t.input_tokens },
    { name: "Output", color: "#eb6834", value: (t) => t.output_tokens },
  ], (v) => formatNumber(Math.round(v)));
}
window.addEventListener("resize", renderCharts);

// A clean axis maximum: the smallest of 1, 2, 4, 5 or 10 times a power of ten that fits.
function niceMaximum(value) {
  const power = 10 ** Math.floor(Math.log10(value));
  return [1, 2, 4, 5, 10].map((n) => n * power).find((n) => n >= value);
}

// One bar per turn. Several series are stacked, the first at the bottom.
function drawBars(canvas, turns, series, format) {
  const width = canvas.clientWidth, height = canvas.clientHeight, scale = devicePixelRatio || 1;
  canvas.width = width * scale;                  // draw at full screen resolution
  canvas.height = height * scale;
  const g = canvas.getContext("2d");
  g.scale(scale, scale);
  g.font = "11px system-ui, sans-serif";
  g.fillStyle = "#5b6678";
  canvas.onmousemove = canvas.onclick = null;
  if (!turns.length) {
    g.textAlign = "center";
    g.fillText("No turns yet", width / 2, height / 2);
    return;
  }

  const left = 58, right = 8, top = 8, bottom = 24;
  const plotWidth = width - left - right, plotHeight = height - top - bottom;
  const totalOf = (turn) => series.reduce((sum, s) => sum + s.value(turn), 0);
  const maximum = niceMaximum(Math.max(...turns.map(totalOf)) || 1);
  const y = (value) => top + plotHeight * (1 - value / maximum);

  g.textAlign = "right";
  for (const part of [0, 0.5, 1]) {              // horizontal grid lines with labels
    g.fillStyle = "#e5e9ef";
    g.fillRect(left, Math.round(y(part * maximum)), plotWidth, 1);
    g.fillStyle = "#5b6678";
    g.fillText(format(part * maximum), left - 8, y(part * maximum) + 4);
  }

  const slot = plotWidth / turns.length;
  const barWidth = Math.max(1, Math.min(24, slot * 0.7));
  turns.forEach((turn, i) => {
    let base = 0;
    const x = left + slot * i + (slot - barWidth) / 2;
    series.forEach((s, layer) => {
      const value = s.value(turn);
      const barTop = y(base + value), gap = layer > 0 ? 2 : 0;   // 2px of background between stacked parts
      g.fillStyle = s.color;
      g.fillRect(x, barTop, barWidth, Math.max(value > 0 ? 1 : 0, y(base) - barTop - gap));
      base += value;
    });
  });

  g.fillStyle = "#5b6678";
  g.textAlign = "center";
  const labelEvery = Math.ceil(turns.length / Math.max(1, Math.floor(plotWidth / 36)));
  turns.forEach((_, i) => { if (i % labelEvery === 0) g.fillText(i + 1, left + slot * (i + 0.5), height - 8); });

  const turnAt = (event) => turns[Math.floor((event.offsetX - left) / slot)];
  canvas.onmousemove = (event) => {
    const turn = turnAt(event);
    canvas.style.cursor = turn ? "pointer" : "default";
    if (!turn) return hideTooltip();
    const lines = series.map((s) => `${s.name}: ${format(s.value(turn))}`);
    showTooltip(`Turn ${turns.indexOf(turn) + 1}: ${turn.question}\n${lines.join("\n")}`, event.clientX, event.clientY);
  };
  canvas.onmouseleave = hideTooltip;
  canvas.onclick = (event) => { if (turnAt(event)) selectTrace(turnAt(event).trace_id); };
}

// ===================== Evaluations =====================
$("run-evals").onclick = async () => {
  if (!dataset || evalsBusy) return;
  evalsBusy = true;
  updateControls();
  showError("evals-error", "");
  $("evals-result").replaceChildren();
  const { dataset_id: datasetId, profile } = dataset;

  let result = await api("/evals");              // the bundled evals.json
  if (result.ok) {
    const count = result.data.length;
    const stopClock = startClock((seconds) => {
      $("evals-status").textContent = `Running ${count} cases on ${profile.filename}… ${seconds} s. This can take a few minutes.`;
    });
    result = await postJson(`/datasets/${datasetId}/evals`, result.data);
    stopClock();
  }
  evalsBusy = false;
  updateControls();
  refreshTraces();
  if (dataset.dataset_id !== datasetId) {
    $("evals-status").textContent = "The dataset changed during the run, so its results are not shown here. Its traces are kept.";
    return;
  }
  $("evals-status").textContent = result.ok ? `Finished on ${profile.filename}.` : "";
  if (result.ok) renderEvals(result.data);
  else showError("evals-error", "The run failed. " + errorText(result.data));
};

function renderEvals(run) {
  const table = el("table", "", el("tr", "",
    ...["#", "Verdict", "Question", "Expected", "Actual reply", "Reason", "Traces"].map((name) => el("th", "", name))));
  run.results.forEach((result, i) => {
    const links = el("td", "", traceLink(result.trace_id, "turn"));
    if (result.scoring_trace_id) links.append(" · ", traceLink(result.scoring_trace_id, "scoring"));
    const question = el("td", "text", result.question);
    if (result.messages.length > 1) {
      question.append(el("details", "", el("summary", "muted", "Earlier messages"),
        ...result.messages.slice(0, -1).map((m) => el("p", "muted", `${m.role}: ${m.content}`))));
    }
    table.append(el("tr", "", el("td", "num", i + 1), el("td", "", status(result.pass ? "pass" : "fail")), question,
      el("td", "text", result.expected), el("td", "text", result.reply), el("td", "text muted", result.reason), links));
  });
  const scroll = el("div", "table-scroll", table);
  scroll.style.maxHeight = "none";
  $("evals-result").replaceChildren(
    el("div", "score", `${formatPercent(run.pass_rate)} passed (${run.passed} / ${run.total})`), scroll);
}

// ===================== Start =====================
renderChat();
renderTraceTable();
renderWaterfall(null);
updateControls();
refreshTraces();
// Also pick up turns made elsewhere (curl, another tab, a running evaluation).
setInterval(() => { if (!document.hidden) refreshTraces(); }, 4000);
