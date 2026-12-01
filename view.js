const statuses = {
  consistent: { label: "Match", icon: "✓" },
  inconsistent: { label: "Mismatch", icon: "×" },
  unknown: { label: "Unknown", icon: "?" },
};
const formatPercent = new Intl.NumberFormat("en", { maximumFractionDigits: 1 }).format;
const formatDollars = new Intl.NumberFormat("en", { maximumFractionDigits: 0 }).format;
const formatValue = new Intl.NumberFormat("en", { maximumFractionDigits: 2 }).format;
const formatDifferenceNumber = new Intl.NumberFormat("en", { maximumFractionDigits: 2 }).format;
const formatDifference = (value) => value > 0 && value < 0.01 ? "<0.01" : formatDifferenceNumber(value);
const units = {
  percent: ["", "%"],
  usd: ["US$ ", ""],
  years: ["", " years"],
  per_1000: ["", " per 1,000 births"],
  births_per_woman: ["", " births per woman"],
};

export function mountApp(document, loadEngine) {
  const get = (id) => document.getElementById(id);
  const button = get("check");
  const edit = get("edit");
  const input = get("claim-text");
  const documentCard = input.closest(".document");
  const originalExample = input.value;
  const annotated = get("annotated-text");
  const results = get("results");
  const notes = get("notes");
  const lines = get("note-lines");
  const matchRule = get("match-rule");
  const empty = get("empty-result");
  const loading = get("loading");
  const progress = get("model-progress");
  const progressValue = get("model-progress-value");
  const status = get("operation-status");
  const guide = get("example-guide");

  function drawLines() {
    const frame = lines.getBoundingClientRect();
    if (!frame.width || results.hidden) {
      lines.replaceChildren();
      return;
    }
    const gutter = documentCard.getBoundingClientRect().right - frame.left;
    const paths = Array.from(notes.children, (note, i) => {
      const rects = get(`claim-value-${i + 1}`).getClientRects();
      const mark = rects[rects.length - 1];
      const badge = note.querySelector(".note-back").getBoundingClientRect();
      const startX = mark.right - frame.left;
      const startY = mark.bottom - frame.top + 1;
      const endX = note.getBoundingClientRect().left - frame.left;
      const endY = badge.top + badge.height / 2 - frame.top;
      const middle = (gutter + endX) / 2;
      const path = document.createElementNS(lines.namespaceURI, "path");
      path.setAttribute("d", `M ${startX} ${startY} H ${gutter} C ${middle} ${startY}, ${middle} ${endY}, ${endX} ${endY}`);
      return path;
    });
    lines.replaceChildren(...paths);
  }

  const ResizeObserver = document.defaultView.ResizeObserver;
  if (ResizeObserver) {
    const observer = new ResizeObserver(drawLines);
    observer.observe(annotated);
    observer.observe(results);
  }

  function onProgress(event) {
    if (event.status === "progress" && event.file?.endsWith(".onnx") && event.total > 0) {
      progress.max = event.total;
      progress.value = event.loaded;
      progressValue.textContent = `${Math.floor(progress.position * 100)}%`;
    }
    if (event.status === "done" && event.file?.endsWith(".onnx")) {
      loading.hidden = true;
      status.textContent = "Preparing the model…";
    }
  }

  let enginePromise;
  let engineReady = false;
  function getEngine() {
    if (!enginePromise) {
      loading.hidden = false;
      progress.removeAttribute("value");
      progressValue.textContent = "";
      status.textContent = "Getting ready to check…";
      enginePromise = loadEngine(onProgress).then((engine) => {
        engineReady = true;
        loading.hidden = true;
        status.textContent = "Ready to check.";
        return engine;
      }).catch((error) => {
        enginePromise = undefined;
        loading.hidden = true;
        status.textContent = "Could not start. Check your connection, then press Check again or reload the page.";
        throw error;
      });
    }
    return enginePromise;
  }

  let queue = Promise.resolve();
  function check(text) {
    if (typeof text !== "string") return Promise.reject(new TypeError("text must be a string"));
    const task = queue.then(async () => (await getEngine()).checkText(text));
    queue = task.catch(() => {});
    return task;
  }

  function makeNote(verdict, engine, number) {
    const note = get("verdict-note").content.firstElementChild.cloneNode(true);
    const field = (name) => note.querySelector(`[data-field="${name}"]`);
    const { label, icon } = statuses[verdict.status];
    note.id = `note-${number}`;
    note.dataset.status = verdict.status;
    const back = note.querySelector(".note-back");
    back.href = `#claim-${number}`;
    back.textContent = String(number);
    back.setAttribute("aria-label", `Back to number ${number} in the text`);
    field("status").textContent = label;
    note.querySelector(".status-icon").textContent = icon;
    field("claim").textContent = verdict.claim.value_text;

    const reason = get("unknown-reasons").content.querySelector(`[data-reason="${verdict.reason_code}"]`);
    field("unknown").hidden = verdict.status !== "unknown";
    field("unknown").textContent = reason?.textContent ?? "No matching official series";

    const difference = field("difference");
    const differenceValue = field("difference-value");
    const differenceLabel = field("difference-label");
    difference.hidden = verdict.status === "unknown";
    if (verdict.difference_pp !== null) {
      differenceValue.textContent = `${formatDifference(verdict.difference_pp)} pp`;
      differenceLabel.textContent = "Difference in percentage points";
    } else if (verdict.relative_difference !== null) {
      differenceValue.textContent = `${formatDifference(verdict.relative_difference * 100)}%`;
      differenceLabel.textContent = "Relative difference";
    } else if (verdict.official_value === 0) {
      differenceLabel.textContent = "Relative difference is undefined when the official value is zero.";
    }

    const kind = engine.dataset.indicators[verdict.indicator_id]?.unit_kind;
    const [prefix, suffix] = units[kind] ?? ["", ""];
    const official = field("official");
    const value = verdict.official_value;
    if (value === null) {
      official.textContent = "—";
    } else {
      const format = kind === "percent" ? formatPercent : kind === "usd" ? formatDollars : formatValue;
      official.textContent = `${prefix}${format(value)}${suffix}`;
      official.title = `${prefix}${value}${suffix}`;
    }
    const year = verdict.official_year ?? verdict.claim.year;
    const latest = verdict.official_year !== null && verdict.claim.year === null;
    field("year").textContent = year === null ? "No year given" : `${year}${latest ? " (latest available)" : ""}`;
    field("indicator").textContent = verdict.indicator_name ?? "—";
    const url = field("url");
    url.hidden = !verdict.source_url;
    field("no-source").hidden = !url.hidden;
    if (verdict.source_url) {
      url.href = verdict.source_url;
      url.textContent = verdict.source_url;
    }
    return note;
  }

  function display(text, verdicts, engine) {
    annotated.replaceChildren();
    notes.replaceChildren();
    let cursor = 0;
    verdicts.forEach((verdict, i) => {
      const number = i + 1;
      const [start, end] = verdict.claim.span;
      annotated.append(text.slice(cursor, start));
      const link = document.createElement("a");
      link.className = "claim-mark";
      link.id = `claim-${number}`;
      link.href = `#note-${number}`;
      link.dataset.status = verdict.status;
      link.setAttribute("aria-labelledby", `claim-value-${number}`);
      link.setAttribute("aria-describedby", `claim-label-${number}`);

      const mark = document.createElement("mark");
      mark.id = `claim-value-${number}`;
      mark.textContent = text.slice(start, end);
      const tag = document.createElement("sup");
      tag.className = "claim-number";
      tag.setAttribute("aria-hidden", "true");
      tag.textContent = String(number);
      const description = document.createElement("span");
      description.id = `claim-label-${number}`;
      description.className = "visually-hidden";
      description.textContent = `Result ${number}: ${statuses[verdict.status].label}`;
      link.append(mark, tag, description);
      annotated.append(link);
      notes.append(makeNote(verdict, engine, number));
      cursor = end;
    });
    annotated.append(text.slice(cursor));
    empty.hidden = verdicts.length > 0;
    matchRule.hidden = verdicts.length === 0;
    input.hidden = true;
    annotated.hidden = false;
    edit.hidden = false;
    guide.hidden = true;
    results.hidden = false;
    drawLines();
    status.textContent = verdicts.length ? `${verdicts.length} ${verdicts.length === 1 ? "result" : "results"}.` : empty.textContent;
  }

  let busy = false;
  button.addEventListener("click", async () => {
    if (busy) return;
    busy = true;
    input.readOnly = true;
    button.setAttribute("aria-disabled", "true");
    edit.disabled = true;
    if (engineReady) status.textContent = "Checking…";
    try {
      const text = input.value;
      const verdicts = await check(text);
      display(text, verdicts, await getEngine());
    } catch {
      if (engineReady) status.textContent = "Something went wrong while checking. Press Check to try again.";
    } finally {
      input.readOnly = false;
      edit.disabled = false;
      button.removeAttribute("aria-disabled");
      busy = false;
    }
  });

  function updateGuide() {
    guide.textContent = input.value === originalExample ?
      "The text below is an example. Paste your own text." : "Paste English text and press Check.";
  }
  input.addEventListener("input", updateGuide);
  edit.addEventListener("click", () => {
    results.hidden = true;
    matchRule.hidden = true;
    annotated.hidden = true;
    annotated.replaceChildren();
    notes.replaceChildren();
    lines.replaceChildren();
    edit.hidden = true;
    input.hidden = false;
    guide.hidden = false;
    updateGuide();
    status.textContent = "";
    input.focus();
  });

  button.disabled = false;
  getEngine().catch(() => {});
  return Object.freeze({ check });
}
