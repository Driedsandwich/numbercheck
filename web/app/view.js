const statuses = {
  consistent: { label: "Match", summary: "合う", icon: "✓" },
  inconsistent: { label: "Mismatch", summary: "合わない", icon: "×" },
  unknown: { label: "Unknown", summary: "分からない", icon: "?" },
};
const formatValue = new Intl.NumberFormat("en", { maximumFractionDigits: 12 }).format;
const formatDifference = new Intl.NumberFormat("en", { maximumFractionDigits: 2 }).format;
const units = {
  percent: ["", "%"],
  usd: ["US$ ", ""],
  years: ["", " 年"],
  per_1000: ["", "（出生千人あたり）"],
  births_per_woman: ["", "（女性一人あたり）"],
};

export function mountApp(document, loadEngine) {
  const get = (id) => document.getElementById(id);
  const button = get("check");
  const edit = get("edit");
  const input = get("claim-text");
  const originalExample = input.value;
  const annotated = get("annotated-text");
  const results = get("results");
  const notes = get("notes");
  const empty = get("empty-result");
  const loading = get("loading");
  const progress = get("model-progress");
  const progressValue = get("model-progress-value");
  const status = get("operation-status");
  const guide = get("example-guide");

  function onProgress(event) {
    if (event.status === "progress" && event.file?.endsWith(".onnx") && event.total > 0) {
      progress.max = event.total;
      progress.value = event.loaded;
      progressValue.textContent = `${Math.floor(progress.position * 100)}%`;
    }
    if (event.status === "done" && event.file?.endsWith(".onnx")) {
      loading.hidden = true;
      status.textContent = "モデルを準備しています。";
    }
  }

  let enginePromise;
  let engineReady = false;
  function getEngine() {
    if (!enginePromise) {
      loading.hidden = false;
      progress.removeAttribute("value");
      progressValue.textContent = "";
      status.textContent = "確認の準備をしています。";
      enginePromise = loadEngine(onProgress).then((engine) => {
        engineReady = true;
        loading.hidden = true;
        status.textContent = "確認できます。";
        return engine;
      }).catch((error) => {
        enginePromise = undefined;
        loading.hidden = true;
        status.textContent = "準備に失敗しました。通信状況を確かめて、もう一度 Check を押すか頁を再読み込みしてください。";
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
    const { label, summary, icon } = statuses[verdict.status];
    note.id = `note-${number}`;
    note.dataset.status = verdict.status;
    const back = note.querySelector(".note-back");
    back.href = `#claim-${number}`;
    back.textContent = String(number);
    back.setAttribute("aria-label", `文中の数 ${number} へ戻る`);
    field("status").textContent = label;
    field("summary").textContent = summary;
    note.querySelector(".status-icon").textContent = icon;
    field("claim").textContent = verdict.claim.value_text;

    const reason = get("unknown-reasons").content.querySelector(`[data-reason="${verdict.reason_code}"]`);
    field("unknown").hidden = verdict.status !== "unknown";
    field("unknown").textContent = reason?.textContent ?? "この主張を公式の値と照らせません。";

    const difference = field("difference");
    difference.hidden = verdict.status === "unknown";
    if (verdict.difference_pp !== null) {
      difference.append(`差 ${formatDifference(verdict.difference_pp)} `,
        get("difference-points").content.cloneNode(true));
    } else if (verdict.relative_difference !== null) {
      difference.textContent = `相対差 ${formatDifference(verdict.relative_difference * 100)}%`;
    } else if (verdict.official_value === 0) {
      difference.textContent = "公式値が 0 のため相対差を出せません。";
    }

    const kind = engine.dataset.indicators[verdict.indicator_id]?.unit_kind;
    const [prefix, suffix] = units[kind] ?? ["", ""];
    field("official").textContent = verdict.official_value === null ?
      "未確認" : `${prefix}${formatValue(verdict.official_value)}${suffix}`;
    const year = verdict.official_year ?? verdict.claim.year;
    const latest = verdict.official_year !== null && verdict.claim.year === null;
    field("year").textContent = year === null ? "年の指定なし" : `${year} 年${latest ? "（収録中の最新年）" : ""}`;
    field("indicator").textContent = verdict.indicator_name ?? "未特定";
    if (!verdict.indicator_name) field("indicator").removeAttribute("lang");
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
      description.lang = "ja";
      description.className = "visually-hidden";
      description.textContent = `確認結果 ${number}、${statuses[verdict.status].summary}`;
      link.append(mark, tag, description);
      annotated.append(link);
      notes.append(makeNote(verdict, engine, number));
      cursor = end;
    });
    annotated.append(text.slice(cursor));
    empty.hidden = verdicts.length > 0;
    input.hidden = true;
    annotated.hidden = false;
    edit.hidden = false;
    guide.hidden = true;
    results.hidden = false;
    status.textContent = verdicts.length ? `${verdicts.length} 件の確認結果があります。` : empty.textContent;
  }

  let busy = false;
  button.addEventListener("click", async () => {
    if (busy) return;
    busy = true;
    input.readOnly = true;
    button.setAttribute("aria-disabled", "true");
    edit.disabled = true;
    if (engineReady) status.textContent = "確認しています。";
    try {
      const text = input.value;
      const verdicts = await check(text);
      display(text, verdicts, await getEngine());
    } catch {
      if (engineReady) status.textContent = "確認中にエラーが起きました。もう一度 Check を押してください。";
    } finally {
      input.readOnly = false;
      edit.disabled = false;
      button.removeAttribute("aria-disabled");
      busy = false;
    }
  });

  function updateGuide() {
    guide.textContent = input.value === originalExample ?
      "下の文は例。自分の文を貼ってください。" : "英語の文を貼り、Check を押してください。";
  }
  input.addEventListener("input", updateGuide);
  edit.addEventListener("click", () => {
    results.hidden = true;
    annotated.hidden = true;
    annotated.replaceChildren();
    notes.replaceChildren();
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
