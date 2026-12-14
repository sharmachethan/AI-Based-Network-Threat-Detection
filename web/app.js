"use strict";

const state = { incidents: [], predictions: [], events: [], selected: null, view: "overview" };
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function element(tag, className = "", content = "") {
  const item = document.createElement(tag);
  if (className) item.className = className;
  item.textContent = String(content);
  return item;
}
function replace(target, ...children) { target.replaceChildren(...children); }
function formatDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
}
function percent(value) {
  return typeof value === "number" ? `${(value * 100).toFixed(2)}%` : "—";
}
function message(text, error = false) {
  const banner = $("#message");
  banner.textContent = text;
  banner.classList.toggle("error", error);
  banner.hidden = false;
  window.setTimeout(() => { banner.hidden = true; }, 6500);
}
async function api(path, options) {
  const response = await fetch(path, { cache: "no-store", ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  return data;
}
function badge(label) {
  return element("span", `pill ${String(label).toLowerCase()}`, String(label).replaceAll("_", " "));
}
function incidentCard(incident, onClick) {
  const card = element("button", `incident-item${state.selected === incident.id ? " active" : ""}`);
  const top = element("div", "item-top");
  top.append(element("strong", "", `Incident #${incident.id}`), badge(incident.severity));
  card.append(top, element("span", "item-key", incident.correlation_key));
  const meta = element("div", "item-meta");
  meta.append(badge(incident.status), element("span", "", `${incident.alert_count} linked alert${incident.alert_count === 1 ? "" : "s"}`),
    element("span", "", formatDate(incident.last_seen)));
  card.append(meta);
  card.addEventListener("click", onClick);
  return card;
}
function navigate(view) {
  state.view = view;
  $$(".view").forEach((section) => section.classList.toggle("active", section.id === `view-${view}`));
  $$('[data-view]').forEach((button) => {
    const active = button.dataset.view === view;
    button.classList.toggle("selected", active);
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  $("#page-title").textContent = { overview: "Overview", incidents: "Incidents", import: "Data import", evaluation: "Evaluation" }[view];
  if (view === "evaluation") loadEvaluation();
  window.scrollTo({ top: 0, behavior: "smooth" });
}
function renderOverview() {
  const incidents = state.incidents;
  $("#stat-open").textContent = incidents.filter((x) => x.status === "open").length;
  $("#stat-high").textContent = incidents.filter((x) => x.severity === "high").length;
  $("#stat-events").textContent = state.events.length;
  $("#stat-predictions").textContent = state.predictions.length;
  const cards = incidents.slice(0, 6).map((incident) => incidentCard(incident, () => {
    state.selected = incident.id;
    navigate("incidents");
    renderIncidents();
    loadIncident(incident.id);
  }));
  replace($("#overview-incidents"), ...(cards.length ? cards : [element("p", "empty", "No incidents yet. Import the recorded demo alerts to populate this queue.")]));
  const recent = state.predictions.slice(0, 6).map((item) => {
    const row = element("div", "activity-row");
    const identity = element("div", "activity-identity");
    identity.append(element("strong", "", item.flow_id), element("small", "", formatDate(item.created_at)));
    row.append(identity, badge(item.prediction), element("span", "activity-probability",
      `${(Number(item.attack_probability) * 100).toFixed(1)}% attack score`));
    return row;
  });
  replace($("#recent-predictions"), ...(recent.length ? recent : [element("p", "empty", "No flow predictions yet. Import a feature CSV to begin.")]));
}
function renderIncidents() {
  const status = $("#status-filter").value;
  const search = $("#incident-search").value.trim().toLowerCase();
  const rows = state.incidents.filter((incident) => (!status || incident.status === status) &&
    (!search || String(incident.id).includes(search) || incident.correlation_key.toLowerCase().includes(search)));
  $("#incident-count").textContent = `${rows.length} shown · latest 200`;
  replace($("#incident-list"), ...(rows.length ? rows.map((incident) => incidentCard(incident, () => {
    state.selected = incident.id;
    renderIncidents();
    loadIncident(incident.id);
  })) : [element("p", "empty", "No incidents match this status.")]));
}
function evidenceRow(title, subtitle) {
  const row = element("div", "event-row");
  row.append(element("strong", "", title), element("span", "", subtitle));
  return row;
}
async function loadIncident(id) {
  const container = $("#incident-detail");
  replace(container, element("div", "empty", "Loading incident evidence…"));
  try {
    const incident = await api(`/incidents/${id}`);
    if (state.selected !== id) return;
    const header = element("div");
    header.append(element("span", "eyebrow", "INVESTIGATION RECORD"), element("h3", "", `Incident #${id}`),
      element("p", "meta", `${incident.correlation_key} · First seen ${formatDate(incident.first_seen)} · Last seen ${formatDate(incident.last_seen)}`));
    const caseExport = element("a", "button secondary", "Download case JSON ↓");
    caseExport.href = `/incidents/${id}/export.json`;
    caseExport.download = `incident-${id}.json`;
    header.append(caseExport);
    const form = element("form", "detail-form");
    const statusLabel = element("label", "", "ANALYST STATUS");
    const select = element("select");
    for (const option of ["open", "investigating", "resolved", "false_positive"]) {
      const opt = element("option", "", option.replaceAll("_", " "));
      opt.value = option;
      select.append(opt);
    }
    select.value = incident.status;
    const noteLabel = element("label", "", "ANALYST NOTE");
    const note = element("textarea");
    note.maxLength = 2000;
    note.value = incident.analyst_note;
    const save = element("button", "button primary", "Save investigation →");
    save.type = "submit";
    form.append(statusLabel, select, noteLabel, note, save);
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      save.disabled = true;
      try {
        await api(`/incidents/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: select.value, note: note.value }) });
        message(`Incident #${id} updated.`);
        await refresh();
        await loadIncident(id);
      } catch (error) { message(error.message, true); }
      finally { save.disabled = false; }
    });
    const eventsTitle = element("h4", "", `Recorded alerts · ${incident.security_events.length}`);
    const events = incident.security_events.length ? incident.security_events.map((item) =>
      evidenceRow(item.signature, `${item.src_ip} → ${item.dest_ip || "unknown"} · severity ${item.severity} · ${formatDate(item.event_at)}`))
      : [element("p", "muted", "No recorded security alerts linked.")];
    const flowTitle = element("h4", "", `ML flow predictions · ${incident.alerts.length}`);
    const flows = incident.alerts.length ? incident.alerts.map((item) => {
      let explanation = "";
      try { explanation = JSON.parse(item.explanation).summary || ""; } catch { explanation = item.explanation || ""; }
      return evidenceRow(`${item.flow_id} · ${item.prediction} · ${(item.attack_probability * 100).toFixed(1)}%`,
        `${formatDate(item.created_at)} · ${explanation}`);
    }) : [element("p", "muted", "No model predictions linked.")];
    const auditTitle = element("h4", "", "Audit trail");
    const audit = incident.audit.map((item) => evidenceRow(`${item.action.replaceAll("_", " ")} · ${item.new_status || ""}`,
      `${formatDate(item.created_at)} · ${item.note || "No note"}`));
    replace(container, header, form, eventsTitle, ...events, flowTitle, ...flows, auditTitle, ...audit);
  } catch (error) { replace(container, element("p", "empty", error.message)); }
}
async function refresh() {
  try {
    const [incidentData, predictionData, eventData] = await Promise.all([
      api("/incidents?limit=200"), api("/predictions?limit=200"), api("/events?limit=200")
    ]);
    state.incidents = incidentData.incidents;
    state.predictions = predictionData.predictions;
    state.events = eventData.events;
    $("#connection").textContent = "● API connected";
    $("#connection").classList.remove("error");
    renderOverview();
    renderIncidents();
  } catch (error) {
    $("#connection").textContent = "● API unavailable";
    $("#connection").classList.add("error");
    message(error.message, true);
  }
}
function table(headers, rows) {
  const tableEl = element("table", "eval-table");
  const head = element("tr");
  headers.forEach((value) => head.append(element("th", "", value)));
  const thead = element("thead"); thead.append(head); tableEl.append(thead);
  const tbody = element("tbody");
  for (const row of rows) {
    const tr = element("tr");
    row.forEach((value) => tr.append(element("td", "", value)));
    tbody.append(tr);
  }
  tableEl.append(tbody);
  return tableEl;
}
async function loadEvaluation() {
  const container = $("#evaluation-content");
  replace(container, element("p", "muted", "Loading saved reports…"));
  try {
    const data = await api("/evaluation/summary");
    const reports = data.reports;
    const sections = [];
    if (reports.random_split) {
      const section = element("div", "eval-group");
      section.append(element("h3", "", "Held-out random split"),
        element("p", "", "Related network flows may be present in both partitions."));
      section.append(table(["Model", "Recall", "Precision", "F1", "False positives", "Missed attacks"],
        Object.entries(reports.random_split).map(([name, m]) =>
          [name, percent(m.attack_recall), percent(m.attack_precision), percent(m.attack_f1),
            Number(m.false_positives).toLocaleString(), Number(m.false_negatives).toLocaleString()])));
      sections.push(section);
    }
    for (const [filename, report] of Object.entries(reports)) {
      if (!filename.startsWith("capture_holdout_")) continue;
      const section = element("div", "eval-group");
      section.append(element("h3", "", `Held-out ${report.test_day} · ${report.training_sampling || "uniform training"}`),
        element("p", "", `Training class mix: ${report.training_class_counts?.attack ?? "?"} attacks; threshold selected on a different capture day.`));
      section.append(table(["Model", "Recall", "Precision", "False positives", "Missed attacks"],
        Object.entries(report.test).map(([name, m]) => [name, percent(m.attack_recall),
          percent(m.attack_precision), Number(m.false_positives).toLocaleString(),
          Number(m.false_negatives).toLocaleString()])));
      sections.push(section);
    }
    if (reports.exact_feature_overlap) sections.push(element("p", "muted",
      `${Number(reports.exact_feature_overlap.rows).toLocaleString()} test rows exactly match a training feature vector; distinct rows may still share capture context.`));
    replace(container, ...(sections.length ? sections : [element("p", "empty", "No evaluation reports found yet.")]));
  } catch (error) { replace(container, element("p", "empty", error.message)); }
  await loadGeneralization();
}
async function loadGeneralization() {
  const container = $("#generalization-content");
  replace(container, element("p", "muted", "Loading derived failure analysis…"));
  try {
    const data = await api("/evaluation/generalization");
    const daySections = [];
    for (const day of ["friday", "tuesday"]) {
      const report = data[day];
      const families = report.attack_source_labels_absent_from_training;
      const group = element("div", "eval-group");
      group.append(element("h3", "", `${day[0].toUpperCase()}${day.slice(1)} held out · ${report.test_rows.toLocaleString()} flows`),
        element("p", "", `Test mix: ${report.test_class_counts.benign.toLocaleString()} benign and ` +
          `${report.test_class_counts.attack.toLocaleString()} attacks. ` +
          `Attack source labels absent from training: ${families.join(", ")}.`));
      const rows = [];
      const familyRows = [];
      for (const experiment of report.experiments) {
        for (const [name, model] of Object.entries(experiment.models)) {
          const modelLabel = name === "logistic_regression" ? "Logistic Regression" : "Gradient Boosting";
          const sampleLabel = experiment.training_sampling === "uniform" ? "Uniform" : "Attack enriched";
          rows.push([sampleLabel, modelLabel, percent(model.attack_recall),
            model.false_positives.toLocaleString(), model.false_positives_per_1000_benign.toFixed(1)]);
          familyRows.push([sampleLabel, modelLabel,
            ...families.map((label) => percent(model.source_labels[label]?.recall))]);
        }
      }
      group.append(element("h3", "", "Alert load"),
        table(["Training", "Model", "Attack recall", "False positives", "False positives / 1,000 benign"], rows),
        element("h3", "", "Recall by source label"),
        table(["Training", "Model", ...families], familyRows));
      daySections.push(group);
    }
    const thursday = data.thursday;
    const thursdayGroup = element("div", "eval-group");
    thursdayGroup.append(element("h3", "", `Thursday held out · ${thursday.test_rows.toLocaleString()} flows`),
      element("p", "", `The threshold was selected on Wednesday for at most ${thursday.validation_budget_fp_per_1000_benign} ` +
        "false alerts per 1,000 benign flows. Both models missed the 80% validation recall goal. " +
        "Thursday is a separate experimental policy; the validation alert budget did not hold on the test capture."));
    const thursdayRows = [];
    const thursdayFamilies = [];
    const labels = thursday.attack_source_labels_absent_from_training;
    for (const [name, model] of Object.entries(thursday.models)) {
      const modelLabel = name === "logistic_regression" ? "Logistic Regression" : "Gradient Boosting";
      thursdayRows.push([modelLabel, percent(model.validation.attack_recall),
        model.validation.false_positives_per_1000_benign.toFixed(1),
        model.validation.recall_floor_80pct_met ? "Yes" : "No", percent(model.test.attack_recall),
        percent(model.test.attack_precision), model.test.false_positives_per_1000_benign.toFixed(1)]);
      thursdayFamilies.push([modelLabel, ...labels.map((label) => percent(model.source_labels[label]?.recall))]);
    }
    const displayLabel = (label) => label.replaceAll("�", "").replace(/\s+/g, " ").trim();
    thursdayGroup.append(table(["Model", "Validation recall", "Validation FP / 1,000", "80% goal met",
      "Thursday recall", "Thursday precision", "Thursday FP / 1,000"], thursdayRows),
      element("h3", "", "Recall by Thursday source label"),
      table(["Model", ...labels.map(displayLabel)], thursdayFamilies));
    daySections.push(thursdayGroup);
    const limit = element("p", "muted", data.limitations.join(" "));
    replace(container, ...daySections, limit);
  } catch (error) { replace(container, element("p", "empty", error.message)); }
}
async function submitImport(form, fileInput, path, contentType) {
  const file = $(fileInput).files[0];
  if (!file) { message("Select a file first.", true); return; }
  if (file.size > 2 * 1024 * 1024) { message("File exceeds the 2 MiB local import limit.", true); return; }
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;
  const target = $("#import-result");
  target.hidden = false;
  target.textContent = "Processing local file…";
  try {
    const result = await api(path, { method: "POST", headers: { "Content-Type": contentType }, body: file });
    const summary = element("div", "import-summary");
    for (const [label, value] of [["Saved", result.saved], ["Duplicates", result.duplicates],
      ["Skipped", result.skipped], ["Failed", result.failed]]) {
      if (typeof value !== "number") continue;
      const tile = element("div", "import-stat");
      tile.append(element("strong", "", value), element("span", "", label));
      summary.append(tile);
    }
    const details = element("details", "import-details");
    details.append(element("summary", "", "Show row-level result"),
      element("pre", "", JSON.stringify(result, null, 2)));
    replace(target, element("h3", "", "Import completed"), summary, details);
    message(`Import complete: ${result.saved ?? 0} saved, ${result.failed ?? 0} failed.`);
    await refresh();
  } catch (error) { target.textContent = error.message; message(error.message, true); }
  finally { button.disabled = false; }
}

$$('[data-view]').forEach((button) => button.addEventListener("click", () => navigate(button.dataset.view)));
$$('[data-go]').forEach((button) => button.addEventListener("click", () => navigate(button.dataset.go)));
$("#refresh").addEventListener("click", refresh);
$("#status-filter").addEventListener("change", renderIncidents);
$("#incident-search").addEventListener("input", renderIncidents);
let installPrompt = null;
window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  installPrompt = event;
  $("#install-app").hidden = false;
});
$("#install-app").addEventListener("click", async () => {
  if (!installPrompt) return;
  installPrompt.prompt();
  await installPrompt.userChoice;
  installPrompt = null;
  $("#install-app").hidden = true;
});
window.addEventListener("appinstalled", () => { $("#install-app").hidden = true; });
$("#csv-form").addEventListener("submit", (event) => {
  event.preventDefault(); submitImport(event.currentTarget, "#csv-file", "/predict/batch", "text/csv");
});
$("#eve-form").addEventListener("submit", (event) => {
  event.preventDefault(); submitImport(event.currentTarget, "#eve-file", "/events/ingest", "application/x-ndjson");
});
refresh();
