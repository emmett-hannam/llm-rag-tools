const API_BASE = "http://127.0.0.1:8000";

function el(id) {
  return document.getElementById(id);
}

function setIngestStatus(text) {
  const s = el("ingestStatus");
  if (s) s.textContent = text || "";
}

function setAskButtonBusy(isBusy) {
  const form = el("askForm");
  const input = el("queryInput");
  const sendBtn = form?.querySelector('button[type="submit"]');
  const ingestBtn = el("ingestBtn");

  if (sendBtn) sendBtn.disabled = isBusy;
  if (ingestBtn) ingestBtn.disabled = isBusy;
  if (input) input.disabled = isBusy;

  if (sendBtn) sendBtn.textContent = isBusy ? "Generating…" : "Send";
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function renderAnswer(answer) {
  const a = el("answerOut");
  if (!a) return;
  a.textContent = answer || "";
}

function renderJson(obj) {
  const j = el("jsonOut");
  if (!j) return;
  j.textContent = obj ? JSON.stringify(obj, null, 2) : "";
}

function renderSources(sources) {
  const container = el("sourcesOut");
  if (!container) return;

  if (!sources || sources.length === 0) {
    container.innerHTML = "<div class='muted'>No sources</div>";
    return;
  }

  container.innerHTML = sources
    .map((s) => {
      const score =
        typeof s.score === "number" ? s.score.toFixed(3) : String(s.score ?? "");
      return `
        <div class="source">
          <div class="source-head">
            <div class="source-name">${escapeHtml(s.source || "unknown")}</div>
            <div class="source-score">score ${escapeHtml(score)}</div>
          </div>
          <pre class="source-snippet">${escapeHtml(s.snippet || "")}</pre>
        </div>
      `;
    })
    .join("\n");
}

async function ingest() {
  setIngestStatus("Ingesting…");
  try {
    const r = await fetch(`${API_BASE}/api/ingest`, { method: "POST" });
    const data = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(data));
    setIngestStatus(`Indexed ${data.indexed_chunks} chunks.`);
  } catch (e) {
    setIngestStatus(`Ingest failed: ${e.message}`);
  }
}

async function ask(query) {
  setAskButtonBusy(true);
  renderAnswer("");
  renderSources([]);
  renderJson(null);

  try {
    const r = await fetch(`${API_BASE}/api/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });

    const data = await r.json();
    renderJson(data);

    if (!r.ok) {
      const detail = data?.detail;
      const msg =
        detail?.message ||
        (typeof data === "string" ? data : JSON.stringify(data));
      renderAnswer(`Error: ${msg}`);
      return;
    }

    renderAnswer(data.answer);
    renderSources(data.sources);
  } catch (e) {
    renderAnswer(`Request failed: ${e.message}`);
  } finally {
    setAskButtonBusy(false);
  }
}

async function askStream(query) {
  setAskButtonBusy(true);
  renderAnswer("");
  renderSources([]);
  renderJson(null);

  try {
    const r = await fetch(`${API_BASE}/api/ask/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });

    if (!r.ok) {
      const txt = await r.text();
      renderAnswer(`Error: ${txt}`);
      return;
    }

    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let answer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.trim()) continue;
        const msg = JSON.parse(line);

        if (msg.type === "meta") {
          renderSources(msg.sources || []);
          renderJson(msg); // shows initial meta
        } else if (msg.type === "token") {
          answer += msg.text;
          renderAnswer(answer);
        } else if (msg.type === "error") {
          renderAnswer(`Error: ${msg.message}`);
        } else if (msg.type === "done") {
          // Optionally render final JSON snapshot
        }
      }
    }
  } catch (e) {
    renderAnswer(`Request failed: ${e.message}`);
  } finally {
    setAskButtonBusy(false);
  }
}


function wireUI() {
  el("ingestBtn")?.addEventListener("click", ingest);

  el("askForm")?.addEventListener("submit", (ev) => {
    ev.preventDefault(); // IMPORTANT: prevents browser GET navigation
    const q = (el("queryInput")?.value || "").trim();
    if (!q) return;
    askStream(q);
  });
}

document.addEventListener("DOMContentLoaded", wireUI);
