/* GOKUL — Ink-on-paper client for live Qwen3-0.6B Swarm + LR-JEPA on Colab Tesla T4 */

const $ = (id) => document.getElementById(id);

const MODE_HINTS = {
  swarm: "Real Qwen3 agents on Tesla T4 talk asynchronously, divide work, and verify each other.",
  wm_solo: "Single agent samples candidate steps; LR-JEPA ranks them in latent space and verifies outcomes.",
  s3_agg: "arXiv:2611.08615 · 4 Qwen3 agents each hold a private English-written number and coordinate to sort all 4.",
  s3_maze: "arXiv:2611.08615 + 2612.35332 · Real Qwen3 agents explore rooms, claim branches, and obey LR-JEPA stop signals.",
};

const S = {
  t4: null,
  runs: [],
  ready: [],
  mode: "swarm",
  roster: ["agent_1", "agent_2", "agent_3"],
  activeRunId: null,
  activeMeta: null,
  events: [],
  cursor: 0,       // index of last visible event (0..events.length-1)
  live: true,
  playing: false,
  speeds: [0.5, 1, 2, 4],
  speedIdx: 1,
  playTimer: null,
  pollTimer: null,
  view: "story",   // story | comms | wm
  selectedEventIdx: -1,
};

function init() {
  bindSidebar();
  bindAsk();
  bindFilm();
  bindTimeline();
  bindKeyboard();
  refreshState();
  setInterval(refreshState, 6000);
}

function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (el.hidden = true), 2600);
}

// ==========================================================================
// STATE & SIDEBAR
// ==========================================================================
async function refreshState() {
  try {
    const res = await fetch("/api/state");
    const data = await res.json();
    S.t4 = data.t4;
    S.runs = data.runs || [];
    S.ready = data.ready || [];

    const where = $("where");
    if (S.t4 && S.t4.ok) {
      where.className = "ok";
      where.textContent = `${S.t4.gpu} · ${S.t4.model.split("/").pop()} · ${(S.t4.vram_used_mb / 1024).toFixed(1)} GB`;
    } else {
      where.className = "";
      where.textContent = "Tesla T4 offline · check Colab tunnel";
    }

    renderSidebarRuns();
    renderReadyTasks();
  } catch (e) {
    $("where").textContent = "Local server unreachable";
  }
}

function renderSidebarRuns() {
  const wrap = $("runs");
  wrap.innerHTML = "";
  const saved = S.runs.filter((r) => r.saved);
  const recent = S.runs.filter((r) => !r.saved);

  const addGroup = (heading, list) => {
    if (!list.length) return;
    const h = document.createElement("h3");
    h.textContent = heading;
    wrap.appendChild(h);
    list.forEach((r) => {
      const a = document.createElement("a");
      a.className = r.id === S.activeRunId ? "on" : "";
      const st = r.running ? "running…" : r.solved === true ? "solved" : r.status || "saved";
      a.innerHTML = `
        <span>${r.saved ? '<i class="pin-mark">★</i>' : ""}${esc(r.title)}</span>
        <small>${esc(r.mode)} · ${(r.agents || []).length}a · ${esc(st)}</small>
        <button class="rm" title="Delete run">×</button>
      `;
      a.onclick = (e) => {
        if (e.target.classList.contains("rm")) {
          e.stopPropagation();
          deleteRun(r.id);
          return;
        }
        openRun(r.id);
      };
      wrap.appendChild(a);
    });
  };

  addGroup("Saved", saved);
  addGroup("Runs", recent);
  if (!S.runs.length) {
    const p = document.createElement("h3");
    p.textContent = "No runs yet — start one.";
    wrap.appendChild(p);
  }
}

function bindSidebar() {
  $("btnNew").onclick = showAsk;
  $("brandHome").onclick = showAsk;
  $("btnBench").onclick = showBenchmarks;
  $("btnBackFromBench").onclick = () => (S.activeRunId ? showFilm() : showAsk());

  document.querySelectorAll("#papers button").forEach((b) => {
    b.onclick = () => {
      document.documentElement.dataset.paper = b.dataset.p;
      localStorage.gokul_paper = b.dataset.p;
      drawReel();
    };
  });
}

function showAsk() {
  stopPolling();
  stopPlay();
  S.activeRunId = null;
  $("ask").hidden = false;
  $("film").hidden = true;
  $("bench").hidden = true;
  $("mind").hidden = true;
  $("time").hidden = true;
  renderSidebarRuns();
  $("taskInput").focus();
}

function showFilm() {
  $("ask").hidden = true;
  $("bench").hidden = true;
  $("film").hidden = false;
  $("mind").hidden = false;
  $("time").hidden = false;
}

// ==========================================================================
// ASK / NEW WORK SCREEN
// ==========================================================================
function bindAsk() {
  const ta = $("taskInput");
  ta.addEventListener("input", () => {
    ta.style.height = "auto";
    ta.style.height = ta.scrollHeight + "px";
  });

  document.querySelectorAll("#modes button").forEach((btn) => {
    btn.onclick = () => {
      S.mode = btn.dataset.m;
      document.querySelectorAll("#modes button").forEach((b) => b.setAttribute("aria-checked", b === btn ? "true" : "false"));
      $("modeHint").textContent = MODE_HINTS[S.mode] || "";
      if (S.mode === "wm_solo") S.roster = ["agent_1"];
      else if (S.mode === "s3_agg") S.roster = ["agent_1", "agent_2", "agent_3", "agent_4"];
      else if (S.mode === "s3_maze") S.roster = ["agent_1", "agent_2", "agent_3"];
      else if (S.roster.length < 2) S.roster = ["agent_1", "agent_2", "agent_3"];
      renderRoster();
    };
  });

  renderRoster();

  $("askForm").onsubmit = async (e) => {
    e.preventDefault();
    $("askErr").textContent = "";
    let task = $("taskInput").value.trim();
    if (!task) {
      if (S.mode === "s3_agg") task = "Reproduce s³ Information Aggregation (arXiv:2611.08615) on Tesla T4.";
      else if (S.mode === "s3_maze") task = "Explore branching room tree cooperatively with LR-JEPA stop signals.";
      else {
        $("askErr").textContent = "Write a task for the agents first.";
        return;
      }
    }
    await startRun({
      mode: S.mode,
      task,
      agents: S.roster,
      thinking: $("optThink").checked,
      wm: $("optWm").checked,
      comm: $("optComm").checked,
    });
  };
}

function renderRoster() {
  const wrap = $("roster");
  wrap.innerHTML = "";
  S.roster.forEach((nm, i) => {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `
      <b>${esc(nm)}</b>
      <span class="mdl">Qwen3-0.6B · Tesla T4</span>
      <span class="role">${S.mode === "wm_solo" ? "LR-JEPA guided" : "emergent peer (s³)"}</span>
      ${S.roster.length > 1 ? `<button type="button" data-i="${i}">Remove</button>` : ""}
    `;
    const rm = row.querySelector("button");
    if (rm) {
      rm.onclick = () => {
        S.roster.splice(i, 1);
        renderRoster();
      };
    }
    wrap.appendChild(row);
  });

  if (S.mode !== "wm_solo" && S.roster.length < 6) {
    const add = document.createElement("button");
    add.type = "button";
    add.className = "add";
    add.textContent = "+ Add agent";
    add.onclick = () => {
      S.roster.push(`agent_${S.roster.length + 1}`);
      renderRoster();
    };
    wrap.appendChild(add);
  }
}

function renderReadyTasks() {
  const wrap = $("readyList");
  if (!wrap || wrap.dataset.loaded === "1" && S.ready.length) return;
  if (!S.ready.length) return;
  wrap.dataset.loaded = "1";
  wrap.innerHTML = "";
  S.ready.forEach((t) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.innerHTML = `<b>${esc(t.title)}</b><span>${esc(t.desc)}</span>`;
    btn.onclick = () => {
      startRun({
        mode: t.mode,
        title: t.title,
        task: t.task,
        agents: t.agents,
        thinking: true,
        wm: true,
        comm: true,
      });
    };
    wrap.appendChild(btn);
  });
}

async function startRun(payload) {
  try {
    const res = await fetch("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      $("askErr").textContent = data.error || "Failed to start run.";
      return;
    }
    $("taskInput").value = "";
    await refreshState();
    openRun(data.id);
  } catch (e) {
    $("askErr").textContent = "Server error starting run.";
  }
}

// ==========================================================================
// OPEN RUN, POLL LIVE EVENTS & RENDER FILM
// ==========================================================================
async function openRun(runId) {
  stopPolling();
  stopPlay();
  S.activeRunId = runId;
  S.events = [];
  S.cursor = 0;
  S.live = true;
  S.selectedEventIdx = -1;
  $("btnLive").classList.add("on");
  showFilm();
  renderSidebarRuns();
  await pollEvents();
  startPolling();
}

function startPolling() {
  stopPolling();
  S.pollTimer = setInterval(pollEvents, 1100);
}
function stopPolling() {
  if (S.pollTimer) {
    clearInterval(S.pollTimer);
    S.pollTimer = null;
  }
}

async function pollEvents() {
  if (!S.activeRunId) return;
  try {
    const res = await fetch(`/api/runs/${encodeURIComponent(S.activeRunId)}/events?after=${S.events.length}`);
    if (!res.ok) return;
    const data = await res.json();
    S.activeMeta = data.meta;
    const gotNew = data.events && data.events.length > 0;
    if (gotNew) {
      S.events.push(...data.events);
      if (S.live) S.cursor = S.events.length - 1;
    }
    updateFilmHeader();
    if (gotNew || S.events.length === 0) {
      renderFilmBody();
      drawReel();
    }
    if (!S.activeMeta.running) {
      $("btnStop").disabled = true;
    } else {
      $("btnStop").disabled = false;
    }
  } catch (e) {}
}

function updateFilmHeader() {
  if (!S.activeMeta) return;
  $("filmTitle").textContent = S.activeMeta.title;
  const saveBtn = $("btnSave");
  saveBtn.textContent = S.activeMeta.saved ? "Saved ★" : "Save";
  saveBtn.classList.toggle("saved", !!S.activeMeta.saved);

  // Update recipient dropdown in #say
  const sel = $("sayTarget");
  const agents = S.activeMeta.agents || ["agent_1"];
  const curVal = sel.value || "all";
  if (sel.dataset.rid !== S.activeMeta.id) {
    sel.dataset.rid = S.activeMeta.id;
    sel.innerHTML = `<option value="all">to all</option>` + agents.map((a) => `<option value="${esc(a)}">to ${esc(a)}</option>`).join("");
    sel.value = curVal;
  }

  $("stepCount").textContent = S.events.length ? `${S.cursor + 1} / ${S.events.length}` : "0 / 0";
}

function renderFilmBody() {
  const visible = S.events.slice(0, S.cursor + 1);
  if (S.view === "story") {
    $("cols").hidden = false;
    $("sheet").hidden = true;
    renderAgentColumns(visible);
  } else {
    $("cols").hidden = true;
    $("sheet").hidden = false;
    renderSheet(visible);
  }
  // Auto-inspect latest WM or Turn event if none explicitly clicked
  if (S.selectedEventIdx < 0 || S.selectedEventIdx > S.cursor) {
    for (let i = visible.length - 1; i >= 0; i--) {
      if (visible[i].kind === "wm" || visible[i].kind === "turn") {
        inspectEvent(visible[i]);
        break;
      }
    }
  }
}

function renderAgentColumns(visible) {
  const cols = $("cols");
  const agents = (S.activeMeta && S.activeMeta.agents) || ["agent_1"];

  // Rebuild columns cleanly
  cols.innerHTML = "";
  const colScrolls = {};
  agents.forEach((nm) => {
    const col = document.createElement("div");
    col.className = "col";
    const agTurns = visible.filter((e) => e.kind === "turn" && e.agent === nm);
    const lastTurn = agTurns[agTurns.length - 1];
    const stText = lastTurn
      ? (lastTurn.correct ? "solved" : `${lastTurn.tok_per_s || 0} tok/s`)
      : (S.activeMeta && S.activeMeta.running ? "waiting…" : "idle");

    col.innerHTML = `<header><b>${esc(nm)}</b><span class="st">${esc(stText)}</span></header><div class="scroll"></div>`;
    cols.appendChild(col);
    colScrolls[nm] = col.querySelector(".scroll");
  });

  visible.forEach((ev, idx) => {
    const targets = [];
    if (ev.kind === "user") {
      if (ev.to === "all") targets.push(...agents);
      else if (colScrolls[ev.to]) targets.push(ev.to);
    } else if (ev.kind === "system") {
      targets.push(agents[0]);
    } else if (ev.kind === "message") {
      if (colScrolls[ev.from]) targets.push(ev.from);
    } else if (ev.agent && colScrolls[ev.agent]) {
      targets.push(ev.agent);
    }

    targets.forEach((nm) => {
      const sc = colScrolls[nm];
      if (!sc) return;

      if (ev.kind === "user") {
        sc.appendChild(makeRow("you", "you", esc(ev.text), idx, ev));
      } else if (ev.kind === "system") {
        const cls = ev.ok ? "sys ok" : "sys";
        sc.appendChild(makeRow(cls, "system", esc(ev.text), idx, ev));
      } else if (ev.kind === "wm") {
        const top = ev.ranked && ev.ranked[0] ? `\n→ ${ev.ranked[0].text}` : "";
        sc.appendChild(makeRow("wm", `wm · ${ev.signal || ""}`, esc((ev.whisper || "") + top), idx, ev));
      } else if (ev.kind === "read") {
        sc.appendChild(makeRow("reads", `reads (${ev.count})`, esc(ev.text), idx, ev));
      } else if (ev.kind === "message") {
        sc.appendChild(makeRow("sends", `to ${ev.to}`, esc(ev.text), idx, ev));
      } else if (ev.kind === "turn") {
        if (ev.think) {
          sc.appendChild(makeTokenRow("thinks", "thinks", ev.think, ev.tokens, idx, ev));
        }
        const replyBody = ev.action ? `${ev.action}\n${ev.reply || ""}` : (ev.reply || "");
        const row = makeTokenRow("says", "says", replyBody, ev.tokens, idx, ev);
        const meta = document.createElement("div");
        meta.className = "meta-line";
        const parts = [`r${ev.round || 1}`, `${ev.tok_per_s || 0} tok/s`];
        if (ev.verif_l1) parts.push(`WM verif L1 ${ev.verif_l1}`);
        if (ev.submitted) parts.push(`submitted ${JSON.stringify(ev.submitted)} ${ev.correct ? "✓" : "✗"}`);
        meta.textContent = parts.join(" · ");
        row.appendChild(meta);
        sc.appendChild(row);
      }
    });
  });

  if (S.live) {
    Object.values(colScrolls).forEach((sc) => (sc.scrollTop = sc.scrollHeight));
  }
}

function makeRow(cls, label, htmlBody, evIdx, ev) {
  const d = document.createElement("div");
  d.className = `b ${cls}` + (evIdx === S.selectedEventIdx ? " selected" : "");
  d.innerHTML = `<div class="v">${esc(label)}</div><div class="t">${htmlBody}</div>`;
  d.onclick = () => {
    S.selectedEventIdx = evIdx;
    inspectEvent(ev);
    document.querySelectorAll(".b.selected").forEach((el) => el.classList.remove("selected"));
    d.classList.add("selected");
  };
  return d;
}

function makeTokenRow(cls, label, fallbackText, tokens, evIdx, ev) {
  const d = document.createElement("div");
  d.className = `b ${cls}` + (evIdx === S.selectedEventIdx ? " selected" : "");
  const v = document.createElement("div");
  v.className = "v";
  v.textContent = label;
  const t = document.createElement("div");
  t.className = "t";

  // Render per-token surprise shading when tokens match this segment
  if (tokens && tokens.length && cls === "says") {
    // Filter out <think>...</think> tokens so `says` only renders spoken tokens
    let inThink = false;
    let renderedAny = false;
    tokens.forEach((tk) => {
      if (tk.t.includes("<think>")) { inThink = true; return; }
      if (tk.t.includes("</think>")) { inThink = false; return; }
      if (inThink) return;
      renderedAny = true;
      const sp = document.createElement("span");
      sp.className = `tok ${surpriseClass(tk.s)}`;
      sp.textContent = tk.t;
      sp.onclick = (e) => {
        e.stopPropagation();
        S.selectedEventIdx = evIdx;
        document.querySelectorAll(".tok.cur").forEach((x) => x.classList.remove("cur"));
        sp.classList.add("cur");
        inspectEvent(ev, tk);
      };
      t.appendChild(sp);
    });
    if (!renderedAny) t.textContent = fallbackText;
  } else {
    t.textContent = fallbackText;
  }

  d.appendChild(v);
  d.appendChild(t);
  d.onclick = () => {
    S.selectedEventIdx = evIdx;
    inspectEvent(ev);
  };
  return d;
}

function surpriseClass(s) {
  if (s < 0.25) return "s0";
  if (s < 0.8) return "s1";
  if (s < 1.8) return "s2";
  if (s < 3.2) return "s3";
  return "s4";
}

function renderSheet(visible) {
  const sh = $("sheet");
  sh.innerHTML = "";
  const t0 = S.events[0]?.ts || 0;
  if (S.view === "timeline") {
    if (!visible.length) {
      sh.innerHTML = `<p class="mind-prose">No events yet.</p>`;
      return;
    }
    visible.forEach((ev, i) => {
      const dt = Math.max(0, (ev.ts || t0) - t0).toFixed(1) + "s";
      const row = document.createElement("div");
      row.className = "sheet-row";
      const who = ev.kind === "message" ? `${ev.from} → ${ev.to}`
                : ev.kind === "wm" ? `LR-JEPA → ${ev.agent}`
                : ev.kind === "user" ? `you → ${ev.to}`
                : ev.agent || "system";
      const body = ev.kind === "wm" ? `[${ev.signal}] ${ev.whisper}` : (ev.text || ev.reply || "");
      row.innerHTML = `<span class="mono">#${i + 1} · ${dt}</span><span class="mono accent">${esc(who)}</span><div class="t">${esc(body)}</div>`;
      row.onclick = () => { S.selectedEventIdx = i; inspectEvent(ev); };
      sh.appendChild(row);
    });
    return;
  }
  const items = S.view === "comms"
    ? visible.filter((e) => e.kind === "message" || e.kind === "read" || e.kind === "user")
    : visible.filter((e) => e.kind === "wm" || (e.kind === "turn" && e.verif_l1));

  if (!items.length) {
    sh.innerHTML = `<p class="mind-prose">No ${S.view} events yet at step ${S.cursor + 1}.</p>`;
    return;
  }
  items.forEach((ev) => {
    const row = document.createElement("div");
    row.className = "sheet-row";
    if (S.view === "comms") {
      const who = ev.kind === "user" ? `you → ${ev.to}` : ev.kind === "message" ? `${ev.from} → ${ev.to}` : `${ev.agent} reads`;
      row.innerHTML = `<span class="mono">#${ev.idx + 1} · r${ev.round || 0}</span><span class="mono accent">${esc(who)}</span><div class="t">${esc(ev.text || "")}</div>`;
    } else {
      const tag = ev.kind === "wm" ? `${ev.agent} · ${ev.signal}` : `${ev.agent} · verify`;
      const txt = ev.kind === "wm" ? ev.whisper : `Predicted vs actual latent L1 error = ${ev.verif_l1}`;
      row.innerHTML = `<span class="mono">#${ev.idx + 1}</span><span class="mono accent">${esc(tag)}</span><div class="t">${esc(txt)}</div>`;
    }
    row.onclick = () => inspectEvent(ev);
    sh.appendChild(row);
  });
}

// ==========================================================================
// RIGHT INSPECTOR (#mind): LR-JEPA SUBCONSCIOUS + TOKEN ALTERNATIVES
// ==========================================================================
function inspectEvent(ev, tok = null) {
  if (!ev) return;

  // Find associated WM event (if user clicked a turn, look immediately before it for that agent's WM event)
  let wmEv = ev.kind === "wm" ? ev : null;
  if (!wmEv && ev.agent) {
    for (let i = Math.min(ev.idx ?? S.cursor, S.events.length - 1); i >= 0; i--) {
      if (S.events[i].kind === "wm" && S.events[i].agent === ev.agent) {
        wmEv = S.events[i];
        break;
      }
    }
  }

  if (wmEv) {
    $("wmSig").textContent = wmEv.signal || "";
    $("wmWhisper").textContent = wmEv.whisper || "";
    const ranked = wmEv.ranked || [];
    const maxScore = Math.max(0.1, ...ranked.map((r) => Math.abs(r.score)));
    $("wmCands").innerHTML = ranked.map((r, i) => {
      const pct = Math.max(12, Math.min(100, Math.round((1 - (r.score - ranked[0].score) / (maxScore + 1.2)) * 100)));
      return `
        <div class="alt-row ${i === 0 ? "top" : ""}">
          <div class="txt">${i === 0 ? "→ " : ""}${esc(r.text)}</div>
          <div class="alt-bar-track"><div class="alt-bar-fill" style="width:${pct}%"></div></div>
          <div class="alt-num">E ${r.energy}</div>
        </div>
      `;
    }).join("");
  }

  // Token alternatives ("What it could have said")
  const altsBox = $("tokAlts");
  if (tok && tok.a && tok.a.length) {
    altsBox.innerHTML = tok.a.map(([word, prob], i) => `
      <div class="tok-alt ${i > 0 ? "no" : ""}">
        <span class="w">${esc(word)}</span>
        <i style="width:${Math.max(4, Math.round(prob * 100))}%"></i>
        <span>${Math.round(prob * 100)}%</span>
      </div>
    `).join("");
  } else if (ev.kind === "turn" && ev.tokens) {
    // Show highest-surprise decision token from this turn automatically!
    const decision = [...ev.tokens].filter((t) => t.a).sort((a, b) => b.s - a.s)[0];
    if (decision) {
      altsBox.innerHTML = `<p class="mind-meta" style="margin-bottom:6px;">Highest-surprise decision: “${esc(decision.t.trim())}” (${decision.s} nats)</p>` +
        decision.a.map(([word, prob], i) => `
          <div class="tok-alt ${i > 0 ? "no" : ""}">
            <span class="w">${esc(word)}</span>
            <i style="width:${Math.max(4, Math.round(prob * 100))}%"></i>
            <span>${Math.round(prob * 100)}%</span>
          </div>
        `).join("");
    } else {
      altsBox.innerHTML = `<p class="mind-meta">Click any dark word in a reply to inspect alternatives.</p>`;
    }
  }

  // Verification & telemetry
  const lines = [];
  if (ev.agent) lines.push(`agent: ${ev.agent}`);
  if (ev.tok_per_s) lines.push(`speed: ${ev.tok_per_s} tok/s (${ev.elapsed_s}s)`);
  if (ev.verif_l1 !== undefined && ev.verif_l1 > 0) lines.push(`WM verif L1: ${ev.verif_l1}`);
  if (wmEv && wmEv.ranked && wmEv.ranked[0]) lines.push(`goal dist ratio: ${wmEv.ranked[0].dist_ratio}×`);
  $("wmVerif").innerHTML = lines.join("<br/>") || "—";
}

// ==========================================================================
// FILM ACTIONS (TALK, SAVE, EXPORT, DELETE, ZEN)
// ==========================================================================
function bindFilm() {
  document.querySelectorAll("#views button").forEach((b) => {
    b.onclick = () => {
      S.view = b.dataset.v;
      document.querySelectorAll("#views button").forEach((x) => x.setAttribute("aria-selected", x === b ? "true" : "false"));
      renderFilmBody();
    };
  });

  $("btnSave").onclick = async () => {
    if (!S.activeRunId) return;
    const res = await fetch(`/api/runs/${encodeURIComponent(S.activeRunId)}/save`, { method: "POST", body: "{}" });
    const d = await res.json();
    if (S.activeMeta) S.activeMeta.saved = d.saved;
    updateFilmHeader();
    refreshState();
    toast(d.saved ? "Saved in sidebar." : "Removed from Saved.");
  };

  $("btnExport").onclick = () => {
    if (!S.activeRunId) return;
    window.location.href = `/api/runs/${encodeURIComponent(S.activeRunId)}/export`;
  };

  $("btnZen").onclick = toggleZen;
  $("zenExit").onclick = toggleZen;

  $("say").onsubmit = async (e) => {
    e.preventDefault();
    const txt = $("sayText").value.trim();
    if (!txt || !S.activeRunId) return;
    const to = $("sayTarget").value || "all";
    $("sayText").value = "";
    const res = await fetch(`/api/runs/${encodeURIComponent(S.activeRunId)}/say`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: txt, to }),
    });
    const d = await res.json();
    if (!res.ok) {
      toast(d.error || "Could not send.");
      return;
    }
    S.live = true;
    $("btnLive").classList.add("on");
    await pollEvents();
  };
}

async function deleteRun(rid) {
  await fetch(`/api/runs/${encodeURIComponent(rid)}/delete`, { method: "POST", body: "{}" });
  if (S.activeRunId === rid) showAsk();
  refreshState();
}

function toggleZen() {
  const on = document.body.classList.toggle("zen");
  $("zenExit").hidden = !on;
  setTimeout(drawReel, 50);
}

// ==========================================================================
// TIMELINE REEL & REPLAY
// ==========================================================================
function bindTimeline() {
  $("btnPlay").onclick = togglePlay;
  $("btnBack5").onclick = () => {
    stopPlay(); S.live = false; $("btnLive").classList.remove("on");
    S.cursor = Math.max(0, S.cursor - 5); updateFilmHeader(); renderFilmBody(); drawReel();
  };
  $("btnFwd5").onclick = () => {
    stopPlay(); S.live = false; $("btnLive").classList.remove("on");
    S.cursor = Math.min(Math.max(0, S.events.length - 1), S.cursor + 5); updateFilmHeader(); renderFilmBody(); drawReel();
  };
  $("btnSpeed").onclick = () => {
    S.speedIdx = (S.speedIdx + 1) % S.speeds.length;
    $("btnSpeed").textContent = `${S.speeds[S.speedIdx]}x`;
  };
  $("btnLive").onclick = () => {
    stopPlay();
    S.live = true;
    $("btnLive").classList.add("on");
    S.cursor = Math.max(0, S.events.length - 1);
    updateFilmHeader();
    renderFilmBody();
    drawReel();
  };
  $("btnStop").onclick = async () => {
    if (!S.activeRunId) return;
    await fetch(`/api/runs/${encodeURIComponent(S.activeRunId)}/stop`, { method: "POST", body: "{}" });
    toast("Stopping run…");
  };

  const reel = $("reel");
  const scrub = (clientX) => {
    if (!S.events.length) return;
    const rect = reel.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    stopPlay();
    S.live = false;
    $("btnLive").classList.remove("on");
    S.cursor = Math.round(frac * (S.events.length - 1));
    updateFilmHeader();
    renderFilmBody();
    drawReel();
  };
  let dragging = false;
  reel.onpointerdown = (e) => { dragging = true; reel.setPointerCapture(e.pointerId); scrub(e.clientX); };
  reel.onpointermove = (e) => { if (dragging) scrub(e.clientX); };
  reel.onpointerup = () => (dragging = false);
  window.addEventListener("resize", drawReel);
}

function togglePlay() {
  if (S.playing) {
    stopPlay();
  } else {
    if (!S.events.length) return;
    if (S.cursor >= S.events.length - 1) S.cursor = 0;
    S.live = false;
    $("btnLive").classList.remove("on");
    S.playing = true;
    $("btnPlay").textContent = "Pause";
    stepPlay();
  }
}

function stopPlay() {
  S.playing = false;
  $("btnPlay").textContent = "Play";
  clearTimeout(S.playTimer);
}

function stepPlay() {
  if (!S.playing) return;
  const ms = Math.max(180, 950 / S.speeds[S.speedIdx]);
  S.playTimer = setTimeout(() => {
    if (!S.playing) return;
    if (S.cursor < S.events.length - 1) {
      S.cursor += 1;
      updateFilmHeader();
      renderFilmBody();
      drawReel();
      stepPlay();
    } else {
      stopPlay();
    }
  }, ms);
}

function drawReel() {
  const c = $("reelCanvas");
  if (!c || $("time").hidden) return;
  const rect = c.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(100, rect.width), H = 24;
  c.width = Math.floor(W * dpr);
  c.height = Math.floor(H * dpr);
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const cs = getComputedStyle(document.documentElement);
  const ink = cs.getPropertyValue("--ink").trim();
  const accent = cs.getPropertyValue("--accent").trim();
  const muted = cs.getPropertyValue("--i30").trim();

  // Baseline hairline
  ctx.strokeStyle = muted;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, H - 4);
  ctx.lineTo(W, H - 4);
  ctx.stroke();

  const n = S.events.length;
  if (!n) return;

  S.events.forEach((ev, i) => {
    const x = n === 1 ? W / 2 : (i / (n - 1)) * (W - 8) + 4;
    const h = ev.kind === "message" ? 14 : ev.kind === "wm" ? 11 : ev.kind === "turn" ? 17 : 8;
    ctx.strokeStyle = i <= S.cursor ? (ev.kind === "wm" || ev.kind === "message" ? accent : ink) : muted;
    ctx.lineWidth = i === S.cursor ? 2.2 : 1.2;
    ctx.beginPath();
    ctx.moveTo(x, H - 4);
    ctx.lineTo(x, H - 4 - h);
    ctx.stroke();
  });
}

// ==========================================================================
// PAPER BENCHMARKS SCREEN (REAL T4 METRICS)
// ==========================================================================
async function showBenchmarks() {
  stopPlay();
  $("ask").hidden = true;
  $("film").hidden = true;
  $("mind").hidden = true;
  $("time").hidden = true;
  $("bench").hidden = false;

  const res = await fetch("/api/benchmarks");
  const data = await res.json();
  const m1 = data.metrics.exp1_lr_jepa_metrics;
  const m2 = data.metrics.exp2_s3_swarm_metrics;
  const m3 = data.metrics.exp3_s3_qwen3_metrics;

  let html = "";
  if (m3) {
    const b4 = m3.base_qwen3.N4, b6 = m3.base_qwen3.N6_zeroshot;
    const s4 = m3.s3_trained_qwen3.N4, s6 = m3.s3_trained_qwen3.N6_zeroshot;
    html += `
      <div class="bench-sec">
        <h3>Real Qwen/Qwen3-0.6B s³ LoRA Team-Relative GRPO (arXiv:2611.08615) · Saved on Hugging Face</h3>
        <table class="bench-table">
          <thead><tr><th>Model (Tesla T4)</th><th>N=4 Success</th><th>N=6 Zero-Shot</th><th>Mean Msgs/Team</th><th>1-Broadcast Rate</th></tr></thead>
          <tbody>
            <tr><td>Base Qwen3-0.6B (Before s³ RL)</td><td>${Math.round(b4.success_rate * 100)}%</td><td>${Math.round(b6.success_rate * 100)}%</td><td>${b4.mean_msgs_per_team}</td><td>${Math.round(b4.one_broadcast_each_rate * 100)}%</td></tr>
            <tr class="hi"><td>s³ Qwen3-0.6B LoRA (After GRPO)</td><td>${Math.round(s4.success_rate * 100)}%</td><td>${Math.round(s6.success_rate * 100)}%</td><td>${s4.mean_msgs_per_team}</td><td>${Math.round(s4.one_broadcast_each_rate * 100)}%</td></tr>
          </tbody>
        </table>
        <p class="bench-note">Checkpoints, metrics, and replay traces backed up to <a href="https://huggingface.co/datasets/AnshVivek/gokul-sanctuary" target="_blank" style="color:var(--accent);">huggingface.co/datasets/AnshVivek/gokul-sanctuary</a>.</p>
      </div>
    `;
  }
  if (m1) {
    const ood = m1.fsa_eval.ood_8_12;
    const cs = m1.continuation_selection;
    html += `
      <div class="bench-sec">
        <h3>LR-JEPA (arXiv:2612.35332) — FSA Out-of-Distribution Generalization &amp; Continuation Selection</h3>
        <table class="bench-table">
          <thead><tr><th>Model (Trained on Tesla T4)</th><th>OOD Overshoot (↓)</th><th>True-Successor Latent ẑ (↑)</th><th>Notes</th></tr></thead>
          <tbody>
            <tr class="hi"><td>LR-JEPA TD Energy (d=2)</td><td>${ood.lr_jepa_td_d2.mean_overshoot}×</td><td>${Math.round(ood.lr_jepa_td_d2.true_successor_closest * 100)}%</td><td>Best OOD efficiency</td></tr>
            <tr><td>LR-JEPA TD Energy (d=1)</td><td>${ood.lr_jepa_td_d1.mean_overshoot}×</td><td>${Math.round(ood.lr_jepa_td_d1.true_successor_closest * 100)}%</td><td>Peak 1-step latent accuracy</td></tr>
            <tr><td>LR-JEPA Goal-Distance Only</td><td>${ood.lr_jepa_goal_dist.mean_overshoot}×</td><td>${Math.round(ood.lr_jepa_goal_dist.true_successor_closest * 100)}%</td><td>No energy head</td></tr>
            <tr><td>LR-JEPA No-SIGReg (Ablation)</td><td>${ood.lr_jepa_no_sigreg.mean_overshoot}×</td><td>${Math.round(ood.lr_jepa_no_sigreg.true_successor_closest * 100)}%</td><td>Representation degrades</td></tr>
            <tr><td>Baseline Autoregressive LM</td><td>${ood.baseline_lm.mean_overshoot}×</td><td>—</td><td>ID 53% → OOD collapse</td></tr>
          </tbody>
        </table>
        <p class="bench-note">16-Candidate Continuation Selection: LR-JEPA Top-1 = <strong>${Math.round(cs.lr_jepa_top1 * 100)}%</strong> (7.2× random, latent distance ratio <strong>${cs.lr_jepa_dist_ratio}×</strong>).</p>
      </div>
    `;
  }
  if (m2) {
    const sc = m2.scaling_eval;
    const eq = m2.exit_door_equity_n4;
    const rows = [
      ["Gokul Hybrid (s³ + LR-JEPA WM)", sc.gokul_hybrid, eq.gokul_hybrid, true],
      ["s³ Cooperative Swarm", sc.s3_cooperative, eq.s3_cooperative, false],
      ["s³ Individual Reward", sc.s3_individual, eq.s3_individual, false],
      ["Solo (Best-of-N)", sc.solo_best_of_n, eq.solo_best_of_n, false],
    ];
    html += `
      <div class="bench-sec">
        <h3>s³ Swarms (arXiv:2611.08615) — Zero-Shot Scaling (Trained N=4, Evaluated N=1..8)</h3>
        <table class="bench-table">
          <thead><tr><th>Condition</th><th>N=2</th><th>N=4 (Trained)</th><th>N=6</th><th>N=8 (Zero-Shot)</th><th>Door-3 Equity</th></tr></thead>
          <tbody>
            ${rows.map(([nm, s, e, hi]) => `
              <tr class="${hi ? "hi" : ""}">
                <td>${nm}</td>
                <td>${Math.round(s["2"].success * 100)}% (${Math.round(s["2"].overlap * 100)}% ov)</td>
                <td>${Math.round(s["4"].success * 100)}% (${Math.round(s["4"].overlap * 100)}% ov)</td>
                <td>${Math.round(s["6"].success * 100)}% (${Math.round(s["6"].overlap * 100)}% ov)</td>
                <td>${Math.round(s["8"].success * 100)}% (${Math.round(s["8"].overlap * 100)}% ov)</td>
                <td>${Math.round(e.door_3 * 100)}%</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
        <p class="bench-note">Reproduces Fig. 5 &amp; Fig. 6c: Solo Best-of-N piles into Door 1 (0% on Door 3, 87% overlap at N=8); Gokul Hybrid doubles N=4 success (50% vs 25%) and scales zero-shot to 58.3% at N=8 while cutting room overlap in half.</p>
      </div>
    `;
  }
  $("benchBody").innerHTML = html || `<p class="mind-prose">No benchmark metrics synced yet.</p>`;
}

function bindKeyboard() {
  window.addEventListener("keydown", (e) => {
    if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
    if (e.code === "Space" && !$("film").hidden) { e.preventDefault(); togglePlay(); }
    else if (e.key === "ArrowRight" && !$("film").hidden) {
      e.preventDefault(); stopPlay(); S.live = false; $("btnLive").classList.remove("on");
      S.cursor = Math.min(S.events.length - 1, S.cursor + 1); updateFilmHeader(); renderFilmBody(); drawReel();
    } else if (e.key === "ArrowLeft" && !$("film").hidden) {
      e.preventDefault(); stopPlay(); S.live = false; $("btnLive").classList.remove("on");
      S.cursor = Math.max(0, S.cursor - 1); updateFilmHeader(); renderFilmBody(); drawReel();
    } else if (e.key.toLowerCase() === "z" && !$("film").hidden) {
      toggleZen();
    }
  });
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

document.addEventListener("DOMContentLoaded", init);
