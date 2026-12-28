/* GOKUL MOBILE APK — Sequential Multi-Agent & World Model Time-Travel Replay Engine */

const $ = (id) => document.getElementById(id);

const PAPERS = ["night", "white", "sepia"];

const M = {
  runs: [],           // normalized sequential runs
  metrics: {},        // T4 paper benchmark metrics
  activeIdx: 0,
  step: 0,            // current time step cursor (0..events.length-1)
  filter: "all",      // all | comms | wm | turn
  agentFilter: null,  // null or agent name
  playing: false,
  speeds: [0.5, 1, 2, 4],
  speedIdx: 1,
  timer: null,
  hfRepo: localStorage.gokul_hf_repo || "AnshVivek/gokul-sanctuary",
  t4Url: localStorage.gokul_t4_url || (window.GOKUL_DEFAULT_T4 || ""),
};

function init() {
  $("inpHfRepo").value = M.hfRepo;
  $("inpT4Url").value = M.t4Url;
  updatePaperLabel();
  bindEvents();
  loadBundledData();
  checkT4Health();
}

function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (el.hidden = true), 2600);
}

// ==========================================================================
// DATA NORMALIZATION (Unifies Qwen3 NDJSON, s^3 Swarm, Maze WM, FSA into ONE
// exact sequential timeline with timestamp, who->whom, action, thought & WM!)
// ==========================================================================
function loadBundledData() {
  const B = window.GOKUL_BUNDLED || { runs: [], metrics: {} };
  M.runs = (B.runs || []).map(normalizeRun).filter((r) => r.events.length > 0);
  M.metrics = B.metrics || {};
  renderRunsList();
  renderPapers();
  if (M.runs.length) {
    selectRun(0);
  }
}

function normalizeRun(raw) {
  // Already normalized?
  if (raw.events && Array.isArray(raw.events) && raw.normalized) return raw;

  const events = [];
  const agentsSet = new Set(raw.agents || []);

  if (raw.timeline && Array.isArray(raw.timeline)) {
    // Exp 3 Qwen3-0.6B s^3 LoRA format
    raw.timeline.forEach((ev, idx) => {
      const who = ev.from || ev.agent || "system";
      if (who && who !== "system") agentsSet.add(who);
      events.push({
        step: idx + 1,
        time: fmtSec(ev.elapsed_s ?? idx * 1.4),
        kind: ev.kind,
        from: ev.from || ev.agent || "system",
        to: ev.to || (ev.kind === "read" ? ev.agent : ""),
        tag: ev.kind === "message" ? "MSG" : ev.kind === "read" ? `READ (${ev.count || 1})` : (ev.wm_signal || ev.kind),
        body: ev.text || ev.reply || "",
        think: ev.think || "",
        wmSignal: ev.wm_signal || "",
        wmWhisper: ev.wm_whisper || "",
        ranked: ev.ranked || [],
        verifL1: ev.verif_l1 || 0,
        ok: !!ev.correct || !!ev.ok,
        snapshot: ev.agents_snapshot || null,
        meta: ev.submitted ? `submitted ${JSON.stringify(ev.submitted)} ${ev.correct ? "✓" : "✗"}` : (ev.tokens_used ? `${ev.tokens_used} tokens · r${ev.round || 1}` : ""),
      });
    });
  } else if (raw.ndjson_events && Array.isArray(raw.ndjson_events)) {
    // Live Gokul NDJSON format (Qwen3-0.6B live runs!)
    const t0 = raw.ndjson_events[0]?.ts || 0;
    raw.ndjson_events.forEach((ev, idx) => {
      const dt = Math.max(0, (ev.ts || t0) - t0);
      const who = ev.from || ev.agent || (ev.kind === "user" ? "you" : "system");
      if (who && !["you", "system"].includes(who)) agentsSet.add(who);
      events.push({
        step: idx + 1,
        time: fmtSec(dt),
        kind: ev.kind,
        from: who,
        to: ev.to || (ev.kind === "wm" ? ev.agent : ""),
        tag: ev.kind === "wm" ? `WM · ${ev.signal || ""}` : ev.kind === "message" ? "MSG" : ev.kind === "read" ? `READ (${ev.count || 1})` : ev.kind,
        body: ev.kind === "wm" ? ev.whisper : (ev.text || ev.reply || ""),
        think: ev.think || "",
        wmSignal: ev.signal || "",
        wmWhisper: ev.kind === "wm" ? ev.whisper : "",
        ranked: ev.ranked || [],
        verifL1: ev.verif_l1 || 0,
        ok: !!ev.correct || !!ev.ok,
        meta: [ev.round ? `r${ev.round}` : "", ev.tok_per_s ? `${ev.tok_per_s} tok/s` : "", ev.verif_l1 ? `WM L1 ${ev.verif_l1}` : ""].filter(Boolean).join(" · "),
      });
    });
  } else if (raw.env_type === "s3_swarm_tree" && raw.frames) {
    // Exp 2 s^3 Swarm Tree + Gokul Hybrid format
    raw.frames.forEach((fr, idx) => {
      agentsSet.add(fr.actor);
      const isMsg = !!fr.message;
      events.push({
        step: idx + 1,
        time: fmtSec(idx * 0.45),
        kind: isMsg ? "message" : "turn",
        from: fr.actor,
        to: isMsg ? fr.message.to : fr.room_name,
        tag: isMsg ? fr.message.kind : (fr.wm_signal || "MOVE"),
        body: isMsg ? `${fr.action}\n${fr.message.text}` : `${fr.action} — ${fr.thought}`,
        wmSignal: fr.wm_signal || "",
        wmWhisper: fr.wm_voice || "",
        verifL1: fr.wm_verif_l1 || 0,
        ok: !!fr.solved,
        snapshot: (fr.agents_state || []).map((a) => ({ name: a.name, room: a.room, sent: a.msgs_sent, unread: a.unread })),
        meta: `unique ${fr.unique_rooms} · overlap ${Math.round((fr.overlap || 0) * 100)}%` + (fr.wm_energy ? ` · E=${fr.wm_energy}` : ""),
      });
    });
  } else if (raw.env_type === "maze_subconscious" && raw.steps) {
    // Exp 1 Maze-JEPA Subconscious format
    agentsSet.add("explorer_1");
    raw.steps.forEach((st, idx) => {
      events.push({
        step: idx + 1,
        time: fmtSec(idx * 0.5),
        kind: "wm",
        from: "LR-JEPA → explorer_1",
        to: `${JSON.stringify(st.next_pos)}`,
        tag: st.signal || "PROCEED",
        body: `${st.wm_voice}\nExecuted: Move ${st.action} ${JSON.stringify(st.pos)} → ${JSON.stringify(st.next_pos)}`,
        think: st.agent_thought || "",
        wmSignal: st.signal || "",
        wmWhisper: st.wm_voice || "",
        ranked: (st.candidates || []).filter((c) => !c.is_wall).map((c) => ({
          text: `${c.dir} [${c.signal}]: ${c.whisper}`, energy: c.energy_1, score: c.total_cost,
        })).sort((a, b) => a.score - b.score),
        verifL1: st.verif_l1 || 0,
        ok: st.true_dist === 0,
        meta: `PredE=${st.wm_energy} · TrueDist=${st.true_dist} · Curiosity=+${st.curiosity} · Verif L1=${st.verif_l1}`,
      });
    });
  }

  return {
    id: raw.id || raw.label || `run_${Math.random().toString(36).slice(2, 7)}`,
    title: raw.title || raw.label || "Gokul Run",
    subtitle: raw.subtitle || `${agentsSet.size || 1} agents · ${events.length} steps` + (raw.solved ? " · solved" : ""),
    solved: raw.solved,
    agents: Array.from(agentsSet),
    events,
    normalized: true,
  };
}

function fmtSec(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = (s % 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${rem}`;
}

// ==========================================================================
// TIMELINE RENDERING & TIME-TRAVEL CONTROLS
// ==========================================================================
function selectRun(idx) {
  stopPlay();
  M.activeIdx = idx;
  M.step = 0;
  M.agentFilter = null;
  const run = M.runs[idx];
  if (!run) return;

  $("runTitle").textContent = run.title;
  $("runBadge").textContent = run.solved === true ? "SOLVED" : `${run.events.length} steps`;
  $("scrubber").max = Math.max(0, run.events.length - 1);
  $("scrubber").value = 0;

  renderReelTicks(run);
  renderRunsList();
  renderStep(true);
  switchTab("timeline");
}

function renderReelTicks(run) {
  const wrap = $("reelTicks");
  wrap.innerHTML = "";
  const n = run.events.length;
  if (n <= 1) return;
  run.events.forEach((ev, i) => {
    const pct = (i / (n - 1)) * 100;
    const t = document.createElement("span");
    const cls = ev.ok ? "ok" : ev.kind === "message" ? "msg" : ev.kind === "wm" ? "wm" : "";
    t.className = `tick ${cls}`;
    t.style.left = `${pct}%`;
    wrap.appendChild(t);
  });
}

function renderStep(scrollActive = false) {
  const run = M.runs[M.activeIdx];
  if (!run || !run.events.length) return;
  const n = run.events.length;
  M.step = Math.max(0, Math.min(n - 1, M.step));
  const cur = run.events[M.step];

  $("scrubber").value = M.step;
  $("stepReadout").textContent = `${M.step + 1} / ${n}`;
  $("timeCur").textContent = cur.time;

  renderSnapshotStrip(run, cur);
  renderFeed(run, scrollActive);
}

function renderSnapshotStrip(run, cur) {
  const strip = $("snapshotStrip");
  strip.innerHTML = "";

  // Compute each agent's latest status AT time step M.step!
  const stats = {};
  run.agents.forEach((a) => (stats[a] = { lastAct: "ready", msgs: 0, wm: "—" }));
  for (let i = 0; i <= M.step; i++) {
    const e = run.events[i];
    const who = e.from;
    if (stats[who]) {
      if (e.kind === "message") { stats[who].msgs += 1; stats[who].lastAct = `→ ${e.to}`; }
      else if (e.kind === "read") stats[who].lastAct = "read inbox";
      else if (e.kind === "turn") stats[who].lastAct = e.ok ? "solved ✓" : (e.tag || "acted");
      if (e.wmSignal) stats[who].wm = e.wmSignal;
    }
    if (e.kind === "wm" && stats[e.to]) {
      stats[e.to].wm = e.wmSignal || "WM";
    }
  }

  // Merge exact snapshot room/unread counts if present
  if (cur.snapshot) {
    cur.snapshot.forEach((s) => {
      if (!stats[s.name]) stats[s.name] = { lastAct: "", msgs: 0, wm: "—" };
      if (s.room) stats[s.name].lastAct = s.room;
      if (s.sent !== undefined) stats[s.name].msgs = s.sent;
      if (s.unread !== undefined) stats[s.name].unread = s.unread;
    });
  }

  Object.entries(stats).forEach(([nm, st]) => {
    const btn = document.createElement("button");
    const isAct = cur.from === nm || cur.to === nm;
    const isFilt = M.agentFilter === nm;
    btn.className = "ag-chip" + (isAct ? " active" : "") + (isFilt ? " filter-on" : "");
    btn.innerHTML = `<b>${esc(nm)}</b><small>${esc(st.lastAct)} · m:${st.msgs} · ${esc(st.wm)}</small>`;
    btn.onclick = () => {
      M.agentFilter = M.agentFilter === nm ? null : nm;
      renderStep(false);
    };
    strip.appendChild(btn);
  });
}

function renderFeed(run, scrollActive) {
  const feed = $("feed");
  feed.innerHTML = "";

  // Show sequential events up to M.step + a faint preview of the next 2 future steps (so user can see & tap ahead!)
  const maxShow = Math.min(run.events.length - 1, M.step + 2);
  let activeEl = null;

  for (let i = 0; i <= maxShow; i++) {
    const ev = run.events[i];
    if (M.filter === "comms" && !["message", "read", "user"].includes(ev.kind)) continue;
    if (M.filter === "wm" && ev.kind !== "wm" && !ev.wmWhisper) continue;
    if (M.filter === "turn" && ev.kind !== "turn") continue;
    if (M.agentFilter && ev.from !== M.agentFilter && ev.to !== M.agentFilter) continue;

    const card = document.createElement("div");
    const isCur = i === M.step;
    const isFuture = i > M.step;
    card.className = `ev-card kind-${ev.kind}` + (isCur ? " current" : "") + (isFuture ? " future" : "");

    const dirLabel = ev.to && ev.kind === "message" ? `${ev.from} → ${ev.to}` : ev.to && ev.kind === "wm" ? `LR-JEPA → ${ev.to}` : ev.from;
    const tagCls = ev.ok ? "ok" : (ev.tag || "").includes("STOP") || (ev.tag || "").includes("VETO") ? "warn" : (ev.kind === "message" || ev.kind === "wm") ? "gold" : "";

    let candsHtml = "";
    if (ev.ranked && ev.ranked.length) {
      candsHtml = `<div class="ev-cands">` + ev.ranked.slice(0, 4).map((r, ri) => {
        const w = Math.max(15, 100 - ri * 24);
        return `<div class="cand-line ${ri === 0 ? "top" : ""}">${ri === 0 ? "→ " : ""}${esc(r.text)} (E=${r.energy})<div class="cand-bar"><i style="width:${w}%"></i></div></div>`;
      }).join("") + `</div>`;
    }

    const wmNote = (ev.kind !== "wm" && ev.wmWhisper)
      ? `<div class="ev-think">WM [${esc(ev.wmSignal || "LR-JEPA")}]: ${esc(ev.wmWhisper)}</div>`
      : "";

    card.innerHTML = `
      <div class="ev-head">
        <span class="ev-step">#${ev.step}</span>
        <span class="ev-time">${esc(ev.time)}</span>
        <span class="ev-who ${ev.kind === "message" ? "gold" : ""}">${esc(dirLabel)}</span>
        <span class="ev-tag ${tagCls}">${esc(ev.tag || ev.kind)}</span>
      </div>
      <div class="ev-body ${ev.kind === "wm" ? "italic" : ev.kind === "message" || ev.kind === "read" ? "mono" : ""}">${esc(ev.body)}</div>
      ${ev.think ? `<div class="ev-think">thinks: ${esc(ev.think)}</div>` : ""}
      ${wmNote}
      ${candsHtml}
      ${ev.meta ? `<div class="ev-meta">${esc(ev.meta)}</div>` : ""}
    `;
    card.onclick = () => {
      stopPlay();
      M.step = i;
      renderStep(false);
    };
    feed.appendChild(card);
    if (isCur) activeEl = card;
  }

  if (scrollActive && activeEl) {
    activeEl.scrollIntoView({ block: "center", behavior: "smooth" });
  }
}

// ==========================================================================
// PLAYBACK & JUMP-AHEAD
// ==========================================================================
function togglePlay() {
  if (M.playing) {
    stopPlay();
  } else {
    const run = M.runs[M.activeIdx];
    if (!run) return;
    if (M.step >= run.events.length - 1) M.step = 0;
    M.playing = true;
    $("btnPlay").textContent = "Pause";
    tickPlay();
  }
}

function stopPlay() {
  M.playing = false;
  $("btnPlay").textContent = "Play";
  clearTimeout(M.timer);
}

function tickPlay() {
  if (!M.playing) return;
  const run = M.runs[M.activeIdx];
  if (!run) return stopPlay();
  const ms = Math.max(220, 1100 / M.speeds[M.speedIdx]);
  M.timer = setTimeout(() => {
    if (!M.playing) return;
    if (M.step < run.events.length - 1) {
      M.step += 1;
      renderStep(true);
      tickPlay();
    } else {
      stopPlay();
    }
  }, ms);
}

function jumpNextOf(kinds) {
  const run = M.runs[M.activeIdx];
  if (!run) return;
  for (let i = M.step + 1; i < run.events.length; i++) {
    if (kinds.includes(run.events[i].kind) || (kinds.includes("wm") && run.events[i].wmWhisper)) {
      stopPlay();
      M.step = i;
      renderStep(true);
      return;
    }
  }
  toast("No further matching event ahead.");
}

// ==========================================================================
// RUNS LIST, LIVE T4 DISPATCH & HUGGING FACE SYNC
// ==========================================================================
function renderRunsList() {
  const wrap = $("runsList");
  $("runsCount").textContent = `${M.runs.length} runs`;
  wrap.innerHTML = "";
  M.runs.forEach((r, i) => {
    const btn = document.createElement("button");
    btn.className = "run-item" + (i === M.activeIdx ? " active" : "");
    btn.innerHTML = `<b>${esc(r.title)}</b><small>${esc(r.subtitle)}</small>`;
    btn.onclick = () => selectRun(i);
    wrap.appendChild(btn);
  });
}

async function checkT4Health() {
  const dot = $("t4Dot");
  if (!M.t4Url) {
    dot.textContent = "T4 URL not set (offline mode)";
    return;
  }
  try {
    const r = await fetch(`${M.t4Url.replace(/\/$/, "")}/health`);
    const d = await r.json();
    dot.textContent = d.ok ? `${d.gpu} · ${d.model.split("/").pop()} online` : "T4 offline";
  } catch (e) {
    dot.textContent = "offline (bundled + HF available)";
  }
}

async function dispatchLiveTask() {
  const task = $("liveTask").value.trim();
  const mode = $("liveMode").value;
  if (!M.t4Url) {
    toast("Set your Colab T4 URL in Papers → Settings first.");
    return;
  }
  const st = $("dispatchStatus");
  st.textContent = "Running on Colab Tesla T4…";
  try {
    const base = M.t4Url.replace(/\/$/, "");
    if (mode === "s3_agg") {
      const res = await fetch(`${base}/repro_s3_agg`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ n_agents: 4, seed: Math.floor(Math.random() * 90000) + 1, max_rounds: 3 }),
      });
      const d = await res.json();
      const norm = normalizeRun({
        id: "live_" + Date.now(),
        title: `Live s³ Aggregation (${d.solved ? "SOLVED" : "Run"})`,
        solved: d.solved,
        ndjson_events: (d.events || []).map((e, i) => ({ ...e, ts: i * 1.5 })),
      });
      M.runs.unshift(norm);
      renderRunsList();
      selectRun(0);
      st.textContent = "Done! Loaded live T4 replay.";
    } else {
      if (!task) { st.textContent = "Write a task first."; return; }
      const r1 = await fetch(`${base}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: [
            { role: "system", content: "You are agent_1 in Gokul. Give a crisp, verified answer and a MESSAGE(agent_2): summarizing your key finding." },
            { role: "user", content: task },
          ],
          thinking: true, max_new_tokens: 320, temperature: 0.65,
        }),
      }).then((r) => r.json());

      const r2 = await fetch(`${base}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: [
            { role: "system", content: "You are agent_2 in Gokul. Verify agent_1's response, critique any error, and state the final verified conclusion." },
            { role: "user", content: `Task: ${task}\n\n[From agent_1]: ${r1.reply || r1.raw}` },
          ],
          thinking: true, max_new_tokens: 320, temperature: 0.6,
        }),
      }).then((r) => r.json());

      const norm = normalizeRun({
        id: "live_" + Date.now(),
        title: task.slice(0, 46),
        ndjson_events: [
          { ts: 0, kind: "user", to: "all", text: task },
          { ts: 3, kind: "turn", agent: "agent_1", round: 1, think: r1.think, reply: r1.reply || r1.raw, tok_per_s: r1.tok_per_s },
          { ts: 3.1, kind: "message", from: "agent_1", to: "agent_2", round: 1, text: (r1.reply || r1.raw).slice(0, 260) },
          { ts: 7, kind: "turn", agent: "agent_2", round: 1, think: r2.think, reply: r2.reply || r2.raw, tok_per_s: r2.tok_per_s },
        ],
      });
      M.runs.unshift(norm);
      $("liveTask").value = "";
      renderRunsList();
      selectRun(0);
      st.textContent = "Done! Loaded live T4 conversation.";
    }
  } catch (e) {
    st.textContent = "Could not reach T4 URL: " + e.message;
  }
}

async function syncFromHuggingFace() {
  const repo = M.hfRepo.trim();
  if (!repo) return;
  toast(`Syncing ${repo}…`);
  const base = `https://huggingface.co/datasets/${repo}/resolve/main`;
  const files = [
    ["metrics/exp3_s3_qwen3_metrics.json", "m", "exp3_s3_qwen3_metrics"],
    ["traces/trace_qwen3_s3_n4.json", "t", "s³ Qwen3-0.6B LoRA (N=4 · HF)"],
    ["traces/trace_qwen3_s3_n6.json", "t", "s³ Qwen3-0.6B LoRA (Zero-Shot N=6 · HF)"],
    ["traces/trace_qwen3_base_n4.json", "t", "Base Qwen3-0.6B (Before RL · HF)"],
  ];
  let synced = 0;
  for (const [path, kind, key] of files) {
    try {
      const r = await fetch(`${base}/${path}`);
      if (!r.ok) continue;
      const data = await r.json();
      if (kind === "m") {
        M.metrics[key] = data;
      } else {
        const norm = normalizeRun({ ...data, id: "hf_" + path, title: key });
        const ex = M.runs.findIndex((x) => x.id === norm.id);
        if (ex >= 0) M.runs[ex] = norm;
        else M.runs.unshift(norm);
      }
      synced += 1;
    } catch (e) {}
  }
  renderRunsList();
  renderPapers();
  toast(synced ? `Synced ${synced} item(s) from Hugging Face.` : "HF sync ready once repo finishes uploading.");
}

// ==========================================================================
// PAPERS BENCHMARK TABLES
// ==========================================================================
function renderPapers() {
  const wrap = $("papersContent");
  let html = "";

  const m3 = M.metrics.exp3_s3_qwen3_metrics;
  if (m3) {
    const b4 = m3.base_qwen3.N4, b6 = m3.base_qwen3.N6_zeroshot;
    const s4 = m3.s3_trained_qwen3.N4, s6 = m3.s3_trained_qwen3.N6_zeroshot;
    html += `
      <section class="sec-block">
        <div class="sec-head"><h2>s³ Qwen3-0.6B LoRA GRPO (arXiv:2611.08615)</h2><span class="mono-sm">Tesla T4</span></div>
        <table class="p-table">
          <thead><tr><th>Model</th><th>N=4 Succ</th><th>N=6 Zero-Shot</th><th>1-Bcast</th></tr></thead>
          <tbody>
            <tr><td>Base Qwen3-0.6B</td><td>${Math.round(b4.success_rate * 100)}%</td><td>${Math.round(b6.success_rate * 100)}%</td><td>${Math.round(b4.one_broadcast_each_rate * 100)}%</td></tr>
            <tr class="hi"><td>s³ Qwen3-0.6B LoRA</td><td>${Math.round(s4.success_rate * 100)}%</td><td>${Math.round(s6.success_rate * 100)}%</td><td>${Math.round(s4.one_broadcast_each_rate * 100)}%</td></tr>
          </tbody>
        </table>
      </section>
    `;
  }

  const m2 = M.metrics.exp2_s3_swarm_metrics;
  if (m2) {
    const sc = m2.scaling_eval;
    html += `
      <section class="sec-block">
        <div class="sec-head"><h2>Gokul Hybrid (s³ + LR-JEPA WM) Scaling</h2><span class="mono-sm">N=4 → 8</span></div>
        <table class="p-table">
          <thead><tr><th>Condition</th><th>N=4</th><th>N=8</th><th>Door-3</th></tr></thead>
          <tbody>
            <tr class="hi"><td>Gokul Hybrid WM+s³</td><td>${Math.round(sc.gokul_hybrid["4"].success * 100)}%</td><td>${Math.round(sc.gokul_hybrid["8"].success * 100)}%</td><td>${Math.round(m2.exit_door_equity_n4.gokul_hybrid.door_3 * 100)}%</td></tr>
            <tr><td>s³ Cooperative</td><td>${Math.round(sc.s3_cooperative["4"].success * 100)}%</td><td>${Math.round(sc.s3_cooperative["8"].success * 100)}%</td><td>${Math.round(m2.exit_door_equity_n4.s3_cooperative.door_3 * 100)}%</td></tr>
            <tr><td>Solo Best-of-N</td><td>${Math.round(sc.solo_best_of_n["4"].success * 100)}%</td><td>${Math.round(sc.solo_best_of_n["8"].success * 100)}%</td><td>${Math.round(m2.exit_door_equity_n4.solo_best_of_n.door_3 * 100)}%</td></tr>
          </tbody>
        </table>
      </section>
    `;
  }

  const m1 = M.metrics.exp1_lr_jepa_metrics;
  if (m1) {
    const ood = m1.fsa_eval.ood_8_12;
    const cs = m1.continuation_selection;
    html += `
      <section class="sec-block">
        <div class="sec-head"><h2>LR-JEPA World Model (arXiv:2612.35332)</h2><span class="mono-sm">OOD + Rank</span></div>
        <table class="p-table">
          <thead><tr><th>Model</th><th>OOD Ov ↓</th><th>Latent ẑ ↑</th></tr></thead>
          <tbody>
            <tr class="hi"><td>LR-JEPA TD (d=2)</td><td>${ood.lr_jepa_td_d2.mean_overshoot}×</td><td>${Math.round(ood.lr_jepa_td_d2.true_successor_closest * 100)}%</td></tr>
            <tr><td>LR-JEPA No-SIGReg</td><td>${ood.lr_jepa_no_sigreg.mean_overshoot}×</td><td>${Math.round(ood.lr_jepa_no_sigreg.true_successor_closest * 100)}%</td></tr>
            <tr><td>Baseline LM</td><td>${ood.baseline_lm.mean_overshoot}×</td><td>—</td></tr>
          </tbody>
        </table>
        <p class="mono-sm" style="margin-top:6px;">16-Candidate Continuation Selection: LR-JEPA Top-1 = ${Math.round(cs.lr_jepa_top1 * 100)}% (dist ratio ${cs.lr_jepa_dist_ratio}×)</p>
      </section>
    `;
  }

  wrap.innerHTML = html || `<p class="mono-sm">Tap Sync HF to load metrics.</p>`;
}

// ==========================================================================
// BINDINGS
// ==========================================================================
function switchTab(name) {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  document.querySelectorAll(".screen").forEach((s) => s.classList.toggle("active", s.id === `scr-${name}`));
  $("hdrSub").textContent = name === "timeline" ? "Sequential Replay" : name === "runs" ? "Saved & Live Runs" : "Papers & HF";
}

function updatePaperLabel() {
  const cur = document.documentElement.dataset.paper || "night";
  $("btnPaper").textContent = cur[0].toUpperCase() + cur.slice(1);
}

function bindEvents() {
  document.querySelectorAll(".tab").forEach((b) => (b.onclick = () => switchTab(b.dataset.tab)));

  $("btnPaper").onclick = () => {
    const cur = document.documentElement.dataset.paper || "night";
    const nxt = PAPERS[(PAPERS.indexOf(cur) + 1) % PAPERS.length];
    document.documentElement.dataset.paper = nxt;
    localStorage.gokul_m_paper = nxt;
    updatePaperLabel();
  };

  document.querySelectorAll(".f-pill[data-f]").forEach((b) => {
    b.onclick = () => {
      M.filter = b.dataset.f;
      document.querySelectorAll(".f-pill[data-f]").forEach((x) => x.classList.toggle("on", x === b));
      renderStep(false);
    };
  });

  $("btnJumpMsg").onclick = () => jumpNextOf(["message"]);
  $("btnJumpWm").onclick = () => jumpNextOf(["wm"]);

  $("btnPlay").onclick = togglePlay;
  $("btnPrev").onclick = () => { stopPlay(); M.step = Math.max(0, M.step - 1); renderStep(true); };
  $("btnNext").onclick = () => { stopPlay(); const n = M.runs[M.activeIdx]?.events.length || 1; M.step = Math.min(n - 1, M.step + 1); renderStep(true); };
  $("btnBack5").onclick = () => { stopPlay(); M.step = Math.max(0, M.step - 5); renderStep(true); };
  $("btnFwd5").onclick = () => { stopPlay(); const n = M.runs[M.activeIdx]?.events.length || 1; M.step = Math.min(n - 1, M.step + 5); renderStep(true); };
  $("btnEnd").onclick = () => { stopPlay(); const n = M.runs[M.activeIdx]?.events.length || 1; M.step = n - 1; renderStep(true); };
  $("btnSpeed").onclick = () => {
    M.speedIdx = (M.speedIdx + 1) % M.speeds.length;
    $("btnSpeed").textContent = `${M.speeds[M.speedIdx]}×`;
  };
  $("scrubber").oninput = (e) => { stopPlay(); M.step = Number(e.target.value); renderStep(true); };

  $("btnSyncHf").onclick = syncFromHuggingFace;
  $("btnPullHfNow").onclick = syncFromHuggingFace;
  $("btnDispatch").onclick = dispatchLiveTask;
  $("btnSaveCfg").onclick = () => {
    M.hfRepo = $("inpHfRepo").value.trim();
    M.t4Url = $("inpT4Url").value.trim();
    localStorage.gokul_hf_repo = M.hfRepo;
    localStorage.gokul_t4_url = M.t4Url;
    $("cfgStatus").textContent = "Saved.";
    checkT4Health();
    toast("Settings saved.");
  };
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

document.addEventListener("DOMContentLoaded", init);
