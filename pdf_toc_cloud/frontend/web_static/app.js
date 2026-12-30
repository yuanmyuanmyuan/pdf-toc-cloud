(() => {
  "use strict";

  const STAGE_LABELS = {
    triage: "本地预检",
    route_probe: "自动探针",
    simple_probe: "偏移采样",
    complex_skeleton: "多区间骨架",
    grid_locate: "目录定位",
    render_slice: "长图切片",
    render_pages: "渲染目录页",
    s1_extract: "切片并发提取",
    pre_normalize: "本地规整",
    page_tree: "整页目录提取",
    apply_toc: "写入书签",
    clean_attachments: "清理附件",
    total: "总计",
  };

  const STATUS_META = {
    pending: { text: "等待中", cls: "pill-neutral" },
    running: { text: "处理中", cls: "pill-running" },
    processed: { text: "已完成", cls: "pill-ok" },
    preprocessed: { text: "已预处理", cls: "pill-ok" },
    skipped: { text: "跳过", cls: "pill-skip" },
    failed: { text: "失败", cls: "pill-fail" },
  };

  const state = {
    inputMode: "pdf",
    snapshot: null,
    selectedBookId: null,
    selectedDetail: null,
    logOpen: false,
    logClearedCount: 0,
    hasNativeDialog: true,
    eventSource: null,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.add("hidden"), 2800);
  }

  function formatClock(seconds) {
    const s = Math.max(0, Math.floor(Number(seconds) || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    const pad = (n) => String(n).padStart(2, "0");
    return h > 0 ? `${pad(h)}:${pad(m)}:${pad(rem)}` : `${pad(m)}:${pad(rem)}`;
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `请求失败 (${resp.status})`);
    }
    return data;
  }

  // ------------------------------------------------------------------
  // Config drawer
  // ------------------------------------------------------------------

  function applyConfigToUI(cfgBundle) {
    const cfg = cfgBundle.config || {};
    $("model-badge").textContent = `模型: ${cfg.model || "--"}`;
    $("opt-retain").checked = cfg.retain_intermediates !== false;

    $("cfg-api-base").value = cfg.api_base || "";
    $("cfg-api-key").value = cfg.api_key || "";
    $("cfg-model").value = cfg.model || "";
    $("cfg-concurrency").value = cfg.global_concurrency || 32;
    $("cfg-timeout").value = cfg.llm_timeout_sec || 900;

    const sel = $("cfg-preset-select");
    sel.innerHTML = "";
    const presets = cfgBundle.presets || [];
    if (!presets.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "（暂无已保存预设）";
      sel.appendChild(opt);
    } else {
      presets.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.name;
        opt.textContent = p.name;
        sel.appendChild(opt);
      });
    }
  }

  function collectConfigForm() {
    return {
      api_base: $("cfg-api-base").value.trim(),
      api_key: $("cfg-api-key").value.trim(),
      model: $("cfg-model").value.trim(),
      global_concurrency: Number($("cfg-concurrency").value) || 32,
      llm_timeout_sec: Number($("cfg-timeout").value) || 900,
      pipeline_mode: $("opt-pipeline-mode").value,
      retain_intermediates: $("opt-retain").checked,
    };
  }

  function toggleDrawer(open) {
    $("drawer-backdrop").classList.toggle("hidden", !open);
    $("config-drawer").classList.toggle("hidden", !open);
  }

  // ------------------------------------------------------------------
  // Snapshot rendering
  // ------------------------------------------------------------------

  function renderSnapshot(snap) {
    if (!snap) return;
    state.snapshot = snap;

    const running = Boolean(snap.running);
    const pill = $("run-status-pill");
    pill.textContent = running ? (snap.mode === "preprocess" ? "预处理中..." : "处理中...") : "就绪";
    pill.className = `pill ${running ? "pill-running" : "pill-idle"}`;

    $("btn-start").disabled = running;
    $("btn-preprocess").disabled = running;
    $("btn-stop").disabled = !running;
    const retryBtn = $("btn-retry-complex");
    if (retryBtn) {
      retryBtn.disabled = running || state.selectedBookId === null;
    }

    const stats = snap.stats || { total: 0, processed: 0, skipped: 0, failed: 0 };
    $("kpi-total").textContent = stats.total;
    $("kpi-done").textContent = stats.processed;
    $("kpi-skip").textContent = stats.skipped;
    $("kpi-fail").textContent = stats.failed;

    const completed = stats.processed + stats.skipped + stats.failed;
    const pct = stats.total > 0 ? Math.min(100, Math.round((completed / stats.total) * 100)) : 0;
    $("progress-fill").style.width = `${pct}%`;
    $("elapsed-clock").textContent = formatClock(snap.elapsed);

    const books = snap.books || [];
    const history = snap.history || [];
    $("current-count").textContent = String(books.length);
    $("history-count").textContent = String(history.length);
    $("btn-clear-history").classList.toggle("hidden", !history.length);

    renderBooksTable($("books-tbody"), books, false);
    renderBooksTable($("history-tbody"), history, true);
    renderLogs(snap.logs || []);

    if (state.selectedBookId !== null) {
      const selBook =
        books.find((b) => b.id === state.selectedBookId) ||
        history.find((b) => b.id === state.selectedBookId);
      if (selBook && (selBook.status === "processed" || selBook.status === "skipped" || selBook.status === "failed")) {
        if (!state.selectedDetail || state.selectedDetail.book.status !== selBook.status) {
          loadBookDetail(state.selectedBookId);
        }
      }
    }
  }

  function renderBooksTable(tbody, books, isHistory = false) {
    tbody.innerHTML = "";
    if (!books.length) {
      const tr = document.createElement("tr");
      tr.className = "empty-row";
      const td = document.createElement("td");
      td.colSpan = 5;
      td.textContent = isHistory ? "暂无已留存的处理记录" : "选择 PDF 或目录后点击「开始处理」";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    const frag = document.createDocumentFragment();
    books.forEach((b, index) => {
      const tr = document.createElement("tr");
      if (b.id === state.selectedBookId) tr.classList.add("selected");
      tr.addEventListener("click", () => {
        state.selectedBookId = b.id;
        if (state.snapshot) {
          renderBooksTable($("books-tbody"), state.snapshot.books || [], false);
          renderBooksTable($("history-tbody"), state.snapshot.history || [], true);
        }
        loadBookDetail(b.id);
      });

      const tdIdx = document.createElement("td");
      tdIdx.className = "mono muted";
      tdIdx.textContent = isHistory && b.finished_at ? b.finished_at : String(index + 1);

      const tdName = document.createElement("td");
      tdName.className = "book-name-cell";
      tdName.textContent = b.name;
      if (b.error) {
        const errSpan = document.createElement("span");
        errSpan.className = "book-err-sub";
        errSpan.textContent = b.error;
        tdName.appendChild(errSpan);
      }

      const tdStatus = document.createElement("td");
      const meta = STATUS_META[b.status] || { text: b.status, cls: "pill-neutral" };
      const stPill = document.createElement("span");
      stPill.className = `pill ${meta.cls}`;
      if (b.status === "running" && b.stage && STAGE_LABELS[b.stage]) {
        stPill.textContent = STAGE_LABELS[b.stage];
      } else {
        stPill.textContent = meta.text;
      }
      tdStatus.appendChild(stPill);

      const tdToc = document.createElement("td");
      tdToc.className = "col-num mono";
      tdToc.textContent = b.toc_count ? String(b.toc_count) : "-";

      const tdTime = document.createElement("td");
      tdTime.className = "col-time mono";
      tdTime.textContent = b.elapsed ? `${b.elapsed.toFixed(1)}s` : "-";

      tr.append(tdIdx, tdName, tdStatus, tdToc, tdTime);
      frag.appendChild(tr);
    });
    tbody.appendChild(frag);
  }

  function renderLogs(logs) {
    const visible = logs.slice(state.logClearedCount);
    $("log-count").textContent = String(visible.length);
    const out = $("log-output");
    out.textContent = visible.join("\n");
    if ($("opt-autoscroll").checked && state.logOpen) {
      out.scrollTop = out.scrollHeight;
    }
  }

  // ------------------------------------------------------------------
  // Book Inspector (Read-only)
  // ------------------------------------------------------------------

  async function loadBookDetail(bookId) {
    try {
      const detail = await apiJson(`/api/books/${bookId}`);
      state.selectedDetail = detail;
      renderBookDetail(detail);
    } catch (err) {
      showToast(err.message);
    }
  }

  function renderBookDetail(detail) {
    const book = detail.book || {};
    $("inspector-title").textContent = book.name || "书籍详情";
    $("inspector-empty").classList.add("hidden");
    $("inspector-body").classList.remove("hidden");

    const retryBtn = $("btn-retry-complex");
    const pdfBtn = $("btn-open-book-pdf");
    const workBtn = $("btn-open-book-work");
    const pdfPath = detail.open_pdf_path || book.output || "";
    const workPath = detail.open_work_dir || "";
    const running = Boolean(state.snapshot && state.snapshot.running);
    if (retryBtn) {
      retryBtn.disabled = running || !book.id || !book.source;
      retryBtn.dataset.bookId = String(book.id || "");
    }
    pdfBtn.disabled = !pdfPath;
    workBtn.disabled = !workPath;
    pdfBtn.dataset.path = pdfPath;
    workBtn.dataset.path = workPath;

    // Meta chips
    const metaEl = $("inspector-meta");
    metaEl.innerHTML = "";
    const chips = [];
    if (detail.route === "simple") chips.push("路线: 简单线");
    else if (detail.route === "complex") chips.push("路线: 复杂线");
    if (detail.route_reason) chips.push(detail.route_reason);
    if (detail.toc_source === "source") chips.push("来源: 原书自带目录");
    if (detail.total_pages) chips.push(`总页数: ${detail.total_pages}`);
    if (detail.offset !== null && detail.offset !== undefined) chips.push(`偏移: ${detail.offset}`);
    if (detail.toc_ranges && detail.toc_ranges.length) {
      const rng = detail.toc_ranges.map((r) => `${r[0]}-${r[1]}`).join(", ");
      chips.push(`目录页: ${rng}`);
    }
    chips.forEach((text) => {
      const span = document.createElement("span");
      span.className = "meta-chip mono";
      span.textContent = text;
      metaEl.appendChild(span);
    });

    // Missing-page & unresolved alerts
    const alertsEl = $("inspector-alerts");
    alertsEl.innerHTML = "";
    const alertLines = [];
    const missingGaps = detail.missing_gaps || [];
    missingGaps.forEach((g) => {
      const pr = g.printed_range;
      const cnt = g.count || 0;
      if (Array.isArray(pr) && pr.length >= 2) {
        alertLines.push(`⚠ 检测到原书疑似缺页：印刷第 ${pr[0]}–${pr[1]} 页（共 ${cnt} 页）`);
      }
    });
    const unresolved = detail.unresolved || [];
    if (unresolved.length) {
      const preview = unresolved
        .slice(0, 3)
        .map((u) => `${u[1]} (p.${u[2]})`)
        .join("、");
      const more = unresolved.length > 3 ? ` 等共 ${unresolved.length} 条` : "";
      alertLines.push(`⚠ 未映射目录（已跳过 ${unresolved.length} 条）：${preview}${more}`);
    }
    const failedPages = detail.failed_pages || [];
    if (failedPages.length) {
      alertLines.push(`⚠ 目录识别失败物理页（可能漏条目）：${failedPages.join(", ")}`);
    }
    if (alertLines.length) {
      alertLines.forEach((line) => {
        const div = document.createElement("div");
        div.className = "alert-item";
        div.textContent = line;
        alertsEl.appendChild(div);
      });
      alertsEl.classList.remove("hidden");
    } else {
      alertsEl.classList.add("hidden");
    }

    // Stage timing bars
    const barsEl = $("timing-bars");
    barsEl.innerHTML = "";
    const timings = detail.timings || {};
    const entries = Object.entries(timings).filter(([k, v]) => k !== "total" && Number(v) >= 0);
    const totalSec =
      Number(timings.total) ||
      entries.reduce((acc, [, v]) => acc + Number(v || 0), 0) ||
      Number(book.elapsed) ||
      0;
    $("timing-total-label").textContent = totalSec > 0 ? `总计 ${totalSec.toFixed(2)}s` : "暂无耗时数据";

    if (!entries.length) {
      const p = document.createElement("div");
      p.className = "muted";
      p.textContent = "处理完成后将在此显示各阶段耗时分布。";
      barsEl.appendChild(p);
    } else {
      const maxVal = Math.max(...entries.map(([, v]) => Number(v) || 0), 0.01);
      entries.forEach(([key, val]) => {
        const num = Number(val) || 0;
        const row = document.createElement("div");
        row.className = "timing-row";

        const lbl = document.createElement("span");
        lbl.className = "timing-label";
        lbl.textContent = STAGE_LABELS[key] || key;

        const track = document.createElement("div");
        track.className = "timing-track";
        const bar = document.createElement("div");
        bar.className = "timing-bar";
        bar.style.width = `${Math.max(2, Math.round((num / maxVal) * 100))}%`;
        track.appendChild(bar);

        const vEl = document.createElement("span");
        vEl.className = "timing-val mono";
        vEl.textContent = `${num.toFixed(2)}s`;

        row.append(lbl, track, vEl);
        barsEl.appendChild(row);
      });
    }

    renderTocTree(detail.items || [], $("toc-filter").value);
  }

  function renderTocTree(items, filterText) {
    const container = $("toc-tree");
    container.innerHTML = "";
    const q = (filterText || "").trim().toLowerCase();
    const filtered = q
      ? items.filter((it) => String(it[1] || "").toLowerCase().includes(q))
      : items;

    $("toc-count-badge").textContent = String(filtered.length);

    if (!filtered.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.style.padding = "16px";
      empty.style.textAlign = "center";
      empty.textContent = items.length ? "没有匹配的目录条目" : "暂无目录条目";
      container.appendChild(empty);
      return;
    }

    const frag = document.createDocumentFragment();
    filtered.forEach((it) => {
      const lvl = Math.max(1, Number(it[0]) || 1);
      const title = String(it[1] || "");
      const page = it[2];

      const row = document.createElement("div");
      row.className = `toc-item toc-lvl-${Math.min(3, lvl)}`;
      row.style.paddingLeft = `${8 + (lvl - 1) * 16}px`;

      const titleEl = document.createElement("span");
      titleEl.className = "toc-item-title";
      titleEl.textContent = title;

      const pageEl = document.createElement("span");
      pageEl.className = "toc-page mono";
      pageEl.textContent = page !== null && page !== undefined ? `p.${page}` : "";

      row.append(titleEl, pageEl);
      frag.appendChild(row);
    });
    container.appendChild(frag);
  }

  // ------------------------------------------------------------------
  // SSE connection
  // ------------------------------------------------------------------

  function connectEvents() {
    if (state.eventSource) {
      state.eventSource.close();
    }
    const es = new EventSource("/api/events");
    state.eventSource = es;
    es.onmessage = (ev) => {
      try {
        renderSnapshot(JSON.parse(ev.data));
      } catch (_) {}
    };
    es.onerror = () => {
      es.close();
      setTimeout(connectEvents, 2000);
    };
  }

  // ------------------------------------------------------------------
  // Event bindings
  // ------------------------------------------------------------------

  function bindEvents() {
    // Input mode segmented toggle
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.inputMode = btn.dataset.inputMode;
        $("input-path").placeholder =
          state.inputMode === "pdf" ? "选择或粘贴 PDF 文件路径..." : "选择或粘贴待处理 PDF 文件夹路径...";
      });
    });

    // Native file/folder pickers
    $("btn-pick-input").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/dialog/pick", {
          method: "POST",
          body: JSON.stringify({ kind: state.inputMode }),
        });
        if (!res.supported) {
          showToast("当前环境不支持原生选择框，请直接粘贴路径");
          return;
        }
        if (res.path) $("input-path").value = res.path;
      } catch (err) {
        showToast(err.message);
      }
    });

    $("btn-pick-out").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/dialog/pick", {
          method: "POST",
          body: JSON.stringify({ kind: "dir" }),
        });
        if (!res.supported) {
          showToast("当前环境不支持原生选择框，请直接粘贴路径");
          return;
        }
        if (res.path) $("out-dir").value = res.path;
      } catch (err) {
        showToast(err.message);
      }
    });

    $("btn-open-out-dir").addEventListener("click", async () => {
      const path = $("out-dir").value.trim();
      if (!path) return showToast("请先填写输出根目录");
      try {
        await apiJson("/api/open-path", { method: "POST", body: JSON.stringify({ path }) });
      } catch (err) {
        showToast(err.message);
      }
    });

    $("btn-retry-complex").addEventListener("click", async () => {
      const bookId = Number($("btn-retry-complex").dataset.bookId || 0);
      if (!bookId) return;
      try {
        state.logClearedCount = 0;
        const snap = await apiJson(`/api/books/${bookId}/retry-complex`, {
          method: "POST",
          body: "{}",
        });
        renderSnapshot(snap);
        showToast("已启动复杂版单本重做");
      } catch (err) {
        showToast(err.message);
      }
    });

    [$("btn-open-book-pdf"), $("btn-open-book-work")].forEach((btn) => {
      btn.addEventListener("click", async () => {
        const path = btn.dataset.path;
        if (!path) return;
        try {
          await apiJson("/api/open-path", { method: "POST", body: JSON.stringify({ path }) });
        } catch (err) {
          showToast(err.message);
        }
      });
    });

    $("btn-clear-history").addEventListener("click", async () => {
      try {
        const snap = await apiJson("/api/history/clear", { method: "POST", body: "{}" });
        renderSnapshot(snap);
        showToast("已清空留存记录");
      } catch (err) {
        showToast(err.message);
      }
    });

    // Start / Preprocess / Stop
    async function triggerRun(mode) {
      try {
        state.logClearedCount = 0;
        const snap = await apiJson("/api/run", {
          method: "POST",
          body: JSON.stringify({
            input_mode: state.inputMode,
            input_path: $("input-path").value.trim(),
            out_dir: $("out-dir").value.trim(),
            mode,
            pipeline_mode: $("opt-pipeline-mode").value,
            force: $("opt-force").checked,
            retain_intermediates: $("opt-retain").checked,
            clean_attachments: $("opt-clean-attach").checked,
          }),
        });
        renderSnapshot(snap);
        showToast(mode === "preprocess" ? "预处理任务已启动" : "批量处理任务已启动");
      } catch (err) {
        showToast(err.message);
      }
    }

    $("btn-start").addEventListener("click", () => triggerRun("process"));
    $("btn-preprocess").addEventListener("click", () => triggerRun("preprocess"));
    $("btn-stop").addEventListener("click", async () => {
      try {
        await apiJson("/api/stop", { method: "POST", body: "{}" });
        showToast("已发送停止信号");
      } catch (err) {
        showToast(err.message);
      }
    });

    // TOC filter
    $("toc-filter").addEventListener("input", () => {
      if (state.selectedDetail) {
        renderTocTree(state.selectedDetail.items || [], $("toc-filter").value);
      }
    });

    // Log drawer toggle
    $("log-toggle").addEventListener("click", () => {
      state.logOpen = !state.logOpen;
      $("log-output").classList.toggle("hidden", !state.logOpen);
      $("log-chevron").classList.toggle("open", state.logOpen);
      if (state.logOpen && $("opt-autoscroll").checked) {
        const out = $("log-output");
        out.scrollTop = out.scrollHeight;
      }
    });

    $("btn-clear-logs").addEventListener("click", () => {
      if (state.snapshot && state.snapshot.logs) {
        state.logClearedCount = state.snapshot.logs.length;
        renderLogs(state.snapshot.logs);
      }
    });

    // Config drawer
    $("btn-open-config").addEventListener("click", () => toggleDrawer(true));
    $("btn-close-config").addEventListener("click", () => toggleDrawer(false));
    $("drawer-backdrop").addEventListener("click", () => toggleDrawer(false));

    document.querySelectorAll(".toggle-secret").forEach((btn) => {
      btn.addEventListener("click", () => {
        const input = $(btn.dataset.target);
        const hidden = input.type === "password";
        input.type = hidden ? "text" : "password";
        btn.textContent = hidden ? "隐藏" : "显示";
      });
    });

    $("btn-save-config").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/config/save", {
          method: "POST",
          body: JSON.stringify(collectConfigForm()),
        });
        applyConfigToUI(res);
        showToast("已保存到 core/llm.json");
      } catch (err) {
        showToast(err.message);
      }
    });

    $("btn-save-preset").addEventListener("click", async () => {
      const name = $("cfg-preset-name").value.trim();
      if (!name) return showToast("请输入预设名称");
      try {
        const payload = { ...collectConfigForm(), preset_name: name };
        const res = await apiJson("/api/config/save", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        $("cfg-preset-name").value = "";
        applyConfigToUI(res);
        showToast(`已保存预设: ${name}`);
      } catch (err) {
        showToast(err.message);
      }
    });

    $("btn-load-preset").addEventListener("click", async () => {
      const name = $("cfg-preset-select").value;
      if (!name) return showToast("没有可加载的预设");
      try {
        const res = await apiJson("/api/config/load-preset", {
          method: "POST",
          body: JSON.stringify({ preset_name: name }),
        });
        applyConfigToUI(res);
        showToast(`已加载预设 ${name} 并覆盖 core/llm.json`);
      } catch (err) {
        showToast(err.message);
      }
    });
  }

  async function init() {
    bindEvents();
    try {
      const boot = await apiJson("/api/bootstrap");
      state.hasNativeDialog = Boolean(boot.has_native_dialog);
      applyConfigToUI(boot);
      renderSnapshot(boot.snapshot);
      connectEvents();
    } catch (err) {
      showToast(`初始化失败: ${err.message}`);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
