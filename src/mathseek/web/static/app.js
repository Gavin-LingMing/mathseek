(() => {
  const state = {
    mode: "hybrid",
    source: "all",
    totalDocs: 0,
    webSearchProvider: null,
  };

  const queryInput = document.getElementById("query-input");
  const searchForm = document.getElementById("search-form");
  const livePreview = document.getElementById("live-preview");
  const previewRender = document.getElementById("preview-render");
  const resultsEl = document.getElementById("results");
  const metaBar = document.getElementById("meta-bar");
  const noticeBar = document.getElementById("notice-bar");
  const webFallbackEl = document.getElementById("web-fallback");
  const statsPill = document.getElementById("stats-pill");
  const themeBtn = document.getElementById("theme-btn");

  // Import modal elements
  const importModal = document.getElementById("import-modal");
  const importBtn = document.getElementById("import-btn");
  const closeImportBtn = document.getElementById("close-import");
  const importBackdrop = document.getElementById("import-backdrop");
  const importStatus = document.getElementById("import-status");
  const pasteForm = document.getElementById("paste-form");
  const fileForm = document.getElementById("file-form");
  const seForm = document.getElementById("se-form");

  // OPT Inspector modal elements
  const inspectModal = document.getElementById("inspect-modal");
  const inspectBtn = document.getElementById("inspect-btn");
  const closeModalBtn = document.getElementById("close-modal");
  const modalBackdrop = document.getElementById("modal-backdrop");
  const inspectInput = document.getElementById("inspect-input");
  const runInspectBtn = document.getElementById("run-inspect");
  const inspectPreview = document.getElementById("inspect-preview");
  const inspectSummary = document.getElementById("inspect-summary");
  const inspectTree = document.getElementById("inspect-tree");
  const inspectTokens = document.getElementById("inspect-tokens");

  // Theme initialization
  const savedTheme = localStorage.getItem("mathseek-theme");
  if (savedTheme) {
    document.documentElement.setAttribute("data-theme", savedTheme);
  } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
    document.documentElement.setAttribute("data-theme", "dark");
  }

  themeBtn.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("mathseek-theme", next);
  });

  function renderMathIn(el) {
    if (typeof window.renderMathInElement === "function") {
      window.renderMathInElement(el, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false },
          { left: "\\[", right: "\\]", display: true },
        ],
        throwOnError: false,
      });
    }
  }

  function renderSingleLatex(latex, el, displayMode = false) {
    if (typeof window.katex !== "undefined") {
      try {
        window.katex.render(latex, el, { displayMode, throwOnError: false });
        return;
      } catch (_) {}
    }
    el.textContent = latex;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function extractPreviewFormulas(raw) {
    const found = [];
    const re = /\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g;
    let m;
    while ((m = re.exec(raw)) !== null) {
      const expr = (m[1] || m[2] || "").trim();
      if (expr) found.push(expr);
    }
    if (found.length === 0) {
      const trimmed = raw.trim();
      const hasLatex = /\\[a-zA-Z]+|[\^_]/.test(trimmed);
      const hasCjk = /[\u4e00-\u9fff]/.test(trimmed);
      if (
        trimmed &&
        !hasCjk &&
        (hasLatex ||
          (/^[a-zA-Z0-9\s+\-*/=<>().,^_]+$/.test(trimmed) && /[=<>+\-*/^_]/.test(trimmed)))
      ) {
        found.push(trimmed);
      }
    }
    return found;
  }

  function updateLivePreview() {
    const exprs = extractPreviewFormulas(queryInput.value);
    if (exprs.length === 0) {
      livePreview.classList.add("hidden");
      previewRender.innerHTML = "";
      return;
    }
    livePreview.classList.remove("hidden");
    previewRender.innerHTML = "";
    exprs.forEach((expr) => {
      const span = document.createElement("span");
      renderSingleLatex(expr, span, false);
      previewRender.appendChild(span);
    });
  }

  queryInput.addEventListener("input", updateLivePreview);

  function sourceLabel(src) {
    const map = { mse: "MSE", mathoverflow: "MathOverflow", zhihu: "知乎", arxiv: "arXiv", web: "Web" };
    return map[src] || src;
  }

  function badgeClass(src) {
    if (["mse", "mathoverflow", "zhihu", "arxiv", "web"].includes(src)) return `badge-${src}`;
    return "badge-custom";
  }

  async function loadStats() {
    try {
      const res = await fetch("/api/stats");
      const data = await res.json();
      state.totalDocs = data.documents || 0;
      state.webSearchProvider = data.web_search_provider || null;
      const emb = data.active_embedder ? ` · 向量: ${data.active_embedder}` : "";
      const web = state.webSearchProvider ? ` · 联网: ${state.webSearchProvider}` : "";
      statsPill.textContent = `${data.documents} 篇文档 · ${data.formulas} 条公式${emb}${web}`;
    } catch (_) {
      statsPill.textContent = "索引离线";
    }
  }

  async function runWebSearch(q, container) {
    container.innerHTML = `<p class="hint">正在通过 ${escapeHtml(state.webSearchProvider || "API")} 联网检索并用 OPT 重排…</p>`;
    try {
      const params = new URLSearchParams({ q, limit: "10" });
      if (state.source && state.source !== "all") params.set("source", state.source);
      const res = await fetch(`/api/web-search?${params.toString()}`);
      const data = await res.json();
      if (data.error) {
        container.innerHTML = `<p class="hint">联网检索提示：${escapeHtml(data.error)}</p>`;
        return;
      }
      if (!data.results || !data.results.length) {
        container.innerHTML = `<p class="hint">联网未返回结果（转换关键词：<code>${escapeHtml(data.query_terms || "")}</code>）。可以点击上方外部链接直接搜索。</p>`;
        return;
      }
      container.innerHTML = data.results
        .map((r, idx) => {
          const scoreTxt = r.formula_score > 0 ? ` · opt=${r.formula_score.toFixed(3)}` : "";
          return `
            <div class="web-card">
              <div class="web-card-head">
                <div>
                  <span class="badge ${badgeClass(r.source)}">${escapeHtml(sourceLabel(r.source))}</span>
                  <span class="score-bar">${escapeHtml(scoreTxt)}</span>
                </div>
                <button type="button" class="save-btn" data-web-idx="${idx}">+ 收录到本地库</button>
              </div>
              <a href="${escapeHtml(r.url)}" target="_blank" rel="noopener">${escapeHtml(r.title)}</a>
              <p>${escapeHtml(r.snippet)}</p>
            </div>
          `;
        })
        .join("");

      container.querySelectorAll(".save-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const item = data.results[Number(btn.getAttribute("data-web-idx"))];
          btn.disabled = true;
          btn.textContent = "收录中…";
          try {
            const resp = await fetch("/api/ingest", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify([
                {
                  source: item.source === "web" ? "custom" : item.source,
                  title: item.title,
                  body: item.snippet || item.title,
                  url: item.url,
                },
              ]),
            });
            if (!resp.ok) throw new Error("HTTP " + resp.status);
            btn.textContent = "✓ 已收录";
            loadStats();
          } catch (_) {
            btn.disabled = false;
            btn.textContent = "重试收录";
          }
        });
      });
    } catch (err) {
      container.innerHTML = `<p class="hint">联网请求失败：${escapeHtml(err.message || err)}</p>`;
    }
  }

  function renderWebFallback(q, links, lowConfidence) {
    if (!links || !links.length) {
      webFallbackEl.classList.add("hidden");
      return;
    }
    const provider = state.webSearchProvider;
    const linksHtml = links
      .map(
        (l) =>
          `<a class="fallback-link" href="${escapeHtml(l.url)}" target="_blank" rel="noopener">${escapeHtml(l.label)} ↗</a>`
      )
      .join("");
    const liveBtnHtml = provider
      ? `<button type="button" id="run-live-web-btn" class="ghost-btn">联网实时检索 (${escapeHtml(provider)})</button>`
      : "";
    const hintHtml = provider
      ? `<p class="hint">已配置 <code>${escapeHtml(provider)}</code>，可点击右侧按钮实时检索知乎 / MSE / MathOverflow 并用 OPT 重排。</p>`
      : `<p class="hint">未配置外部搜索 API（可在 <code>.env</code> 设置 <code>MATHSEEK_WEB_SEARCH_PROVIDER</code> 为 <code>searxng</code> / <code>serper</code> / <code>tavily</code> / <code>google_cse</code> / <code>bing</code> 以直接在站内显示联网结果）。</p>`;

    webFallbackEl.innerHTML = `
      <div class="fallback-head">
        <h3>联网兜底检索</h3>
        ${liveBtnHtml}
      </div>
      <div class="fallback-links">${linksHtml}</div>
      ${hintHtml}
      <div id="web-results" class="web-results"></div>
    `;
    webFallbackEl.classList.remove("hidden");

    const liveBtn = document.getElementById("run-live-web-btn");
    const webResultsEl = document.getElementById("web-results");
    if (liveBtn && webResultsEl) {
      liveBtn.addEventListener("click", () => runWebSearch(q, webResultsEl));
      if (lowConfidence) {
        runWebSearch(q, webResultsEl);
      }
    }
  }

  async function runSearch() {
    const q = queryInput.value.trim();
    if (!q) {
      resultsEl.innerHTML = "";
      metaBar.classList.add("hidden");
      noticeBar.classList.add("hidden");
      webFallbackEl.classList.add("hidden");
      return;
    }

    const params = new URLSearchParams({ q, mode: state.mode, limit: "20" });
    if (state.source && state.source !== "all") params.set("source", state.source);

    resultsEl.innerHTML = `<div class="empty-state">正在本地索引中检索…</div>`;
    noticeBar.classList.add("hidden");
    try {
      const res = await fetch(`/api/search?${params.toString()}`);
      const data = await res.json();
      state.webSearchProvider = data.web_search_provider || state.webSearchProvider;

      const parsedParts = [];
      if (data.parsed.formulas.length > 0) parsedParts.push(`公式 ×${data.parsed.formulas.length}`);
      if (data.parsed.text) parsedParts.push(`文本: "${data.parsed.text}"`);
      metaBar.innerHTML = `
        <span>本地索引命中 <strong>${data.total}</strong> 条（${data.elapsed_ms} ms · 模式: ${escapeHtml(data.mode)}）</span>
        <span>${escapeHtml(parsedParts.join(" · "))}</span>
      `;
      metaBar.classList.remove("hidden");

      if (data.low_confidence) {
        noticeBar.innerHTML = `
          <span>当前仅在本地 <strong>${state.totalDocs}</strong> 篇索引中检索，最高匹配度较低——你要找的知乎或 MSE 回答可能尚未收录。</span>
          <button type="button" id="notice-import-btn">+ 导入或拉取更多数据</button>
        `;
        noticeBar.classList.remove("hidden");
        document.getElementById("notice-import-btn").addEventListener("click", openImportModal);
      }

      if (!data.results.length) {
        resultsEl.innerHTML = `<div class="empty-state">本地索引中没有找到匹配结果。请使用下方「联网兜底检索」，或点击右上角「+ 导入数据」补充题库。</div>`;
      } else {
        resultsEl.innerHTML = data.results
          .map((item) => {
            const titleHtml = item.url
              ? `<a href="${escapeHtml(item.url)}" target="_blank" rel="noopener">${escapeHtml(item.title)}</a>`
              : escapeHtml(item.title);
            const scores = [
              `total=${item.final_score.toFixed(3)}`,
              item.formula_score > 0 ? `opt=${item.formula_score.toFixed(3)}` : null,
              item.text_score > 0 ? `bm25=${item.text_score.toFixed(3)}` : null,
              item.dense_score > 0 ? `dense=${item.dense_score.toFixed(3)}` : null,
            ]
              .filter(Boolean)
              .join(" · ");

            const matchedHtml = (item.matched_formulas || [])
              .map(
                (m) => `
              <span class="formula-pill">
                <span class="katex-slot" data-latex="${escapeHtml(m.latex)}"></span>
                <span class="formula-sim">${Math.round(m.similarity * 100)}%</span>
              </span>
            `
              )
              .join("");

            const tagsHtml = (item.tags || [])
              .slice(0, 5)
              .map((t) => `<span class="tag">${escapeHtml(t)}</span>`)
              .join("");

            return `
              <article class="result-card">
                <div class="result-head">
                  <span class="badge ${badgeClass(item.source)}">${escapeHtml(sourceLabel(item.source))}</span>
                  <span class="score-bar">${escapeHtml(scores)}</span>
                </div>
                <h3 class="result-title">${titleHtml}</h3>
                ${matchedHtml ? `<div class="matched-formulas">${matchedHtml}</div>` : ""}
                <p class="result-snippet">${escapeHtml(item.snippet)}</p>
                <div class="result-foot">
                  <div class="tags">${tagsHtml}</div>
                  <span>${item.score ? `▲ ${item.score}` : ""}${item.author ? ` · ${escapeHtml(item.author)}` : ""}</span>
                </div>
              </article>
            `;
          })
          .join("");

        resultsEl.querySelectorAll(".katex-slot").forEach((slot) => {
          renderSingleLatex(slot.getAttribute("data-latex") || "", slot, false);
        });
        renderMathIn(resultsEl);
      }

      renderWebFallback(q, data.fallback_links, data.low_confidence);
    } catch (err) {
      resultsEl.innerHTML = `<div class="empty-state">检索失败：${escapeHtml(err.message || err)}</div>`;
    }
  }

  searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    runSearch();
  });

  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-mode]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.mode = btn.getAttribute("data-mode");
      if (queryInput.value.trim()) runSearch();
    });
  });

  document.querySelectorAll("[data-source]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-source]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.source = btn.getAttribute("data-source");
      if (queryInput.value.trim()) runSearch();
    });
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      queryInput.value = chip.getAttribute("data-q") || "";
      updateLivePreview();
      runSearch();
    });
  });

  // Import Modal
  function setImportStatus(msg, kind) {
    importStatus.textContent = msg;
    importStatus.className = `import-status ${kind}`;
    importStatus.classList.remove("hidden");
  }

  function openImportModal() {
    importStatus.classList.add("hidden");
    importModal.classList.remove("hidden");
  }

  function closeImportModal() {
    importModal.classList.add("hidden");
  }

  importBtn.addEventListener("click", openImportModal);
  closeImportBtn.addEventListener("click", closeImportModal);
  importBackdrop.addEventListener("click", closeImportModal);

  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      const name = tab.getAttribute("data-tab");
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
      document.getElementById(`tab-${name}`).classList.remove("hidden");
      importStatus.classList.add("hidden");
    });
  });

  pasteForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = pasteForm.querySelector("button[type='submit']");
    btn.disabled = true;
    try {
      const tags = document
        .getElementById("imp-tags")
        .value.split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await fetch("/api/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify([
          {
            title: document.getElementById("imp-title").value.trim(),
            source: document.getElementById("imp-source").value,
            url: document.getElementById("imp-url").value.trim(),
            tags,
            body: document.getElementById("imp-body").value.trim(),
          },
        ]),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "HTTP " + res.status);
      setImportStatus(`成功写入 ${data.indexed_documents} 篇文档，提取 ${data.indexed_formulas} 条公式。`, "ok");
      pasteForm.reset();
      loadStats();
    } catch (err) {
      setImportStatus(`导入失败：${err.message || err}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  fileForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const files = Array.from(document.getElementById("file-input").files || []);
    if (!files.length) return;
    const source = document.getElementById("file-source").value;
    const btn = fileForm.querySelector("button[type='submit']");
    btn.disabled = true;
    let totalDocs = 0;
    let totalFormulas = 0;
    try {
      for (const file of files) {
        const content = await file.text();
        const res = await fetch("/api/ingest/file", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: file.name, content, source }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(`${file.name}: ${data.detail || res.status}`);
        totalDocs += data.indexed_documents;
        totalFormulas += data.indexed_formulas;
      }
      setImportStatus(`成功导入 ${totalDocs} 篇文档，提取 ${totalFormulas} 条公式。`, "ok");
      fileForm.reset();
      loadStats();
    } catch (err) {
      setImportStatus(`导入失败：${err.message || err}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  seForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = seForm.querySelector("button[type='submit']");
    btn.disabled = true;
    btn.textContent = "拉取中…";
    try {
      const res = await fetch("/api/ingest/se", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          site: document.getElementById("se-site").value,
          count: Number(document.getElementById("se-count").value),
          sort: document.getElementById("se-sort").value,
          tagged: document.getElementById("se-tagged").value.trim() || null,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "HTTP " + res.status);
      setImportStatus(
        `已从 ${data.site} 拉取并索引 ${data.indexed_documents} 道题目（${data.indexed_formulas} 条公式）。`,
        "ok"
      );
      loadStats();
    } catch (err) {
      setImportStatus(`拉取失败：${err.message || err}`, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "开始拉取";
    }
  });

  // OPT Inspector Modal
  function openModal() {
    inspectModal.classList.remove("hidden");
    const exprs = extractPreviewFormulas(queryInput.value);
    if (exprs.length > 0) inspectInput.value = exprs[0];
    runInspect();
  }

  function closeModal() {
    inspectModal.classList.add("hidden");
  }

  async function runInspect() {
    const latex = inspectInput.value.trim();
    if (!latex) return;
    renderSingleLatex(latex, inspectPreview, true);
    try {
      const res = await fetch("/api/parse", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ latex }),
      });
      const data = await res.json();
      inspectSummary.textContent = `nodes=${data.node_count} | tokens=${data.token_count} | exact_hash=${data.exact_hash} | alpha_hash=${data.alpha_hash}`;
      inspectTree.textContent = data.normalized_pretty;
      inspectTokens.textContent = data.top_tokens
        .map((t) => `[w=${t.weight.toFixed(2)}, tf=${t.tf}] ${t.token}`)
        .join("\n");
    } catch (err) {
      inspectTree.textContent = String(err);
    }
  }

  inspectBtn.addEventListener("click", openModal);
  closeModalBtn.addEventListener("click", closeModal);
  modalBackdrop.addEventListener("click", closeModal);
  runInspectBtn.addEventListener("click", runInspect);
  inspectInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      runInspect();
    }
  });

  window.addEventListener("load", () => {
    renderMathIn(document.querySelector(".examples"));
    loadStats();
  });
})();
