(() => {
  const state = {
    mode: "hybrid",
    source: "all",
  };

  const queryInput = document.getElementById("query-input");
  const searchForm = document.getElementById("search-form");
  const livePreview = document.getElementById("live-preview");
  const previewRender = document.getElementById("preview-render");
  const resultsEl = document.getElementById("results");
  const metaBar = document.getElementById("meta-bar");
  const statsPill = document.getElementById("stats-pill");
  const themeBtn = document.getElementById("theme-btn");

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
      if (trimmed && !hasCjk && (hasLatex || /^[a-zA-Z0-9\s+\-*/=<>().,^_]+$/.test(trimmed) && /[=<>+\-*/^_]/.test(trimmed))) {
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
    const map = { mse: "MSE", mathoverflow: "MathOverflow", zhihu: "知乎" };
    return map[src] || src;
  }

  function badgeClass(src) {
    if (["mse", "mathoverflow", "zhihu"].includes(src)) return `badge-${src}`;
    return "badge-custom";
  }

  async function loadStats() {
    try {
      const res = await fetch("/api/stats");
      const data = await res.json();
      const emb = data.active_embedder ? ` · 向量: ${data.active_embedder}` : "";
      statsPill.textContent = `${data.documents} 篇文档 · ${data.formulas} 条公式${emb}`;
    } catch (_) {
      statsPill.textContent = "索引离线";
    }
  }

  async function runSearch() {
    const q = queryInput.value.trim();
    if (!q) {
      resultsEl.innerHTML = "";
      metaBar.classList.add("hidden");
      return;
    }

    const params = new URLSearchParams({
      q,
      mode: state.mode,
      limit: "20",
    });
    if (state.source && state.source !== "all") {
      params.set("source", state.source);
    }

    resultsEl.innerHTML = `<div class="empty-state">正在检索…</div>`;
    try {
      const res = await fetch(`/api/search?${params.toString()}`);
      const data = await res.json();

      const parsedParts = [];
      if (data.parsed.formulas.length > 0) {
        parsedParts.push(`公式 ×${data.parsed.formulas.length}`);
      }
      if (data.parsed.text) {
        parsedParts.push(`文本: "${data.parsed.text}"`);
      }
      metaBar.innerHTML = `
        <span>找到 <strong>${data.total}</strong> 条结果（${data.elapsed_ms} ms · 模式: ${escapeHtml(data.mode)}）</span>
        <span>${escapeHtml(parsedParts.join(" · "))}</span>
      `;
      metaBar.classList.remove("hidden");

      if (!data.results.length) {
        resultsEl.innerHTML = `<div class="empty-state">没有找到匹配结果。试试切换到「混合」或简化公式，或通过 <code>mathseek ingest</code> 导入更多语料。</div>`;
        return;
      }

      resultsEl.innerHTML = data.results.map((item) => {
        const titleHtml = item.url
          ? `<a href="${escapeHtml(item.url)}" target="_blank" rel="noopener">${escapeHtml(item.title)}</a>`
          : escapeHtml(item.title);
        const scores = [
          `total=${item.final_score.toFixed(3)}`,
          item.formula_score > 0 ? `opt=${item.formula_score.toFixed(3)}` : null,
          item.text_score > 0 ? `bm25=${item.text_score.toFixed(3)}` : null,
          item.dense_score > 0 ? `dense=${item.dense_score.toFixed(3)}` : null,
        ].filter(Boolean).join(" · ");

        const matchedHtml = (item.matched_formulas || []).map((m) => `
          <span class="formula-pill">
            <span class="katex-slot" data-latex="${escapeHtml(m.latex)}"></span>
            <span class="formula-sim">${Math.round(m.similarity * 100)}%</span>
          </span>
        `).join("");

        const tagsHtml = (item.tags || []).slice(0, 5).map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join("");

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
      }).join("");

      resultsEl.querySelectorAll(".katex-slot").forEach((slot) => {
        renderSingleLatex(slot.getAttribute("data-latex") || "", slot, false);
      });
      renderMathIn(resultsEl);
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
