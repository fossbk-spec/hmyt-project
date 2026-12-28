// ==========================================================================
// THYROID-CDSS v2 — HUMAN-CENTERED CLINICAL WORKSPACE JAVASCRIPT
// Tabs Navigation · Zero-npm · Independent Multi-turn Chatbox · Safety Override
// ==========================================================================

const SAMPLE_CASES = {
  primary: {
    age: 65, sex: "F", TSH: 28.5, TT4: 35.0, FTI: 30.4, T3: 0.8, T4U: 1.15,
    thyroid_surgery: false, on_thyroxine: false, query_hypothyroid: true,
    sick: false, pregnant: false, lithium: false, goitre: false, hypopituitary: false,
  },
  compensated: {
    age: 42, sex: "F", TSH: 9.8, TT4: 92.0, FTI: 90.2, T3: 1.8, T4U: 1.02,
    thyroid_surgery: false, on_thyroxine: false, query_hypothyroid: false,
    sick: false, pregnant: false, lithium: false, goitre: false, hypopituitary: false,
  },
  negative: {
    age: 30, sex: "M", TSH: 1.8, TT4: 115.0, FTI: 117.3, T3: 2.1, T4U: 0.98,
    thyroid_surgery: false, on_thyroxine: false, query_hypothyroid: false,
    sick: false, pregnant: false, lithium: false, goitre: false, hypopituitary: false,
  },
  secondary: {
    age: 35, sex: "F", TSH: 2.1, TT4: 42.0, FTI: 47.7, T3: 0.7, T4U: 0.88,
    thyroid_surgery: false, on_thyroxine: false, query_hypothyroid: true,
    sick: false, pregnant: false, lithium: false, goitre: false, hypopituitary: true,
  },
};

// Global State
let analysisController = null;
let chatController = null;
let currentPatientPayload = null;
let currentAnalysisId = null;
let chatMessages = [];
let isReportExpanded = true;

// DOM Helper functions (null-safe)
const el = (id) => document.getElementById(id);
const setText = (id, text) => { const n = el(id); if (n) n.textContent = text; };
const setHtml = (id, html) => { const n = el(id); if (n) n.innerHTML = html; };

function getApiBase() {
  const custom = el("apiBaseInput")?.value?.trim();
  if (custom) return custom.replace(/\/+$/, "");
  return "";
}

// Markdown parser đơn giản hiển thị trong browser
function formatMarkdown(md) {
  if (!md) return "";
  let html = md
    .replace(/^### (.*$)/gim, '<h3>$1</h3>')
    .replace(/^## (.*$)/gim, '<h2>$1</h2>')
    .replace(/^# (.*$)/gim, '<h1>$1</h1>')
    .replace(/\*\*(.*?)\*\*/gim, '<strong>$1</strong>')
    .replace(/\*(.*?)\*/gim, '<em>$1</em>')
    .replace(/`([^`]+)`/gim, '<code>$1</code>')
    .replace(/^\> \[!CAUTION\](.*$)/gim, '<blockquote><strong>⚠️ CẢNH BÁO LÂM SÀNG NGUY CƠ CAO</strong><br/>$1')
    .replace(/^\> \[!NOTE\](.*$)/gim, '<blockquote><strong>ℹ️ LƯU Ý LÂM SÀNG</strong><br/>$1')
    .replace(/^\> \[!TIP\](.*$)/gim, '<blockquote><strong>💡 KHUYẾN CÁO LÂM SÀNG</strong><br/>$1')
    .replace(/^\> (.*$)/gim, '<blockquote>$1</blockquote>')
    .replace(/\n$/gim, '<br />');

  // Convert danh sách gạch đầu dòng
  const lines = html.split('\n');
  let inList = false;
  const processed = [];
  for (let line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
      if (!inList) {
        processed.push('<ul>');
        inList = true;
      }
      processed.push(`<li>${trimmed.substring(2)}</li>`);
    } else {
      if (inList) {
        processed.push('</ul>');
        inList = false;
      }
      processed.push(line);
    }
  }
  if (inList) processed.push('</ul>');
  return processed.join('\n');
}

// ==========================================================================
// TABS NAVIGATION CONTROLLER
// ==========================================================================
function initTabs() {
  const tabButtons = document.querySelectorAll('.tab-btn');
  tabButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const targetId = btn.getAttribute('data-tab');
      tabButtons.forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach((pane) => pane.classList.remove('active'));

      btn.classList.add('active');
      const targetPane = el(targetId);
      if (targetPane) targetPane.classList.add('active');
    });
  });
}

function switchToTab(tabId) {
  const btn = document.querySelector(`.tab-btn[data-tab="${tabId}"]`);
  if (btn) btn.click();
}

// ==========================================================================
// HEALTH CHECK
// ==========================================================================
async function checkHealth() {
  const badge = el("healthBadge");
  if (!badge) return;
  const wifiSvg = `<svg class="section-icon status-icon" width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M12 3C7.03 3 2.62 5.06.01 8.41L12 23 23.99 8.41C21.38 5.06 16.97 3 12 3zm0 3.5c3.55 0 6.78 1.45 9.15 3.8L12 21.3 2.85 10.3C5.22 7.95 8.45 6.5 12 6.5z"/></svg>`;
  badge.className = "badge badge-neutral";
  badge.innerHTML = `${wifiSvg}<span class="status-dot"></span><span>Đang kiểm tra...</span>`;

  try {
    const res = await fetch(`${getApiBase()}/api/v1/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const isOnline = (data.status === "OK" || data.status === "READY");
    const provider = data.llm?.active_provider ? ` (${data.llm.active_provider})` : "";

    badge.className = isOnline ? "badge badge-success" : "badge badge-warn";
    badge.innerHTML = `${wifiSvg}<span class="status-dot ${isOnline ? 'online' : 'offline'}"></span><span>Backend: ONLINE${provider}</span>`;
  } catch (err) {
    badge.className = "badge badge-danger";
    badge.innerHTML = `${wifiSvg}<span class="status-dot offline"></span><span>Backend: OFFLINE</span>`;
  }
}

// ==========================================================================
// PRESET CASES & FORM COLLECTION
// ==========================================================================
function applySampleCase(key) {
  const data = SAMPLE_CASES[key];
  if (!data) return;
  const form = el("patientForm");
  if (!form) return;
  Object.entries(data).forEach(([k, v]) => {
    const field = form.elements[k];
    if (!field) return;
    if (field.type === "checkbox") field.checked = Boolean(v);
    else field.value = v ?? "";
  });
}

function collectPayload(userQuestion = null) {
  const form = el("patientForm");
  if (!form) return {};
  const numVal = (name) => {
    const raw = form.elements[name]?.value?.trim();
    return (raw === "" || raw === undefined) ? null : Number(raw);
  };
  const boolVal = (name) => Boolean(form.elements[name]?.checked);

  return {
    analysis_id: currentAnalysisId,
    TSH: numVal("TSH"),
    TT4: numVal("TT4"),
    FTI: numVal("FTI"),
    T3: numVal("T3"),
    T4U: numVal("T4U"),
    age: numVal("age"),
    sex: form.elements["sex"]?.value || "F",
    thyroid_surgery: boolVal("thyroid_surgery"),
    on_thyroxine: boolVal("on_thyroxine"),
    query_hypothyroid: boolVal("query_hypothyroid"),
    sick: boolVal("sick"),
    pregnant: boolVal("pregnant"),
    lithium: boolVal("lithium"),
    goitre: boolVal("goitre"),
    hypopituitary: boolVal("hypopituitary"),
    explanation_mode: el("modeSelect")?.value || "cloud",
    user_question: userQuestion,
  };
}

// ==========================================================================
// RENDER ANALYSIS RESULTS ACROSS TABS
// ==========================================================================
function renderDiagnosisCard(data) {
  setText("analysisIdBadge", data.analysis_id || currentAnalysisId || "ana-ready");

  const c5 = data.rule_based || {};
  const ml = data.machine_learning || {};
  const consistency = data.consistency || {};
  const isSafetyOverride = Boolean(data.safety_override);

  const overrideBanner = el("overrideBanner");
  const standardBanner = el("standardAssessmentBanner");

  // 1. Cập nhật Banner DEC-004
  if (isSafetyOverride) {
    if (overrideBanner) overrideBanner.classList.remove("hidden");
    if (standardBanner) standardBanner.classList.add("hidden");

    setText("overrideTitle", data.final_clinical_assessment || "Nghi ngờ suy giáp trung ương — Cần đánh giá thêm");
    if (data.out_of_scope_note) {
      setHtml("overrideAuditText", `
        Bộ quy tắc C5.0 phân loại nhãn <strong>${c5.predicted_class || 'negative'}</strong> theo Luật #${(c5.triggered_rule_ids || [5]).join(', ')}.
        <br/><span style="color: var(--override-title); font-weight: 600;">Giới hạn mô hình:</span> ${data.out_of_scope_note}
      `);
    }
  } else {
    if (overrideBanner) overrideBanner.classList.add("hidden");
    if (standardBanner) standardBanner.classList.remove("hidden");

    const predClass = (c5.predicted_class || data.predicted_class || "negative").toLowerCase();
    if (standardBanner) standardBanner.className = `final-assessment-banner ${predClass}`;
    setText("finalAssessmentText", data.final_clinical_assessment || c5.class_display_name || "Bình giáp / Không suy giáp");
    
    const badge = el("assessmentBadge");
    if (badge) {
      badge.textContent = predClass.toUpperCase();
      badge.className = predClass === "negative" ? "badge badge-success" :
                        predClass === "primary" ? "badge badge-danger" : "badge badge-warn";
    }
  }

  // 2. Cập nhật Tab 1: Tổng quan (Tóm tắt xét nghiệm)
  const pForm = el("patientForm");
  if (pForm) {
    setText("overviewTshVal", pForm.elements["TSH"]?.value || "—");
    setText("overviewTt4Val", pForm.elements["TT4"]?.value || "—");
    setText("overviewFtiVal", pForm.elements["FTI"]?.value || "—");
    setText("overviewT3Val", pForm.elements["T3"]?.value || "—");
  }

  const briefText = isSafetyOverride
    ? `Bệnh nhân có TSH bình thường (${pForm?.elements["TSH"]?.value} mU/L) nhưng TT4/FTI giảm thấp. Hệ thống kích hoạt cảnh báo suy giáp trung ương (DEC-004) nhằm đề phòng biến chứng suy thượng thận cấp.`
    : `Ca bệnh được đánh giá thuộc nhóm ${data.final_clinical_assessment || c5.class_display_name || 'Bình giáp'}. Kiểm tra chi tiết tại các Tab 'Giải thích' và 'Chi tiết mô hình'.`;
  setHtml("overviewBriefText", briefText);
  setText("overviewStatusBadge", isSafetyOverride ? "Cảnh báo DEC-004" : "Hoàn tất phân tích");
  const ovBadge = el("overviewStatusBadge");
  if (ovBadge) ovBadge.className = isSafetyOverride ? "badge badge-warn" : "badge badge-success";

  // 3. Cập nhật Tab 3: Chi tiết mô hình
  setText("c5ClassValue", c5.predicted_class ? c5.predicted_class.toUpperCase() : "—");
  const rules = (c5.triggered_rule_ids || []).map((r) => `#${r}`).join(", ") || (c5.is_default ? "Default Fallback" : "—");
  setText("c5MetaValue", `Luật C5.0: ${rules}`);

  setText("mlClassValue", ml.predicted_class ? ml.predicted_class.toUpperCase() : "—");
  setText("mlMetaValue", ml.model_name ? `${ml.feature_set || ""} ${ml.model_name}` : "Chưa có dự đoán");

  const status = consistency.status || "UNVERIFIED";
  const cBadge = el("consistencyBadge");
  if (cBadge) {
    cBadge.textContent = status === "AGREEMENT" ? "ĐỒNG THUẬN (AGREEMENT)" :
                        status === "DISAGREEMENT" ? "MÂU THUẪN (DISAGREEMENT)" : "CHƯA KIỂM CHỨNG";
    cBadge.className = status === "AGREEMENT" ? "badge badge-success" :
                      status === "DISAGREEMENT" ? "badge badge-warn" : "badge badge-neutral";
  }

  // ML Probabilities
  const probs = ml.probabilities || {};
  const probsDiv = el("mlProbsContainer");
  if (probsDiv) {
    const entries = Object.entries(probs);
    if (entries.length === 0) {
      probsDiv.innerHTML = `<div class="empty-placeholder">Chưa có xác suất phân lớp.</div>`;
    } else {
      probsDiv.innerHTML = entries.map(([cls, p]) => `
        <div class="bar-row">
          <span class="bar-label">${cls}</span>
          <div class="bar-track"><div class="bar-fill" style="width: ${(p * 100).toFixed(1)}%"></div></div>
          <span class="bar-val">${(p * 100).toFixed(1)}%</span>
        </div>
      `).join("");
    }
  }

  // TreeSHAP Top Features Visualization (Bipolar Signed Bars)
  const feats = ml.top_features || [];
  const featDiv = el("featuresContainer");
  if (featDiv) {
    if (feats.length === 0 || ml.xai_status === "UNAVAILABLE") {
      featDiv.innerHTML = `<div class="empty-placeholder">Dữ liệu giải thích SHAP hiện chưa khả dụng cho ca bệnh này.</div>`;
    } else {
      const expClass = ml.explained_class || ml.predicted_class || "Dự đoán";
      const baseVal = ml.expected_value != null ? Number(ml.expected_value).toFixed(2) : "N/A";
      const xaiMethod = ml.xai_method || "TreeSHAP";

      // Tìm giá trị max tuyệt đối để chuẩn hóa thanh bar cân đối quanh zero line
      const maxAbs = Math.max(...feats.map((f) => Math.abs(Number(f.signed_shap ?? f.importance ?? 0))), 0.001);

      const rowsHtml = feats.map((f) => {
        const val = Number(f.signed_shap ?? f.importance ?? 0);
        const isPos = val >= 0;
        const barWidthPct = Math.min(100, Math.max(4, (Math.abs(val) / maxAbs) * 100));
        const rawDisplay = f.raw_value != null ? `Số đo: ${f.raw_value}` : "Chưa đo";
        const signStr = val >= 0 ? `+${val.toFixed(3)}` : val.toFixed(3);
        const normPct = f.normalized_pct != null ? `${f.normalized_pct}%` : "";

        const barLeft = !isPos ? `<div class="shap-bar-neg" style="width: ${barWidthPct}%;"></div>` : "";
        const barRight = isPos ? `<div class="shap-bar-pos" style="width: ${barWidthPct}%;"></div>` : "";

        return `
          <div class="shap-row">
            <div class="shap-feature-info">
              <span class="shap-feature-name" title="${f.feature}">${f.feature}</span>
              <span class="shap-feature-raw">${rawDisplay}</span>
            </div>
            <div class="shap-bipolar-track">
              <div class="shap-zero-line"></div>
              <div class="shap-bar-left-container">${barLeft}</div>
              <div class="shap-bar-right-container">${barRight}</div>
            </div>
            <div class="shap-val-box">
              <span class="shap-val-num ${isPos ? "pos" : "neg"}">${signStr}</span>
              <span class="shap-pct">${normPct ? `|SHAP|: ${normPct}` : "log-odds"}</span>
            </div>
          </div>
        `;
      }).join("");

      featDiv.innerHTML = `
        <div class="shap-container">
          <div class="shap-meta-header">
            <span>Phương pháp: <strong>${xaiMethod}</strong></span>
            <span>Lớp giải thích: <span class="shap-meta-class">${expClass.toUpperCase()}</span> (Base E[f]: ${baseVal})</span>
          </div>
          <div class="shap-axis-guide">
            <span>← Giảm nguy cơ</span>
            <span>Tăng nguy cơ →</span>
          </div>
          ${rowsHtml}
          <div class="shap-disclaimer">
            * Thanh bar thể hiện giá trị TreeSHAP có dấu (Log-Odds Margin) đẩy quyết định về phía lớp ${expClass}. Giá trị % là tỷ trọng độ lớn đóng góp (|SHAP| magnitude), không phải xác suất chẩn đoán.
          </div>
        </div>
      `;
    }
  }
}

// Cập nhật Tab 4: Y văn
function renderCitations(citations) {
  const list = el("citationsList");
  setText("citationsCountBadge", `${citations.length} nguồn`);
  setText("evidenceCountBadge", `${citations.length}`);

  if (!list) return;
  if (!citations.length) {
    list.innerHTML = `<div class="empty-placeholder">Chưa có trích đoạn y văn từ kho tri thức RAG.</div>`;
    return;
  }
  list.innerHTML = citations.map((c, idx) => `
    <div class="citation-item">
      <div class="citation-title">[${idx + 1}] ${c.title || c.source_title || "Tài liệu Y khoa"}</div>
      ${c.doi_or_url ? `<span class="citation-doi">${c.doi_or_url}</span>` : ""}
      <div style="color: var(--text-muted);">${c.text || c.citation_text || ""}</div>
    </div>
  `).join("");
}

// ==========================================================================
// STREAM INITIAL CLINICAL REPORT (TAB 2)
// ==========================================================================
async function streamExplanation(payload, signal) {
  const out = el("explanationOutput");
  const draftBadge = el("draftIndicator");
  const modeBadge = el("genModeBadge");
  const toggleBtn = el("toggleExpandReportBtn");

  if (out) out.innerHTML = '<div class="empty-placeholder" style="color: var(--primary);">Đang kết nối AI và tạo bản giải thích lâm sàng...</div>';
  if (draftBadge) {
    draftBadge.className = "badge badge-warn";
    draftBadge.textContent = "Đang tạo bản nháp...";
  }

  let sentenceBuffer = "";
  let fullAccumulatedText = "";

  const flushSentences = (force = false) => {
    if (force) {
      if (sentenceBuffer) {
        fullAccumulatedText += sentenceBuffer;
        if (out) out.innerHTML = formatMarkdown(fullAccumulatedText);
        sentenceBuffer = "";
      }
      return;
    }
    const match = sentenceBuffer.match(/^([\s\S]*?[.!?\n]+)(\s*[\s\S]*)$/);
    if (match) {
      fullAccumulatedText += match[1];
      if (out) out.innerHTML = formatMarkdown(fullAccumulatedText);
      sentenceBuffer = match[2];
    }
  };

  const res = await fetch(`${getApiBase()}/api/v1/explain/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) throw new Error(`Stream HTTP ${res.status}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let rawSse = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    rawSse += decoder.decode(value, { stream: true });
    const events = rawSse.split("\n\n");
    rawSse = events.pop() || "";

    for (const block of events) {
      const dataLine = block.split("\n").find((l) => l.startsWith("data:"));
      if (!dataLine) continue;
      const evt = JSON.parse(dataLine.slice(5).trim());
      const evtName = evt.event || evt.type;
      const evtData = evt.data || evt;

      if (evtName === "meta") {
        if (evtData.generation_mode && modeBadge) {
          modeBadge.textContent = evtData.generation_mode === "cloud:gemini" ? "Gemini Cloud" : evtData.generation_mode;
          modeBadge.className = "badge badge-success";
        }
        if (evtData.citations) renderCitations(evtData.citations);
      } else if (evtName === "chunk" || evtName === "token") {
        sentenceBuffer += evtData.text || evtData.content || evtData.delta || "";
        flushSentences(false);
      } else if (evtName === "citations") {
        renderCitations(evtData.citations || []);
      } else if (evtName === "done") {
        flushSentences(true);
        const finalText = evtData.full_text || evtData.explanation_markdown;
        if (finalText && out) {
          out.innerHTML = formatMarkdown(finalText);
        }
        if (evtData.citations) renderCitations(evtData.citations);

        const genMode = evtData.generation_mode || payload.explanation_mode;
        if (modeBadge) {
          modeBadge.textContent = genMode === "cloud:gemini" ? "Gemini Cloud" : genMode;
          modeBadge.className = "badge badge-success";
        }

        const isValid = evtData.is_valid_validation !== false && evtData.is_valid !== false;
        if (draftBadge) {
          draftBadge.className = isValid ? "badge badge-success" : "badge badge-danger";
          draftBadge.textContent = isValid ? "Đã xác thực" : "Cảnh báo hậu kiểm";
        }

        if (toggleBtn) {
          toggleBtn.style.display = "inline-flex";
          toggleBtn.textContent = "Thu gọn";
          isReportExpanded = true;
          if (out) out.className = "explanation-body natural-expand";
        }
      } else if (evtName === "error") {
        throw new Error(evtData.message || "Lỗi stream");
      }
    }
  }
  flushSentences(true);
}

// Toggle Thu gọn / Xem đầy đủ báo cáo
function toggleReportExpand() {
  const out = el("explanationOutput");
  const toggleBtn = el("toggleExpandReportBtn");
  if (!out || !toggleBtn) return;

  isReportExpanded = !isReportExpanded;
  if (isReportExpanded) {
    out.className = "explanation-body natural-expand";
    toggleBtn.textContent = "Thu gọn";
  } else {
    out.className = "explanation-body collapsed-report";
    toggleBtn.textContent = "Xem đầy đủ";
  }
}

// ==========================================================================
// RUN FULL PATIENT ANALYSIS (CỘT TRÁI -> TAB TỔNG QUAN & TAB GIẢI THÍCH)
// ==========================================================================
async function runAnalysis() {
  if (analysisController) analysisController.abort();
  analysisController = new AbortController();
  currentAnalysisId = crypto.randomUUID ? crypto.randomUUID() : `ana-${Date.now()}`;

  // Reset cuộc hội thoại chat cũ khi bắt đầu ca bệnh mới
  clearChat(false);

  el("runAnalysisBtn").disabled = true;
  el("cancelAnalysisBtn").disabled = false;
  el("chatInput").disabled = true;
  el("sendChatBtn").disabled = true;

  const payload = collectPayload(null);
  currentPatientPayload = { ...payload };

  try {
    const analyzeRes = await fetch(`${getApiBase()}/api/v1/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: analysisController.signal,
    });
    if (!analyzeRes.ok) throw new Error(`Analyze HTTP ${analyzeRes.status}`);
    const analyzeData = await analyzeRes.json();
    renderDiagnosisCard(analyzeData);

    // Stream báo cáo vào Tab 2
    await streamExplanation(payload, analysisController.signal);

    // Kích hoạt ô nhập chat độc lập
    el("chatInput").disabled = false;
    el("sendChatBtn").disabled = false;
    setText("chatEmptyPlaceholder", "Hệ thống đã sẵn sàng. Bạn có thể đặt câu hỏi hoặc chọn các câu hỏi gợi ý bên trên.");
  } catch (err) {
    if (err.name === "AbortError") {
      setText("draftIndicator", "Đã hủy bởi người dùng");
    } else {
      setText("draftIndicator", `Lỗi: ${err.message}`);
      setHtml("explanationOutput", `<div style="color: #991B1B; padding: 10px;">Lỗi khi phân tích: ${err.message}</div>`);
    }
  } finally {
    el("runAnalysisBtn").disabled = false;
    el("cancelAnalysisBtn").disabled = true;
  }
}

// ==========================================================================
// INDEPENDENT FOLLOW-UP CHATBOX CONTROLLER (HIGHEST PRIORITY)
// Tách biệt hoàn toàn DOM container & state; không chạy lại phân tích
// ==========================================================================
function clearChat(showNotice = true) {
  if (chatController) chatController.abort();
  chatMessages = [];
  const container = el("chatMessagesContainer");
  if (container) {
    container.innerHTML = `
      <div id="chatEmptyPlaceholder" class="chat-empty-state">
        ${currentPatientPayload ? 'Bạn có thể đặt câu hỏi hoặc chọn các câu hỏi gợi ý bên trên.' : 'Phân tích ca bệnh để bắt đầu trao đổi chi tiết cùng trợ lý lâm sàng.'}
      </div>
    `;
  }
  const stopBtn = el("stopChatBtn");
  if (stopBtn) stopBtn.style.display = "none";
  if (showNotice && currentPatientPayload) {
    setText("chatEmptyPlaceholder", "Đã xóa lịch sử trao đổi. Bạn có thể đặt câu hỏi mới.");
  }
}

function appendUserBubble(text) {
  const container = el("chatMessagesContainer");
  const placeholder = el("chatEmptyPlaceholder");
  if (placeholder) placeholder.style.display = "none";

  const bubble = document.createElement("div");
  bubble.className = "chat-bubble user";
  bubble.innerHTML = `
    <div class="chat-bubble-header">Bác sĩ / Người nghiên cứu</div>
    <div class="chat-bubble-content">${text}</div>
  `;
  container.appendChild(bubble);
  container.scrollTop = container.scrollHeight;
}

function createAssistantBubble(bubbleId) {
  const container = el("chatMessagesContainer");
  const bubble = document.createElement("div");
  bubble.className = "chat-bubble assistant";
  bubble.id = bubbleId;
  bubble.innerHTML = `
    <div class="chat-bubble-header">Trợ lý Lâm sàng (Gemini CDSS)</div>
    <div class="chat-bubble-content">
      <span class="bubble-text"></span>
      <span class="typing-cursor"></span>
    </div>
    <div class="chat-bubble-footer" style="display: none;">
      <button class="chat-action-btn copy-btn" type="button" title="Sao chép nội dung">Sao chép câu trả lời</button>
    </div>
  `;
  container.appendChild(bubble);
  container.scrollTop = container.scrollHeight;
  return bubble;
}

async function sendChatMessage(questionText) {
  const q = (questionText || el("chatInput")?.value || "").trim();
  if (!q) return;

  if (!currentPatientPayload) {
    alert("Vui lòng phân tích ca bệnh trước khi đặt câu hỏi trao đổi.");
    return;
  }

  // Khóa form chat trong khi đang gửi
  el("chatInput").value = "";
  el("chatInput").disabled = true;
  el("sendChatBtn").disabled = true;
  const stopBtn = el("stopChatBtn");
  if (stopBtn) stopBtn.style.display = "inline-flex";

  appendUserBubble(q);

  const assistantBubbleId = `asst-bubble-${Date.now()}`;
  const assistantBubble = createAssistantBubble(assistantBubbleId);
  const textSpan = assistantBubble.querySelector(".bubble-text");
  const cursorSpan = assistantBubble.querySelector(".typing-cursor");
  const footerDiv = assistantBubble.querySelector(".chat-bubble-footer");
  const copyBtn = assistantBubble.querySelector(".copy-btn");

  if (chatController) chatController.abort();
  chatController = new AbortController();

  // Lấy lịch sử hội thoại gần nhất (role & content)
  const historyPayload = chatMessages.map((m) => ({
    role: m.role,
    content: m.text,
  }));

  // Tạo payload câu hỏi follow-up: tái sử dụng thông số ca bệnh hiện tại, KHÔNG gọi lại analyze
  const followUpPayload = {
    ...currentPatientPayload,
    user_question: q,
    chat_history: historyPayload,
  };

  let accumulatedResponse = "";

  try {
    const res = await fetch(`${getApiBase()}/api/v1/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(followUpPayload),
      signal: chatController.signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let rawSse = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      rawSse += decoder.decode(value, { stream: true });
      const events = rawSse.split("\n\n");
      rawSse = events.pop() || "";

      for (const block of events) {
        const dataLine = block.split("\n").find((l) => l.startsWith("data:"));
        if (!dataLine) continue;
        const evt = JSON.parse(dataLine.slice(5).trim());
        const evtName = evt.event || evt.type;
        const evtData = evt.data || evt;

        if (evtName === "chunk" || evtName === "token") {
          accumulatedResponse += evtData.text || evtData.content || evtData.delta || "";
          if (textSpan) textSpan.innerHTML = formatMarkdown(accumulatedResponse);
          const container = el("chatMessagesContainer");
          if (container) container.scrollTop = container.scrollHeight;
        } else if (evtName === "done") {
          const finalText = evtData.full_text || evtData.explanation_markdown;
          if (finalText) accumulatedResponse = finalText;
          if (textSpan) textSpan.innerHTML = formatMarkdown(accumulatedResponse);
        }
      }
    }

    if (cursorSpan) cursorSpan.style.display = "none";
    if (footerDiv) footerDiv.style.display = "flex";

    // Xử lý nút sao chép
    if (copyBtn) {
      copyBtn.onclick = () => {
        navigator.clipboard.writeText(accumulatedResponse).then(() => {
          copyBtn.textContent = "Đã sao chép!";
          setTimeout(() => { copyBtn.textContent = "Sao chép câu trả lời"; }, 2000);
        });
      };
    }

    chatMessages.push({ role: "user", text: q });
    chatMessages.push({ role: "assistant", text: accumulatedResponse });
  } catch (err) {
    if (cursorSpan) cursorSpan.style.display = "none";
    if (err.name === "AbortError") {
      if (textSpan) textSpan.innerHTML += '<em style="color: var(--text-dim);"><br/>[Đã dừng phản hồi bởi người dùng]</em>';
    } else {
      if (textSpan) textSpan.innerHTML = `<span style="color: #991B1B;">Lỗi khi kết nối trả lời: ${err.message}</span>`;
    }
  } finally {
    el("chatInput").disabled = false;
    el("sendChatBtn").disabled = false;
    el("chatInput").focus();
    if (stopBtn) stopBtn.style.display = "none";
  }
}

// ==========================================================================
// EVENT LISTENERS INITIALIZATION
// ==========================================================================
function initEvents() {
  // Tabs
  initTabs();

  // Nạp ca mẫu
  el("sampleCaseSelect")?.addEventListener("change", (e) => applySampleCase(e.target.value));

  // Kiểm tra Health
  el("checkHealthBtn")?.addEventListener("click", checkHealth);

  // Nút Hủy phân tích
  el("cancelAnalysisBtn")?.addEventListener("click", () => analysisController && analysisController.abort());

  // Form phân tích ca bệnh
  el("patientForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    runAnalysis();
  });

  // Nút Thu gọn / Mở rộng báo cáo
  el("toggleExpandReportBtn")?.addEventListener("click", toggleReportExpand);

  // Chat Form
  el("chatForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    sendChatMessage();
  });

  // Nút Xóa hội thoại
  el("clearChatBtn")?.addEventListener("click", () => clearChat(true));

  // Nút Dừng phản hồi chat
  el("stopChatBtn")?.addEventListener("click", () => {
    if (chatController) chatController.abort();
  });

  // Quick Question Pills
  document.querySelectorAll(".quick-q-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      const q = pill.textContent.trim();
      if (el("chatInput").disabled) {
        alert("Vui lòng nhấn 'Phân tích ca bệnh' trước khi hỏi câu hỏi bổ sung.");
        return;
      }
      el("chatInput").value = q;
      sendChatMessage(q);
    });
  });
}

// Initialize on load
initEvents();
checkHealth();
