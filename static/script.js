const state = {
  providers: [],
  provider: 'gemini_sdk',
  model: 'gemini-2.5-flash',
  history: [],
  busy: false,
  theme: localStorage.getItem('aurachat-theme-v2') || 'gemini',
  tokens: { prompt: 0, completion: 0, total: 0 },
};

const el = {
  tokenSummary: document.getElementById('tokenSummary'),
  themeToggleBtn: document.getElementById('themeToggleBtn'),
  clearBtn: document.getElementById('clearBtn'),
  messages: document.getElementById('messages'),
  welcomeHero: document.getElementById('welcomeHero'),
  chatForm: document.getElementById('chatForm'),
  promptInput: document.getElementById('promptInput'),
  sendBtn: document.getElementById('sendBtn'),
  statusHint: document.getElementById('statusHint'),
  modelPickerBtn: document.getElementById('modelPickerBtn'),
  modelPopover: document.getElementById('modelPopover'),
  pickerDot: document.getElementById('pickerDot'),
  pickerLabel: document.getElementById('pickerLabel'),
  settingsModal: document.getElementById('settingsModal'),
  closeSettingsBtn: document.getElementById('closeSettingsBtn'),
  cancelSettingsBtn: document.getElementById('cancelSettingsBtn'),
  saveSettingsBtn: document.getElementById('saveSettingsBtn'),
  geminiKeyInput: document.getElementById('geminiKeyInput'),
  hfTokenInput: document.getElementById('hfTokenInput'),
  saveEnvCheckbox: document.getElementById('saveEnvCheckbox'),
  geminiKeyBadge: document.getElementById('geminiKeyBadge'),
  hfKeyBadge: document.getElementById('hfKeyBadge'),
  toast: document.getElementById('toast'),
};

function showToast(text) {
  el.toast.textContent = text;
  el.toast.classList.add('show');
  clearTimeout(el.toast._timer);
  el.toast._timer = setTimeout(() => el.toast.classList.remove('show'), 2400);
}

function applyTheme(theme) {
  const valid = theme === 'gemini-light' ? 'gemini-light' : 'gemini';
  state.theme = valid;
  document.documentElement.setAttribute('data-theme', valid);
  localStorage.setItem('aurachat-theme-v2', valid);
  el.themeToggleBtn.textContent = valid === 'gemini' ? 'Light' : 'Dark';
}

function getAssistantAvatarSvg() {
  return `
    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
      <path fill="url(#geminiSparkGrad)" d="M12 2C12.8 7.6 16.4 11.2 22 12C16.4 12.8 12.8 16.4 12 22C11.2 16.4 7.6 12.8 2 12C7.6 11.2 11.2 7.6 12 2Z" />
    </svg>
  `;
}

function updateSessionTokens(usage) {
  if (!usage) return;
  const promptTok = Number(usage.prompt_tokens || 0);
  const compTok = Number(usage.completion_tokens || 0);
  const totalTok = Number(usage.total_tokens || (promptTok + compTok));
  state.tokens.prompt += promptTok;
  state.tokens.completion += compTok;
  state.tokens.total += totalTok;
  renderTokenPill();
}

function renderTokenPill() {
  el.tokenSummary.textContent =
    `Tokens: ${state.tokens.total} (In ${state.tokens.prompt} · Out ${state.tokens.completion})`;
}

function escapeHtml(text) {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function renderMarkdown(rawText) {
  const codeBlocks = [];
  let text = rawText.replace(/\r\n/g, '\n');

  text = text.replace(/```([a-zA-Z0-9_-]*)[ \t]*\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push({ lang: lang || 'code', code: code.replace(/\n$/, '') });
    return `@@CODE_BLOCK_${idx}@@`;
  });

  let safe = escapeHtml(text);

  safe = safe.replace(/`([^`\n]+)`/g, '<code class="inline-code">$1</code>');
  safe = safe.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  safe = safe.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
  safe = safe.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

  const lines = safe.split('\n');
  const out = [];
  let inList = null;

  function closeList() {
    if (inList) {
      out.push(inList === 'ul' ? '</ul>' : '</ol>');
      inList = null;
    }
  }

  for (const line of lines) {
    if (/^@@CODE_BLOCK_(\d+)@@$/.test(line.trim())) {
      closeList();
      out.push(line.trim());
    } else if (/^###\s+(.+)/.test(line)) {
      closeList();
      out.push(`<h3>${line.replace(/^###\s+/, '')}</h3>`);
    } else if (/^##\s+(.+)/.test(line)) {
      closeList();
      out.push(`<h2>${line.replace(/^##\s+/, '')}</h2>`);
    } else if (/^#\s+(.+)/.test(line)) {
      closeList();
      out.push(`<h1>${line.replace(/^#\s+/, '')}</h1>`);
    } else if (/^&gt;\s?(.*)/.test(line)) {
      closeList();
      out.push(`<blockquote>${line.replace(/^&gt;\s?/, '')}</blockquote>`);
    } else if (/^\s*[-*]\s+(.+)/.test(line)) {
      if (inList !== 'ul') {
        closeList();
        inList = 'ul';
        out.push('<ul>');
      }
      out.push(`<li>${line.replace(/^\s*[-*]\s+/, '')}</li>`);
    } else if (/^\s*\d+\.\s+(.+)/.test(line)) {
      if (inList !== 'ol') {
        closeList();
        inList = 'ol';
        out.push('<ol>');
      }
      out.push(`<li>${line.replace(/^\s*\d+\.\s+/, '')}</li>`);
    } else if (!line.trim()) {
      closeList();
    } else {
      closeList();
      out.push(`<p>${line}</p>`);
    }
  }
  closeList();

  let html = out.join('');
  html = html.replace(/@@CODE_BLOCK_(\d+)@@/g, (_, idxStr) => {
    const block = codeBlocks[Number(idxStr)];
    if (!block) return '';
    return (
      `<div class="code-card">` +
        `<div class="code-card-head">` +
          `<span>${escapeHtml(block.lang)}</span>` +
          `<button type="button" class="copy-code-btn" data-code-idx="${idxStr}">Copy</button>` +
        `</div>` +
        `<pre><code>${escapeHtml(block.code)}</code></pre>` +
      `</div>`
    );
  });

  return { html, codeBlocks };
}

function getActiveProviderObj() {
  return state.providers.find(p => p.id === state.provider) || null;
}

function updatePickerButton() {
  const p = getActiveProviderObj();
  if (!p) return;
  el.pickerDot.className = `status-dot${p.configured ? ' ready' : ''}`;
  el.pickerLabel.textContent = `${state.model} · ${p.name}`;
}

function renderModelPopover() {
  el.modelPopover.innerHTML = '';
  for (const p of state.providers) {
    const title = document.createElement('div');
    title.className = 'popover-group-title';
    title.innerHTML = `
      <span>${escapeHtml(p.name)}</span>
      <span style="color:${p.configured ? 'var(--ok-color)' : 'var(--warn-color)'}">
        ${p.configured ? 'Ready' : 'Needs key'}
      </span>
    `;
    el.modelPopover.appendChild(title);

    for (const m of p.models) {
      const opt = document.createElement('button');
      opt.type = 'button';
      const isSelected = p.id === state.provider && m === state.model;
      opt.className = `popover-option${isSelected ? ' active' : ''}`;
      opt.innerHTML = `<span>${escapeHtml(m)}</span>${isSelected ? '<span>✓</span>' : ''}`;
      opt.addEventListener('click', () => {
        state.provider = p.id;
        state.model = m;
        updatePickerButton();
        renderModelPopover();
        closeModelPopover();
      });
      el.modelPopover.appendChild(opt);
    }
  }
}

function toggleModelPopover() {
  const open = el.modelPopover.classList.toggle('open');
  el.modelPickerBtn.setAttribute('aria-expanded', String(open));
}

function closeModelPopover() {
  el.modelPopover.classList.remove('open');
  el.modelPickerBtn.setAttribute('aria-expanded', 'false');
}

async function refreshStatus(preferRecommended = false) {
  const res = await fetch('/api/status');
  const data = await res.json();
  state.providers = data.providers || [];
  if (preferRecommended && data.recommended_provider) {
    state.provider = data.recommended_provider;
    const activeP = getActiveProviderObj();
    if (activeP) state.model = activeP.default_model;
  }
  updatePickerButton();
  renderModelPopover();

  const gem = state.providers.find(p => p.id === 'gemini_sdk');
  const hf = state.providers.find(p => p.id === 'huggingface');
  el.geminiKeyBadge.textContent = gem && gem.configured ? 'Configured' : 'Not set';
  el.hfKeyBadge.textContent = hf && hf.configured ? 'Configured' : 'Not set';
}

function appendMessage({ role, content, providerName = '', model = '', latencyMs = null, usage = null, isError = false, showKeyActions = false }) {
  if (el.welcomeHero) el.welcomeHero.style.display = 'none';

  const row = document.createElement('div');
  row.className = `msg-row ${role === 'user' ? 'user' : 'assistant'}${isError ? ' error' : ''}`;

  const avatar = document.createElement('div');
  avatar.className = `avatar ${role === 'user' ? 'user' : 'assistant'}`;
  if (role === 'user') {
    avatar.textContent = 'You';
  } else {
    avatar.innerHTML = getAssistantAvatarSvg();
  }

  const wrap = document.createElement('div');
  wrap.className = 'bubble-wrap';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  if (role === 'user') {
    bubble.textContent = content;
  } else {
    const rendered = renderMarkdown(content);
    bubble.innerHTML = rendered.html || escapeHtml(content);
    bubble.querySelectorAll('.copy-code-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset.codeIdx);
        navigator.clipboard?.writeText(rendered.codeBlocks[idx].code);
        btn.textContent = 'Copied!';
        setTimeout(() => { btn.textContent = 'Copy'; }, 1400);
      });
    });

    if (showKeyActions) {
      const actions = document.createElement('div');
      actions.style.cssText = 'display:flex; gap:8px; margin-top:10px; flex-wrap:wrap;';
      const openBtn = document.createElement('button');
      openBtn.type = 'button';
      openBtn.className = 'btn btn-primary';
      openBtn.textContent = 'Add API Key';
      openBtn.onclick = () => openSettings();
      actions.append(openBtn);
      bubble.appendChild(actions);
    }
  }

  wrap.appendChild(bubble);

  if (role !== 'user' && !isError) {
    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    const parts = [];
    if (providerName) parts.push(`<span>${escapeHtml(providerName)}</span>`);
    if (model) parts.push(`<span>· ${escapeHtml(model)}</span>`);
    if (latencyMs !== null) parts.push(`<span>· ${latencyMs} ms</span>`);

    if (usage) {
      const inTok = Number(usage.prompt_tokens || 0);
      const outTok = Number(usage.completion_tokens || 0);
      const totTok = Number(usage.total_tokens || (inTok + outTok));
      if (totTok > 0) {
        parts.push(`<span class="meta-token-tag">In ${inTok} · Out ${outTok} · ${totTok} tok</span>`);
      }
    }

    meta.innerHTML = parts.join(' ');

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'meta-action';
    copyBtn.textContent = 'Copy';
    copyBtn.onclick = () => {
      navigator.clipboard?.writeText(content);
      showToast('Reply copied');
    };
    meta.appendChild(copyBtn);
    wrap.appendChild(meta);
  }

  row.append(avatar, wrap);
  el.messages.appendChild(row);
  el.messages.scrollTop = el.messages.scrollHeight;
  return row;
}

function appendTyping() {
  if (el.welcomeHero) el.welcomeHero.style.display = 'none';
  const p = getActiveProviderObj();
  const row = document.createElement('div');
  row.className = 'msg-row assistant';
  row.innerHTML = `
    <div class="avatar assistant thinking">${getAssistantAvatarSvg()}</div>
    <div class="bubble-wrap">
      <div class="bubble">
        <div class="typing-dots"><span></span><span></span><span></span></div>
      </div>
      <div class="msg-meta">Thinking with ${escapeHtml(state.model)} (${escapeHtml(p ? p.name : state.provider)})...</div>
    </div>
  `;
  el.messages.appendChild(row);
  el.messages.scrollTop = el.messages.scrollHeight;
  return row;
}

async function sendMessage(textOverride = null) {
  if (state.busy) return;
  const text = (textOverride !== null ? textOverride : el.promptInput.value).trim();
  if (!text) return;

  closeModelPopover();
  state.busy = true;
  el.sendBtn.disabled = true;
  el.statusHint.textContent = 'Generating...';
  if (textOverride === null) {
    el.promptInput.value = '';
    el.promptInput.style.height = 'auto';
  }

  appendMessage({ role: 'user', content: text });
  const typingRow = appendTyping();

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        provider: state.provider,
        model: state.model,
        message: text,
        history: state.history.slice(-16),
      }),
    });
    const data = await res.json();
    typingRow.remove();

    if (!res.ok || data.error) {
      const errMsg = data.error || `Request failed (${res.status})`;
      const missingKey = /not configured|api_key|hf_token/i.test(errMsg);
      appendMessage({
        role: 'assistant',
        content: `**Error:** ${errMsg}`,
        isError: true,
        showKeyActions: missingKey,
      });
    } else {
      state.history.push({ role: 'user', content: text });
      state.history.push({ role: 'assistant', content: data.reply });
      updateSessionTokens(data.usage);
      const p = getActiveProviderObj();
      appendMessage({
        role: 'assistant',
        content: data.reply,
        providerName: p ? p.name : data.provider,
        model: data.model,
        latencyMs: data.latency_ms,
        usage: data.usage,
      });
    }
  } catch (err) {
    typingRow.remove();
    appendMessage({
      role: 'assistant',
      content: `**Connection error:** ${err.message}`,
      isError: true,
    });
  } finally {
    state.busy = false;
    el.sendBtn.disabled = false;
    el.statusHint.textContent = 'Enter to send';
    el.promptInput.focus();
  }
}

function clearChat() {
  state.history = [];
  state.tokens = { prompt: 0, completion: 0, total: 0 };
  renderTokenPill();
  el.messages.innerHTML = '';
  el.messages.appendChild(el.welcomeHero);
  el.welcomeHero.style.display = 'block';
  showToast('Started a new chat');
}

function openSettings() {
  el.settingsModal.classList.add('open');
}

function closeSettings() {
  el.settingsModal.classList.remove('open');
}

async function saveSettings() {
  const payload = {
    gemini_api_key: el.geminiKeyInput.value,
    hf_token: el.hfTokenInput.value,
    save_to_env: el.saveEnvCheckbox.checked,
  };
  const res = await fetch('/api/settings', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || 'Could not update settings');
    return;
  }
  state.providers = data.providers || state.providers;
  updatePickerButton();
  renderModelPopover();
  const gem = state.providers.find(p => p.id === 'gemini_sdk');
  const hf = state.providers.find(p => p.id === 'huggingface');
  el.geminiKeyBadge.textContent = gem && gem.configured ? 'Configured' : 'Not set';
  el.hfKeyBadge.textContent = hf && hf.configured ? 'Configured' : 'Not set';
  el.geminiKeyInput.value = '';
  el.hfTokenInput.value = '';
  closeSettings();
  showToast('API settings updated');
}

// Event wiring
applyTheme(state.theme);
el.themeToggleBtn.addEventListener('click', () => {
  applyTheme(state.theme === 'gemini' ? 'gemini-light' : 'gemini');
});

el.modelPickerBtn.addEventListener('click', e => {
  e.stopPropagation();
  toggleModelPopover();
});

document.addEventListener('click', e => {
  if (!el.modelPopover.contains(e.target) && e.target !== el.modelPickerBtn) {
    closeModelPopover();
  }
});

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    closeModelPopover();
    closeSettings();
  }
});

el.chatForm.addEventListener('submit', e => {
  e.preventDefault();
  sendMessage();
});

el.promptInput.addEventListener('input', () => {
  el.promptInput.style.height = 'auto';
  el.promptInput.style.height = Math.min(el.promptInput.scrollHeight, 160) + 'px';
});

el.promptInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

el.clearBtn.addEventListener('click', clearChat);
el.closeSettingsBtn.addEventListener('click', closeSettings);
el.cancelSettingsBtn.addEventListener('click', closeSettings);
el.saveSettingsBtn.addEventListener('click', saveSettings);
el.settingsModal.addEventListener('click', e => {
  if (e.target === el.settingsModal) closeSettings();
});

refreshStatus(true);
