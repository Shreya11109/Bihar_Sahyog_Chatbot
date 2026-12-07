'use strict';

/* =====================================================================
   BIHAR SAHYOG AI ASSISTANT — FRONTEND APPLICATION
   Vanilla JS, no build step. Talks to the existing Flask RAG backend
   at POST /api/chat and renders every field the backend returns
   (answer, matched_question, confidence, language, is_confident,
   is_small_talk, needs_clarification, clarification_options).
   Nothing about chatbot logic is hardcoded here — this file only
   renders whatever the backend decides.
===================================================================== */

/* ------------------------------------------------------------------ *
 * 1. CONFIG
 * ------------------------------------------------------------------ */
const CONFIG = {
  apiEndpoint: '/api/chat',       // adjust if the Flask app is served from a different origin
  requestTimeoutMs: 30000,
  storageKeys: {
    theme: 'bsa_theme_preference'
  }
};

// Example prompts shown on the welcome screen (mixed EN / HI / Hinglish,
// as requested in the brief). Purely UI seed data — no chatbot logic.
const SUGGESTIONS = [
  { icon: 'user-plus', text: 'How can I register?' },
  { icon: 'user-plus', text: 'Registration kaise kare?' },
  { icon: 'flag', text: 'How do I file a complaint?' },
  { icon: 'search', text: 'Track complaint status' },
  { icon: 'lock', text: 'Forgot password' },
  { icon: 'file', text: 'Required documents' },
  { icon: 'phone', text: 'Helpline' }
];

const SUGGESTION_ICONS = {
  'user-plus': '<path d="M11 12a4 4 0 1 0-4-4 4 4 0 0 0 4 4Z"/><path d="M3 20a8 8 0 0 1 16 0"/><path d="M19 8v6M22 11h-6"/>',
  'flag': '<path d="M5 21V4"/><path d="M5 4h13l-3 4 3 4H5"/>',
  'search': '<circle cx="10.5" cy="10.5" r="6.5"/><path d="M20 20l-4.8-4.8"/>',
  'lock': '<rect x="5" y="10.5" width="14" height="9" rx="2"/><path d="M8 10.5V7a4 4 0 0 1 8 0v3.5"/>',
  'file': '<path d="M7 3h7l5 5v13H7z"/><path d="M14 3v5h5"/>',
  'phone': '<path d="M5.5 4h3l1.6 4.2-2 1.6a12.6 12.6 0 0 0 6 6l1.6-2L20 15.5v3a1.5 1.5 0 0 1-1.6 1.5A15.5 15.5 0 0 1 4 5.6 1.5 1.5 0 0 1 5.5 4Z"/>'
};

/* ------------------------------------------------------------------ *
 * 2. STATE
 * ------------------------------------------------------------------ */
const state = {
  messages: [],          // { role: 'user'|'bot', text, timestamp, meta }
  isWaiting: false,
  lastFailedMessage: null
};

/* ------------------------------------------------------------------ *
 * 3. DOM REFERENCES
 * ------------------------------------------------------------------ */
const dom = {
  themeToggle: document.getElementById('themeToggle'),
  chatScroll: document.getElementById('chatScroll'),
  welcomeScreen: document.getElementById('welcomeScreen'),
  suggestionGrid: document.getElementById('suggestionGrid'),
  messageList: document.getElementById('messageList'),
  typingRow: document.getElementById('typingRow'),
  errorBanner: document.getElementById('errorBanner'),
  retryButton: document.getElementById('retryButton'),
  composerForm: document.getElementById('composerForm'),
  composerInput: document.getElementById('composerInput'),
  sendButton: document.getElementById('sendButton'),
  exportChatBtn: document.getElementById('exportChatBtn'),
  clearChatBtn: document.getElementById('clearChatBtn'),
  tplUserMessage: document.getElementById('tpl-user-message'),
  tplBotMessage: document.getElementById('tpl-bot-message')
};

/* ------------------------------------------------------------------ *
 * 4. THEME (light / dark, persisted locally)
 * ------------------------------------------------------------------ */
function initTheme() {
  const saved = localStorage.getItem(CONFIG.storageKeys.theme);
  const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  const theme = saved || (prefersDark ? 'dark' : 'light');
  applyTheme(theme);
}

function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  dom.themeToggle.setAttribute('aria-pressed', String(theme === 'dark'));
  dom.themeToggle.setAttribute('aria-label', theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode');
  localStorage.setItem(CONFIG.storageKeys.theme, theme);
}

function toggleTheme() {
  const current = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
  applyTheme(current === 'dark' ? 'light' : 'dark');
}

/* ------------------------------------------------------------------ *
 * 5. WELCOME SUGGESTIONS
 * ------------------------------------------------------------------ */
function renderSuggestions() {
  dom.suggestionGrid.innerHTML = '';
  SUGGESTIONS.forEach((s) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'suggestion-card';
    btn.innerHTML = `
      <span class="suggestion-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8">${SUGGESTION_ICONS[s.icon] || ''}</svg>
      </span>
      <span>${escapeHtml(s.text)}</span>
    `;
    btn.addEventListener('click', () => submitMessage(s.text));
    dom.suggestionGrid.appendChild(btn);
  });
}

function hideWelcomeScreen() {
  if (!dom.welcomeScreen.hidden) {
    dom.welcomeScreen.classList.add('is-leaving');
    dom.welcomeScreen.hidden = true;
  }
}

/* ------------------------------------------------------------------ *
 * 6. RENDERING — user & bot messages
 * ------------------------------------------------------------------ */
function appendUserMessage(text) {
  const node = dom.tplUserMessage.content.cloneNode(true);
  node.querySelector('.msg-text').textContent = text;
  node.querySelector('.msg-time').textContent = formatTime(new Date());
  dom.messageList.appendChild(node);
  scrollToBottom();
}

/**
 * Renders a bot message using every field the backend can send:
 * answer, matched_question, confidence, language, is_confident,
 * is_small_talk, needs_clarification, clarification_options.
 */
function appendBotMessage(data) {
  const node = dom.tplBotMessage.content.cloneNode(true);
  const row = node.querySelector('.msg-row');
  const textEl = node.querySelector('.msg-text');
  const timeEl = node.querySelector('.msg-time');
  const badgeRow = node.querySelector('.badge-row');
  const chipsWrap = node.querySelector('.clarify-chips');
  const detailsToggle = node.querySelector('.details-toggle');
  const detailsPanel = node.querySelector('.msg-details');

  textEl.textContent = data.answer || '';
  timeEl.textContent = formatTime(new Date());

  // --- badges: confidence + language (skip badges for pure small talk) ---
  if (!data.is_small_talk) {
    if (data.is_confident) {
      badgeRow.appendChild(makeBadge('confident', '🟢 High confidence'));
    } else {
      badgeRow.appendChild(makeBadge('assisted', '🟡 AI assisted'));
    }
  }
  const langBadge = languageBadge(data.language);
  if (langBadge) badgeRow.appendChild(makeBadge('lang', langBadge));

  // --- clarification chips (works for any number of options) ---
  const options = Array.isArray(data.clarification_options) ? data.clarification_options : [];
  if (data.needs_clarification && options.length > 0) {
    chipsWrap.hidden = false;
    options.forEach((opt) => {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'clarify-chip';
      chip.textContent = opt;
      chip.addEventListener('click', () => submitMessage(opt));
      chipsWrap.appendChild(chip);
    });
  }

  // --- optional "View details" (matched FAQ + confidence %), hidden by default ---
  const hasDetails = data.matched_question || typeof data.confidence === 'number';
  if (hasDetails) {
    detailsToggle.hidden = false;
    const confidencePct = typeof data.confidence === 'number'
      ? `${Math.round(data.confidence * 100)}%`
      : '—';
    detailsPanel.innerHTML = `
      <div><dt>Matched FAQ:</dt><dd>${escapeHtml(data.matched_question || '—')}</dd></div>
      <div><dt>Confidence:</dt><dd>${confidencePct}</dd></div>
    `;
    detailsToggle.addEventListener('click', () => {
      const isOpen = !detailsPanel.hidden;
      detailsPanel.hidden = isOpen;
      detailsToggle.textContent = isOpen ? 'View details' : 'Hide details';
    });
  }

  dom.messageList.appendChild(node);
  scrollToBottom();
  return row;
}

function makeBadge(kind, label) {
  const span = document.createElement('span');
  span.className = `badge badge--${kind}`;
  span.textContent = label;
  return span;
}

function languageBadge(langCode) {
  const map = {
    en: '🇬🇧 English',
    hi: '🇮🇳 हिन्दी',
    hinglish: '🌐 Hinglish'
  };
  if (!langCode) return null;
  return map[langCode.toLowerCase()] || null;
}

/* ------------------------------------------------------------------ *
 * 7. TYPING INDICATOR
 * ------------------------------------------------------------------ */
function showTyping() {
  dom.typingRow.hidden = false;
  scrollToBottom();
}
function hideTyping() {
  dom.typingRow.hidden = true;
}

/* ------------------------------------------------------------------ *
 * 8. ERROR BANNER
 * ------------------------------------------------------------------ */
function showError() {
  dom.errorBanner.hidden = false;
  scrollToBottom();
}
function hideError() {
  dom.errorBanner.hidden = true;
}

/* ------------------------------------------------------------------ *
 * 9. API CALL
 * ------------------------------------------------------------------ */
async function sendToBackend(message) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), CONFIG.requestTimeoutMs);

  try {
    const response = await fetch(CONFIG.apiEndpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }),
      signal: controller.signal
    });

    if (!response.ok) {
      throw new Error(`Backend responded with status ${response.status}`);
    }
    return await response.json();
  } finally {
    clearTimeout(timeout);
  }
}

/* ------------------------------------------------------------------ *
 * 10. MESSAGE FLOW (submit -> render -> API -> render)
 * ------------------------------------------------------------------ */
async function submitMessage(rawText) {
  const text = (rawText ?? dom.composerInput.value).trim();
  if (!text || state.isWaiting) return;

  hideWelcomeScreen();
  hideError();

  appendUserMessage(text);
  state.messages.push({ role: 'user', text, timestamp: new Date() });

  dom.composerInput.value = '';
  autoGrowTextarea();
  setComposerBusy(true);
  toggleUtilityButtons();
  showTyping();

  try {
    const data = await sendToBackend(text);
    hideTyping();
    appendBotMessage(data);
    state.messages.push({ role: 'bot', text: data.answer || '', timestamp: new Date(), meta: data });
    state.lastFailedMessage = null;
  } catch (err) {
    hideTyping();
    state.lastFailedMessage = text;
    showError();
  } finally {
    setComposerBusy(false);
    toggleUtilityButtons();
  }
}

function setComposerBusy(isBusy) {
  state.isWaiting = isBusy;
  dom.sendButton.disabled = isBusy;
  dom.composerInput.disabled = isBusy;
}

/* ------------------------------------------------------------------ *
 * 11. EXPORT / CLEAR CHAT
 * ------------------------------------------------------------------ */
function toggleUtilityButtons() {
  const hasMessages = state.messages.length > 0;
  dom.exportChatBtn.disabled = !hasMessages;
  dom.clearChatBtn.disabled = !hasMessages;
}

function exportChat() {
  if (state.messages.length === 0) return;
  const lines = state.messages.map((m) => {
    const who = m.role === 'user' ? 'You' : 'Bihar Sahyog AI Assistant';
    return `[${formatTime(m.timestamp)}] ${who}: ${m.text}`;
  });
  const blob = new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `bihar-sahyog-chat-${dateStamp()}.txt`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function clearChat() {
  if (state.messages.length === 0) return;
  const confirmed = window.confirm('Clear this conversation? This cannot be undone.');
  if (!confirmed) return;

  state.messages = [];
  state.lastFailedMessage = null;
  dom.messageList.innerHTML = '';
  hideError();
  hideTyping();
  dom.welcomeScreen.hidden = false;
  toggleUtilityButtons();
  dom.composerInput.focus();
}

/* ------------------------------------------------------------------ *
 * 12. UTILITIES
 * ------------------------------------------------------------------ */
function scrollToBottom() {
  requestAnimationFrame(() => {
    dom.chatScroll.scrollTop = dom.chatScroll.scrollHeight;
  });
}

function formatTime(date) {
  return date.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
}

function dateStamp() {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

function autoGrowTextarea() {
  dom.composerInput.style.height = 'auto';
  dom.composerInput.style.height = `${Math.min(dom.composerInput.scrollHeight, 140)}px`;
}

/* ------------------------------------------------------------------ *
 * 13. EVENT WIRING
 * ------------------------------------------------------------------ */
function bindEvents() {
  dom.themeToggle.addEventListener('click', toggleTheme);

  dom.composerForm.addEventListener('submit', (e) => {
    e.preventDefault();
    submitMessage();
  });

  dom.composerInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submitMessage();
    }
  });

  dom.composerInput.addEventListener('input', autoGrowTextarea);

  dom.retryButton.addEventListener('click', () => {
    hideError();
    if (state.lastFailedMessage) {
      const msg = state.lastFailedMessage;
      state.lastFailedMessage = null;
      submitMessage(msg);
    }
  });

  dom.exportChatBtn.addEventListener('click', exportChat);
  dom.clearChatBtn.addEventListener('click', clearChat);
}

/* ------------------------------------------------------------------ *
 * 14. INIT
 * ------------------------------------------------------------------ */
function init() {
  initTheme();
  renderSuggestions();
  bindEvents();
  toggleUtilityButtons();
  dom.composerInput.focus();
}

document.addEventListener('DOMContentLoaded', init);