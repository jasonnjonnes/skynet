const get = (id) => document.getElementById(id);
const thread = get('thread');
const message = get('message');
const savedChatKey = 'skynet-studio-session';

let sessions = [];
let active = null;
let connected = false;
let busy = false;
let navigation = 0;

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(result.error || 'Something went wrong.');
    error.status = response.status;
    throw error;
  }
  return result;
}

function notice(text) {
  get('notice').textContent = text;
  get('notice').hidden = !text;
}

function syncControls() {
  get('new-chat').disabled = busy || !connected;
  message.disabled = busy || !connected;
  get('send').disabled = busy || !connected || !message.value.trim();
}

function renderHistory() {
  get('chat-list').replaceChildren(...sessions.map((session) => {
    const button = document.createElement('button');
    button.className = 'chat-button';
    button.type = 'button';
    button.textContent = session.title;
    button.disabled = busy;
    if (active?.id === session.id) button.setAttribute('aria-current', 'true');
    button.addEventListener('click', () => openChat(session.id));
    return button;
  }));
}

function appendTurn(role, text) {
  const turn = document.createElement('article');
  turn.className = `turn ${role}`;
  turn.setAttribute('aria-label', role === 'user' ? 'You' : 'Serena');
  const content = document.createElement('p');
  content.textContent = text;
  turn.append(content);
  thread.append(turn);
}

function showPending() {
  const indicator = document.createElement('div');
  indicator.className = 'turn pending';
  indicator.setAttribute('role', 'status');
  const label = document.createElement('span');
  label.className = 'sr-only';
  label.textContent = 'Waiting for Serena’s reply';
  const dots = document.createElement('span');
  dots.setAttribute('aria-hidden', 'true');
  dots.textContent = '•••';
  indicator.append(label, dots);
  thread.append(indicator);
  get('chat').dataset.empty = 'false';
  thread.scrollTop = thread.scrollHeight;
}

function render() {
  thread.replaceChildren();
  for (const turn of active?.turns || []) {
    appendTurn('user', turn.message);
    if (turn.reply) appendTurn('serena', turn.reply);
  }
  get('chat').dataset.empty = String(!active?.turns.length);
  thread.scrollTop = thread.scrollHeight;
  renderHistory();
  syncControls();
}

async function openChat(id) {
  const attempt = ++navigation;
  try {
    const session = await api(`/api/sessions/${id}`);
    if (attempt !== navigation) return;
    active = session;
    localStorage.setItem(savedChatKey, id);
    message.value = '';
    notice('');
    render();
    message.focus();
  } catch (error) {
    if (attempt === navigation) notice(error.message);
  }
}

get('new-chat').addEventListener('click', () => {
  navigation += 1;
  active = null;
  localStorage.removeItem(savedChatKey);
  message.value = '';
  notice('');
  render();
  message.focus();
});

message.addEventListener('input', syncControls);
message.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!get('send').disabled) get('composer').requestSubmit();
  }
});

get('composer').addEventListener('submit', async (event) => {
  event.preventDefault();
  const text = message.value.trim();
  if (!connected || !text || busy) return;
  navigation += 1;
  busy = true;
  appendTurn('user', text);
  showPending();
  notice('');
  syncControls();
  renderHistory();

  try {
    if (!active) {
      const name = text.replace(/\s+/g, ' ');
      const title = name.length > 54 ? `${name.slice(0, 53).trimEnd()}…` : name;
      active = await api('/api/sessions', { title });
      sessions.unshift(active);
      localStorage.setItem(savedChatKey, active.id);
      renderHistory();
    }
    const result = await api(`/api/sessions/${active.id}/turns`, { message: text, turn: active.turn_count });
    active.turns.push(result);
    active.turn_count = result.turn_count;
    message.placeholder = 'Message Serena';
    message.value = '';
  } catch (error) {
    if (error.status === 409 && active) {
      try {
        active = await api(`/api/sessions/${active.id}`);
      } catch {
        // Preserve the visible transcript if the refresh fails.
      }
    }
    notice(error.message);
  } finally {
    busy = false;
    render();
    message.focus();
  }
});

async function load() {
  try {
    const info = await api('/api/sessions');
    sessions = info.sessions;
    if (info.needs_introduction) message.placeholder = 'Tell Serena who she is and why she’s here';
    connected = true;
    render();
    const id = Number(localStorage.getItem(savedChatKey));
    if (sessions.some((session) => session.id === id)) await openChat(id);
  } catch (error) {
    notice(`Unable to open the chat. ${error.message}`);
  }
}

load();
