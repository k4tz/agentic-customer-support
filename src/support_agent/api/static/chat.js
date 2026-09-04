const $ = (id) => document.getElementById(id);
let socket;
let busy = false;
let customer = null;

function controls() {
  $('send').disabled = busy || !customer || !socket || socket.readyState !== WebSocket.OPEN;
  $('reset').disabled = busy;
  $('message').disabled = !customer;
}

function setProgress(active) {
  $('progress').innerHTML = active ? '<span class="typing"><i></i><i></i><i></i></span><span>Investigating</span>' : '';
}

function initials(name) {
  return name.split(/\s+/).filter(Boolean).slice(0, 2).map((part) => part[0]).join('').toUpperCase();
}

function showCustomer(profile) {
  customer = profile;
  $('customer-name').textContent = profile.name;
  $('customer-email').textContent = `${profile.email} · ${profile.id}`;
  $('customer-avatar').textContent = initials(profile.name);
}

function addMessage(role, text) {
  const row = document.createElement('article');
  row.className = `message-row ${role}`;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  if (role !== 'user') {
    const avatar = document.createElement('span');
    avatar.className = 'message-avatar';
    avatar.textContent = 'S';
    row.append(avatar);
  }
  row.append(bubble);
  $('messages').append(row);
  $('messages').scrollTop = $('messages').scrollHeight;
}

function resetConversationView() {
  $('messages').replaceChildren();
  if (customer) addMessage('assistant', `Hi ${customer.name.split(' ')[0]}, how can we help today?`);
  $('message').value = '';
  setProgress(false);
}

function connect() {
  const current = new WebSocket(`${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/ws/chat`);
  socket = current;
  customer = null;
  $('connection').textContent = 'Connecting';
  $('status-dot').classList.remove('online');
  controls();

  current.onmessage = ({data}) => {
    if (current !== socket) return;
    const event = JSON.parse(data);
    if (event.event === 'ready') {
      showCustomer(event.data.customer);
      $('connection').textContent = 'Online';
      $('status-dot').classList.add('online');
      resetConversationView();
      controls();
      $('message').focus();
    } else if (event.event === 'progress') {
      setProgress(true);
    } else if (event.event === 'result') {
      addMessage('assistant', event.data.answer);
      busy = false;
      setProgress(false);
      controls();
      $('message').focus();
    } else if (event.event === 'error') {
      addMessage('error', event.data.message);
      busy = false;
      setProgress(false);
      controls();
    }
  };

  current.onclose = () => {
    if (current !== socket) return;
    const interrupted = busy;
    busy = false;
    $('connection').textContent = 'Offline';
    $('status-dot').classList.remove('online');
    setProgress(false);
    if (interrupted) addMessage('error', 'We lost the connection before we could reply. Start a new chat to try again.');
    controls();
  };

  current.onerror = () => {
    if (current === socket) $('connection').textContent = 'Connection unavailable';
  };
}

$('composer').addEventListener('submit', (event) => {
  event.preventDefault();
  const message = $('message').value.trim();
  if (!message || busy || !customer || socket?.readyState !== WebSocket.OPEN) return;
  socket.send(JSON.stringify({message}));
  addMessage('user', message);
  $('message').value = '';
  busy = true;
  setProgress(true);
  controls();
});

$('message').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('composer').requestSubmit();
  }
});

$('reset').addEventListener('click', () => {
  const oldSocket = socket;
  socket = null;
  oldSocket?.close();
  busy = false;
  connect();
});

connect();
