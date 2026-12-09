const $ = id => document.getElementById(id);
let state = null;
let study = null;
let busy = false;
const suitNames = {S: 'spades', H: 'hearts'};
const suits = {S: '♠', H: '♥'};
const signed = value => value > 0 ? `+${value}` : String(value);
function card(id, value, concealed = false) {
  const el = $(id);
  el.replaceChildren();
  el.className = 'card';
  if (!value) {
    el.classList.add(concealed ? 'back' : 'empty');
    const mark = document.createElement('span');
    mark.textContent = concealed ? '♠' : '?';
    el.append(mark);
    el.setAttribute('aria-label', concealed ? 'Opponent card hidden' : 'Public card not dealt');
    return;
  }
  if (value[0] === 'H') el.classList.add('red');
  el.setAttribute('aria-label', `${value[1]} of ${suitNames[value[0]]}`);
  for (const [className, text] of [['rank', value[1]], ['suit', suits[value[0]]]]) {
    const span = document.createElement('span'); span.className = className; span.textContent = text; el.append(span);
  }
}
function actionButton(label, action, style = '', next = false) {
  const button = document.createElement('button');
  button.textContent = label; button.className = style; button.disabled = busy;
  button.addEventListener('click', () => send(next ? '/api/next' : '/api/action', {action}));
  $('actions').append(button);
}
function applyView(view) {
  const previousPhase = study?.phase;
  const previousBlock = study?.block_index;
  study = view.mode === 'study' ? view : null;
  state = study ? study.game : view;
  if (study?.phase === 'intake' && previousPhase !== 'intake') {
    $('study-start-form').reset();
  }
  render();
  if (previousPhase && study && (previousPhase !== study.phase || previousBlock !== study.block_index)) {
    const heading = {intake: 'study-intake-title', playing: 'study-block', complete: 'study-complete-title'};
    $(heading[study.phase]).focus();
  }
}
function renderIntake() {
  $('study-format').textContent = `Play ${study.hands_per_opponent} hands against each of ${study.opponent_count} opponents, for ${study.total_hands} hands in total. Each completed block is saved under your participant code.`;
  $('new-participant-code').textContent = study.next_participant;
  $('study-start').disabled = busy;
  $('study-experience').disabled = busy;
  $('outside-team').disabled = busy;
  const select = $('study-resume-code');
  const previous = select.value;
  select.replaceChildren();
  for (const entry of study.resumable) {
    select.add(new Option(`${entry.code} · ${entry.completed_blocks} of ${study.opponent_count} opponents completed`, entry.code));
  }
  if (study.resumable.some(entry => entry.code === previous)) select.value = previous;
  $('study-resume-form').hidden = study.resumable.length === 0;
  select.disabled = busy;
  $('study-resume').disabled = busy;
}
function render() {
  $('loading').hidden = true;
  $('study-intake').hidden = study?.phase !== 'intake';
  $('study-progress').hidden = study?.phase !== 'playing';
  $('study-complete').hidden = study?.phase !== 'complete';
  $('regular-intro').hidden = Boolean(study);
  $('opponent-picker').hidden = Boolean(study);
  $('game-layout').hidden = !state || (study && study.phase !== 'playing');
  if (study?.phase === 'intake') {
    renderIntake();
    return;
  }
  if (study?.phase === 'complete') {
    $('study-complete-detail').textContent = `${study.participant} finished ${study.completed_hands} hands against all ${study.opponent_count} opponents. Your results are saved.`;
    $('study-next-participant').disabled = busy;
    return;
  }
  if (!state) return;
  if (study) {
    $('study-participant').textContent = `PARTICIPANT ${study.participant}`;
    $('study-block').textContent = `Opponent ${study.block_index} of ${study.opponent_count}`;
    $('study-progress-label').textContent = `${study.completed_hands} of ${study.total_hands} hands completed`;
    $('study-progress-bar').max = study.total_hands;
    $('study-progress-bar').value = study.completed_hands;
    $('study-recovery').hidden = !study.recovered_block;
    $('study-pause').disabled = busy;
  } else {
    if (!busy) $('opponent-select').value = state.opponent;
    $('agent-trigger').disabled = busy;
    if (busy) closeAgentMenu(false);
    updateAgentMenu();
    $('restart-button').disabled = busy;
  }
  $('bot-name').textContent = state.opponent_name;
  $('bot-avatar').textContent = state.opponent_name[0];
  $('opponent-description').textContent = state.opponents.find(o => o.id === state.opponent).description;
  card('human-card', state.human_card);
  card('bot-card', state.opponent_card, true);
  card('public-card', state.public_card);
  $('hand-label').textContent = study ? `HAND ${state.hand} OF ${study.hands_per_opponent}` : `HAND ${String(state.hand).padStart(2, '0')}`;
  $('round-label').textContent = state.over ? 'HAND COMPLETE' : `ROUND ${state.round} OF 2`;
  $('pot').replaceChildren(document.createTextNode(`${state.pot} `));
  const small = document.createElement('small'); small.textContent = 'chips'; $('pot').append(small);
  $('blind').textContent = state.human_blind;
  $('human-bet').textContent = `In for ${state.human_contribution} chips`;
  $('bot-bet').textContent = `In for ${state.opponent_contribution} chips`;
  $('score').textContent = signed(state.total_chips);
  $('completed').textContent = state.completed;
  $('score-label').textContent = study ? 'AGAINST THIS OPPONENT' : 'YOUR SESSION';
  $('actions').replaceChildren();
  if (state.over) {
    $('status').textContent = state.payoff > 0 ? `You win ${state.payoff} chips.` : state.payoff < 0 ? `You lose ${-state.payoff} chips.` : 'A split pot. Even this hand.';
    $('hint').textContent = state.showdown ? 'Showdown. Both private cards are revealed.' : `${state.history.at(-1).actor === 'You' ? 'You folded' : 'The agent folded'}. Private cards stay private.`;
    let nextLabel = 'Deal next hand  →';
    if (study && state.completed === study.hands_per_opponent) {
      nextLabel = study.block_index === study.opponent_count ? 'Finish session' : 'Play next opponent  →';
    }
    actionButton(nextLabel, null, 'primary', true);
  } else {
    $('status').textContent = busy ? 'Waiting for the agent…' : 'Your move.';
    $('hint').textContent = state.to_call ? `${state.to_call} chips to call. Raise, match the bet, or fold.` : 'No bet to match. Check to continue or raise the stakes.';
    const labels = {fold:'Fold', check:'Check', call:`Call ${state.to_call}`, raise:`Raise +${state.raise_by}`};
    for (const action of ['fold','check','call','raise']) {
      if (state.legal_actions.includes(action)) actionButton(labels[action], action, action === 'raise' ? 'primary' : action === 'fold' ? 'fold' : '');
    }
  }
  $('history').replaceChildren();
  let round = 0;
  for (const event of state.history) {
    if (event.round !== round) {
      round = event.round;
      const divider = document.createElement('li'); divider.className = 'event-round'; divider.textContent = `ROUND ${round}`; $('history').append(divider);
    }
    const item = document.createElement('li');
    const verbs = {call:'called', raise:'raised', fold:'folded', check:'checked'};
    item.textContent = `${event.actor} ${verbs[event.action]}.`; $('history').append(item);
  }
  if (!state.history.length) {
    const item = document.createElement('li'); item.className = 'muted'; item.textContent = 'The blinds are in. You act first.'; $('history').append(item);
  }
}
async function load() {
  const response = await fetch('/api/state');
  if (!response.ok) throw new Error('Could not load the game. Refresh to try again.');
  applyView(await response.json());
}
async function send(url, body) {
  if (busy || (!state && !study)) return;
  busy = true; $('error').hidden = true; render();
  try {
    const revision = study ? study.revision : state.revision;
    const response = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({...body, revision})});
    const data = await response.json();
    if (!response.ok) { await load(); throw new Error(data.error || 'Could not apply that action.'); }
    applyView(data);
  } catch (error) {
    $('error').textContent = error.message || 'Connection lost. Check the server and refresh.';
    $('error').hidden = false;
  } finally { busy = false; render(); }
}
$('study-start-form').addEventListener('submit', event => {
  event.preventDefault();
  send('/api/study/start', {experience: $('study-experience').value, outside_team: $('outside-team').checked});
});
$('study-resume-form').addEventListener('submit', event => {
  event.preventDefault();
  send('/api/study/resume', {code: $('study-resume-code').value});
});
$('study-next-participant').addEventListener('click', () => send('/api/study/finish', {}));
$('study-pause').addEventListener('click', () => {
  if (busy || study?.phase !== 'playing') return;
  const partial = state.completed < study.hands_per_opponent
    && (state.completed > 0 || state.history.some(event => event.actor === 'You'));
  if (partial && !window.confirm(`Pause ${study.participant}? Hands played so far against this opponent will be discarded. Resume using ${study.participant} to play this block again. Previously completed opponents stay saved.`)) return;
  send('/api/study/pause', {});
});
$('restart-button').addEventListener('click', () => send('/api/restart', {}));
function toggleHelp(selected) {
  const panels = [['rules-button', 'rules'], ['agents-button', 'agent-guide']];
  const open = $(selected).hidden;
  for (const [button, panel] of panels) {
    const visible = panel === selected && open;
    $(panel).hidden = !visible;
    $(button).setAttribute('aria-expanded', String(visible));
  }
}
$('rules-button').addEventListener('click', () => toggleHelp('rules'));
load().catch(error => {
  $('loading').hidden = true;
  $('status').textContent = 'The table is unavailable.';
  $('hint').textContent = 'Check that the Python server is running, then refresh.';
  $('error').textContent = error.message; $('error').hidden = false;
});

$('agents-button').addEventListener('click', () => toggleHelp('agent-guide'));

function closeAgentMenu(restoreFocus = true) {
  $('agent-menu').hidden = true;
  $('agent-trigger').setAttribute('aria-expanded', 'false');
  if (restoreFocus) $('agent-trigger').focus();
}
function updateAgentMenu() {
  const selected = $('opponent-select').value;
  $('agent-choice').textContent = state.opponents.find(o => o.id === selected)?.name || state.opponent_name;
  $('agent-menu').replaceChildren();
  for (const opponent of state.opponents) {
    const option = document.createElement('button');
    option.type = 'button';
    option.setAttribute('role', 'menuitemradio');
    option.setAttribute('aria-checked', String(opponent.id === selected));
    option.textContent = opponent.name;
    option.addEventListener('click', () => {
      $('opponent-select').value = opponent.id;
      updateAgentMenu();
      closeAgentMenu();
      if (opponent.id !== state.opponent) send('/api/opponent', {opponent: opponent.id});
    });
    $('agent-menu').append(option);
  }
}
function openAgentMenu(last = false) {
  if (!state || study || busy) return;
  $('agent-menu').hidden = false;
  $('agent-trigger').setAttribute('aria-expanded', 'true');
  const options = [...$('agent-menu').children];
  (last ? options.at(-1) : options.find(o => o.getAttribute('aria-checked') === 'true') || options[0])?.focus();
}
$('agent-trigger').addEventListener('click', () => {
  if ($('agent-menu').hidden) openAgentMenu(); else closeAgentMenu();
});
$('agent-trigger').addEventListener('keydown', event => {
  if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
    event.preventDefault(); openAgentMenu(event.key === 'ArrowUp');
  }
});
$('agent-menu').addEventListener('keydown', event => {
  const options = [...$('agent-menu').children];
  const index = options.indexOf(document.activeElement);
  if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) {
    event.preventDefault();
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? options.length - 1 :
      (index + (event.key === 'ArrowDown' ? 1 : -1) + options.length) % options.length;
    options[next].focus();
  } else if (event.key === 'Escape') { event.preventDefault(); closeAgentMenu(); }
  else if (event.key === 'Tab') closeAgentMenu(false);
});
document.addEventListener('click', event => {
  if (!$('agent-dropdown').contains(event.target)) closeAgentMenu(false);
});
$('agent-dropdown').addEventListener('focusout', event => {
  if (!$('agent-dropdown').contains(event.relatedTarget)) closeAgentMenu(false);
});
