// Learner routing and durable request identities. No grading or answer keys live here.
(function () {
  'use strict';
  var Api = window.Api, V = window.Views, main = document.getElementById('main');
  var storageKey = 'delearn-local-action-v1', recordLock = 'delearn-local-record-v1';
  var noticeText = 'Частину локальних даних браузера пошкоджено, її відхилено. Дані на сервері не змінено.';
  var answerKeys = ['presentation_id', 'exercise_id', 'exercise_revision', 'kind', 'raw_text', 'choice_id', 'submitted_at_ms', 'elapsed_ms', 'interruption_ms'];
  var ackKeys = ['received_at_ms', 'elapsed_ms', 'interruption_ms'];
  var recoveryNote = false;
  var state = readRecord(), session = null, view = null, feedback = null;
  var prefs = { budget: 10, situation: null, focus: '' };
  var screen = '', busy = false, epoch = 0, retryAction = null, reconnect = null;
  var tickAt = performance.now(), wasHidden = document.hidden;
  var timer = state.timer || { active: 0, interrupted: 0 };
  function tick() {
    var now = performance.now(), delta = Math.max(0, now - tickAt); tickAt = now;
    if (state.item && !state.acknowledged) {
      timer[wasHidden || !['exercise', 'feedback'].includes(screen) ? 'interrupted' : 'active'] += delta;
      state.timer = timer;
    }
    wasHidden = document.hidden;
  }
  function isObject(value) { return value !== null && typeof value === 'object' && !Array.isArray(value); }
  function isText(value) { return typeof value === 'string' && value.length > 0; }
  function isCount(value) { return Number.isInteger(value) && value >= 0; }
  function hasKeys(value, keys) {
    var own = Object.keys(value);
    return own.length === keys.length && keys.every(function (key) { return own.includes(key); });
  }
  function validAnswer(body) {
    return isObject(body) && hasKeys(body, answerKeys) && isText(body.presentation_id) && isText(body.exercise_id) &&
      Number.isInteger(body.exercise_revision) && body.exercise_revision >= 1 &&
      ['text', 'choice', 'dont_know'].includes(body.kind) &&
      (body.raw_text === null || (typeof body.raw_text === 'string' && body.raw_text.length <= 256)) &&
      (body.choice_id === null || isText(body.choice_id)) &&
      isCount(body.submitted_at_ms) && isCount(body.elapsed_ms) && isCount(body.interruption_ms);
  }
  function validPending(pending) { return isObject(pending) && isText(pending.key) && validAnswer(pending.body); }
  function validAck(ack) {
    return isObject(ack) && isText(ack.answer_id) && isObject(ack.body) && hasKeys(ack.body, ackKeys) &&
      isCount(ack.body.received_at_ms) && isCount(ack.body.elapsed_ms) && isCount(ack.body.interruption_ms);
  }
  function validItem(item) {
    return isObject(item) && isText(item.presentation_id) && isText(item.exercise_id) &&
      Number.isInteger(item.revision) && item.revision >= 1 && typeof item.type === 'string' &&
      (item.type !== 'multiple_choice' || Array.isArray(item.options));
  }
  function validTimer(value) {
    return isObject(value) && Number.isFinite(value.active) && value.active >= 0 &&
      Number.isFinite(value.interrupted) && value.interrupted >= 0;
  }
  // A damaged part of the shared record is dropped and the valid rest is kept, so a valid pending answer is still retried unchanged.
  // A damaged session pointer or revision makes the whole record unusable, and the empty state is used instead.
  function sanitizeRecord(raw) {
    if (!isObject(raw) || (raw.rev !== undefined && !isCount(raw.rev)) || (raw.sessionId !== undefined && !isText(raw.sessionId))) {
      return { record: { rev: 0 }, damaged: true };
    }
    var record = { rev: raw.rev === undefined ? 0 : raw.rev }, damaged = false;
    if (raw.sessionId !== undefined) record.sessionId = raw.sessionId;
    var checks = {
      item: validItem, pending: validPending, ack: validAck,
      acknowledged: function (value) { return typeof value === 'boolean'; }, timer: validTimer
    };
    Object.keys(checks).forEach(function (key) {
      var value = raw[key];
      if (value === undefined) return;
      if ((key === 'pending' || key === 'ack') && value === null) { record[key] = null; return; }
      if (checks[key](value)) record[key] = value; else damaged = true;
    });
    return { record: record, damaged: damaged };
  }
  function readRecord() {
    var raw;
    try { raw = JSON.parse(localStorage.getItem(storageKey) || '{}'); } catch (_) { raw = null; }
    var result = sanitizeRecord(raw);
    if (result.damaged) recoveryNote = true;
    return result.record;
  }
  function staleRecord() {
    var error = new Error('Запис змінено в іншій вкладці.');
    error.stale = true;
    return error;
  }
  // The check and the write of the shared record run under one Web Lock. A tab whose revision is no longer current
  // refuses to write; a semantic change (bump) starts a new revision, so other tabs stop saving their older state.
  async function store(bump) {
    tick();
    if (!navigator.locks) throw new Error('Для безпечного повторного надсилання потрібне локальне сховище браузера.');
    await navigator.locks.request(recordLock, function () {
      if ((readRecord().rev || 0) !== (state.rev || 0)) throw staleRecord();
      if (bump) state.rev = (state.rev || 0) + 1;
      state.timer = timer;
      try { localStorage.setItem(storageKey, JSON.stringify(state)); }
      catch (_) { throw new Error('Для безпечного повторного надсилання потрібне локальне сховище браузера.'); }
    });
  }
  function persist() { return store(true); }
  function saveTimer() { store(false).catch(function () {}); }
  function adopt(record) {
    state = record; feedback = null;
    if (!view || !state.item || view.itemId !== state.item.presentation_id) view = null;
    if (view) view.busy = false;
    timer = state.timer || { active: 0, interrupted: 0 }; tickAt = performance.now();
  }
  function reconcile() { adopt(readRecord()); route(); }
  setInterval(function () { if (state.item && !state.acknowledged) saveTimer(); }, 1000);
  document.addEventListener('visibilitychange', function () { tick(); });
  window.addEventListener('pagehide', function () { if (state.item && !state.acknowledged) saveTimer(); });
  function focus(id) { var el = document.getElementById(id); if (el) el.focus(); }
  function show(html, name, id) {
    main.innerHTML = html; screen = name;
    // The notice waits for the first screen that is not the loading placeholder, so it is not lost behind it.
    if (recoveryNote && name !== 'loading') {
      main.insertAdjacentHTML('afterbegin', '<p class="pending-note" role="status">' + noticeText + '</p>');
      recoveryNote = false;
    }
    if (id) focus(id);
  }
  function nav(section) {
    document.querySelectorAll('[data-nav]').forEach(function (a) {
      if (a.dataset.nav === section) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    });
  }
  function go(path) {
    if (location.hash === '#/' + path) route(); else location.hash = '#/' + path;
  }
  function missingError() {
    var error = new Error('Збережену сесію не знайдено.');
    error.missing = true;
    return error;
  }
  // A session the server does not know is reported apart from connectivity problems, so it is never retried as offline.
  async function sessionRequest(path) {
    try { return await Api.request(path); }
    catch (error) { if (error.status === 404) throw missingError(); throw error; }
  }
  async function sessionGet(path) { return (await sessionRequest(path)).data; }
  function showMissing() {
    feedback = null; view = null; retryAction = null;
    show(V.missing(), 'missing', 'missing-title');
  }
  // Only the local reference and its saved state are removed; the server is not contacted and no session is created here.
  async function discardSession() {
    state = { rev: state.rev || 0 }; session = null; view = null; feedback = null; retryAction = null;
    timer = { active: 0, interrupted: 0 }; tickAt = performance.now();
    await persist();
    go('start');
  }
  function fail(error, retry) {
    retryAction = retry;
    if (error.status === 401) { show(V.login(), 'login', 'secret'); return; }
    show(V.error(error.message), 'error', 'error-title');
  }
  async function action(fn) {
    if (busy) return;
    busy = true;
    var ticket = epoch;
    // A late failure must not replace a newer route; the saved pending request is retried when the exercise opens again.
    try { await fn(); } catch (error) {
      if (error.stale) reconcile();
      else if (ticket === epoch) { if (error.missing) showMissing(); else fail(error, fn); }
    }
    finally { busy = false; }
  }
  function drawExercise() {
    var item = state.item;
    if (!view || view.itemId !== item.presentation_id) {
      view = { itemId: item.presentation_id, kind: item.type === 'multiple_choice' ? 'mc' : 'typed', selected: null, value: '', busy: false, fieldError: false };
    }
    var pos = { index: session.items_done, minutesLeft: Math.ceil(session.remaining_seconds / 60), budget: session.budget_seconds, used: Math.max(0, session.budget_seconds - session.remaining_seconds) };
    show(view.kind === 'mc' ? V.exerciseMc(item, view, pos) : V.exerciseTyped(item, view, pos), 'exercise');
    if (view.busy) focus('pending');
    else if (view.kind === 'mc') (main.querySelector('.option[aria-checked="true"]') || main.querySelector('.option')).focus();
    else focus('answer');
  }
  function drawFeedback(result) {
    feedback = result;
    timer.active = Math.max(timer.active, result.elapsed_ms);
    timer.interrupted = Math.max(timer.interrupted, result.interruption_ms);
    var item = state.item || { before: '', after: '' };
    show(V.feedback(result, item), 'feedback', 'continue-btn');
  }
  async function exercise() {
    var ticket = epoch;
    if (!state.sessionId) { go('start'); return; }
    show(V.loading(), 'loading', 'loading-title');
    session = await sessionGet('/sessions/' + encodeURIComponent(state.sessionId));
    if (ticket !== epoch) return;
    if (session.pending_feedback) { drawFeedback(session.pending_feedback); return; }
    if (session.status !== 'active') { go('summary'); return; }
    // A completed acknowledgement is authoritative even if its response was lost.
    if (state.ack && !session.pending_feedback) { state.ack = null; state.pending = null; state.acknowledged = true; await persist(); }
    var response = await sessionRequest('/sessions/' + encodeURIComponent(state.sessionId) + '/next');
    if (ticket !== epoch) return;
    if (response.status === 204) { go('summary'); return; }
    if (response.status === 202) {
      var readiness = await Api.get('/readiness');
      if (ticket !== epoch) return;
      show(V.pending(response.data, readiness.ready_items === 0), 'content', 'content-title');
      return;
    }
    var item = response.data;
    var known = state.item ? state.item.presentation_id : (state.pending ? state.pending.body.presentation_id : null);
    if (known === item.presentation_id) {
      // The item part was discarded as damaged, but a valid pending answer belongs to this presentation: it is kept and retried unchanged.
      if (!state.item) { state.item = item; view = null; await persist(); }
    } else {
      state.item = item; state.pending = null; state.ack = null; state.acknowledged = false;
      timer = { active: 0, interrupted: 0 }; state.timer = timer; tickAt = performance.now(); view = null; await persist();
    }
    // Lost answer response: retry the identical serialized request and identity.
    if (state.pending) { await sendAnswer(); return; }
    drawExercise();
  }
  async function sendAnswer() {
    var ticket = epoch;
    if (view) { view.busy = true; drawExercise(); }
    var pending = state.pending, result;
    try { result = await Api.post('/answers', pending.body, pending.key); }
    catch (error) {
      if (error.code !== 'stale_presentation') throw error;
      // The presentation is already closed: the rejected request is never replayed. Its scored result is adopted, or the request is dropped.
      var current = await sessionGet('/sessions/' + encodeURIComponent(state.sessionId));
      if (ticket !== epoch) return;
      var scored = current.presentation_id === pending.body.presentation_id ? current.pending_feedback : null;
      state.pending = null; state.ack = null; state.acknowledged = false;
      await persist();
      if (view) view.busy = false;
      if (!scored) { if (ticket === epoch) fail(error, exercise); return; }
      result = scored;
    }
    // A late commit stays in the saved record; opening the exercise again recovers it.
    if (ticket === epoch) drawFeedback(result);
  }
  async function submit(kind) {
    if (busy || screen !== 'exercise' || !view || view.busy) return;
    if (kind !== 'dont_know' && view.kind === 'mc' && view.selected === null) return;
    if (kind !== 'dont_know' && view.kind === 'typed' && !view.value.trim()) {
      view.fieldError = true; drawExercise(); return;
    }
    await action(async function () {
      if (state.pending) { await sendAnswer(); return; }
      tick();
      var item = state.item;
      state.pending = { key: crypto.randomUUID(), body: {
        presentation_id: item.presentation_id, exercise_id: item.exercise_id, exercise_revision: item.revision,
        kind: kind === 'dont_know' ? kind : view.kind === 'mc' ? 'choice' : 'text',
        raw_text: kind !== 'dont_know' && view.kind === 'typed' ? view.value : null,
        choice_id: kind !== 'dont_know' && view.kind === 'mc' ? view.selected : null,
        submitted_at_ms: Date.now(), elapsed_ms: Math.floor(timer.active), interruption_ms: Math.floor(timer.interrupted)
      } };
      await persist();
      retryAction = sendAnswer;
      await sendAnswer();
    });
  }
  async function acknowledge() {
    if (!feedback) return;
    var ticket = epoch;
    var button = document.getElementById('continue-btn'); if (button) button.disabled = true;
    tick();
    // The acknowledgement is bound to the answer it confirms and is replayed unchanged after a lost response.
    if (!state.ack || state.ack.answer_id !== feedback.answer_id) state.ack = { answer_id: feedback.answer_id, body: { received_at_ms: Date.now(), elapsed_ms: Math.max(feedback.elapsed_ms, Math.floor(timer.active)), interruption_ms: Math.max(feedback.interruption_ms, Math.floor(timer.interrupted)) } };
    var ack = state.ack;
    await persist();
    await Api.post('/feedback/' + encodeURIComponent(ack.answer_id) + '/ack', ack.body);
    // A reconcile during the request replaced the record; the acknowledgement is then recovered from the authoritative session.
    if (ticket !== epoch) return;
    state.acknowledged = true; state.ack = null; state.pending = null; await persist();
    feedback = null; view = null;
    if (ticket === epoch) await exercise();
  }
  async function start() {
    var ticket = epoch, rev = state.rev;
    prefs.budget = Number(document.querySelector('input[name="budget"]:checked').value);
    prefs.focus = document.getElementById('focus-input').value;
    // Pending feedback of the saved session must be shown before any new session is created.
    if (state.sessionId) {
      var recheck = await sessionGet('/sessions/' + encodeURIComponent(state.sessionId));
      if (recheck.pending_feedback) { go('exercise'); return; }
    }
    var parsed = await Api.post('/scope/parse', { text: prefs.focus + ' ' + (prefs.situation || '') });
    session = await Api.post('/sessions', { budget_seconds: prefs.budget * 60, topics: parsed.topics, skills: parsed.skills, format: 'auto' });
    // The revision seen before the request: a tab that was overtaken must not write the new session pointer.
    state = { sessionId: session.id, rev: rev }; timer = { active: 0, interrupted: 0 }; view = null; feedback = null; await persist();
    // The new session is saved either way; navigate only if the user is still on the start screen.
    if (ticket === epoch) go('exercise');
  }
  async function route() {
    var ticket = ++epoch;
    if (reconnect) { clearTimeout(reconnect); reconnect = null; }
    var path = location.hash.replace(/^#\/?/, '').split('?')[0] || 'start';
    nav(path === 'progress' ? 'progress' : 'start');
    try {
      if (path === 'exercise' || path === 'feedback') { await exercise(); return; }
      if (path === 'progress') {
        show(V.loading(), 'loading', 'loading-title');
        var p = await Api.get('/progress'); if (ticket !== epoch) return;
        show(V.progress(p.words.length || p.state_revision > 0 ? p : null), 'progress', 'progress-title'); return;
      }
      if (path === 'summary' && state.sessionId) {
        var s = await sessionGet('/sessions/' + encodeURIComponent(state.sessionId) + '/summary');
        if (ticket !== epoch) return;
        show(V.summary(s), 'summary', 'summary-title'); return;
      }
      await Api.get('/readiness'); if (ticket !== epoch) return;
      show(V.start(prefs, false), 'start', 'start-title');
      if (state.sessionId) {
        var resume = document.createElement('button'); resume.type = 'button'; resume.className = 'btn btn--secondary'; resume.id = 'resume-btn'; resume.textContent = 'Повернутися до сесії'; main.querySelector('.footer-row').prepend(resume);
        var startButton = document.getElementById('start-btn');
        startButton.disabled = true;
        var current = await sessionGet('/sessions/' + encodeURIComponent(state.sessionId));
        if (ticket !== epoch) return;
        if (current.pending_feedback) {
          var notice = document.createElement('p'); notice.className = 'pending-note'; notice.setAttribute('role', 'status');
          notice.textContent = 'Спершу перегляньте результат останньої відповіді й натисніть «Далі».';
          main.querySelector('#start-form').prepend(notice);
        } else startButton.disabled = false;
      }
    } catch (error) {
      if (ticket !== epoch) return;
      if (error.missing) { showMissing(); return; }
      if (error.stale) { reconcile(); return; }
      if (error.status === 401) show(V.login(), 'login', 'secret');
      else if (path === 'start') {
        show(V.start(prefs, true), 'offline', 'start-title');
        reconnect = setTimeout(route, 4000);
      } else fail(error, route);
    }
  }
  function select(id) {
    if (busy || !view || view.busy || screen !== 'exercise') return;
    view.selected = id; drawExercise();
  }
  async function explain() {
    var button = document.getElementById('explain-btn'); button.disabled = true;
    var extra = document.getElementById('extra-status'); extra.textContent = 'Завантажуємо пояснення…';
    try {
      var r = await Api.post('/answers/' + encodeURIComponent(feedback.answer_id) + '/explanation');
      extra.textContent = r.explanation_uk || 'Додаткове пояснення недоступне. Усе, що вдалося перевірити за словником, показано вище.';
    } catch (_) { extra.textContent = 'Пояснення зараз недоступне. Результат перевірки й оцінка не змінилися.'; button.disabled = false; }
  }
  function flagForm() {
    var extra = document.getElementById('extra-status');
    extra.innerHTML = '<form id="flag-form"><label class="label" for="flag-reason">Що не так із завданням?</label><input class="input" id="flag-reason" required maxlength="500"><div class="actions"><button class="btn btn--secondary">Надіслати повідомлення</button></div></form>';
    focus('flag-reason');
  }
  async function flag() {
    var reason = document.getElementById('flag-reason').value.trim(); if (!reason) return;
    var ticket = epoch;
    await Api.post('/bank/' + encodeURIComponent(feedback.item_id) + '/flag', { revision: state.item.revision, reason: reason, void_evidence: false });
    state.acknowledged = true; state.pending = null; state.ack = null; await persist(); feedback = null;
    if (ticket === epoch) await exercise();
  }
  main.addEventListener('submit', function (e) {
    e.preventDefault();
    if (e.target.id === 'typed-form') submit();
    if (e.target.id === 'start-form') action(start);
    if (e.target.id === 'flag-form') action(flag);
    if (e.target.id === 'login-form') action(async function () {
      var input = document.getElementById('secret'), secret = input.value; input.value = '';
      try { await Api.post('/ui/login', { secret: secret }); await route(); }
      catch (error) { show(V.login(error.message), 'login', 'secret'); }
    });
  });
  main.addEventListener('input', function (e) { if (e.target.id === 'answer' && view) view.value = e.target.value; });
  main.addEventListener('click', function (e) {
    var t = e.target, option = t.closest('.option');
    if (option) { select(option.dataset.option); return; }
    var ch = t.closest('.char');
    if (ch && view && !busy) {
      var input = document.getElementById('answer'), at = input.selectionStart;
      input.value = input.value.slice(0, at) + ch.dataset.char + input.value.slice(input.selectionEnd);
      input.setSelectionRange(at + 1, at + 1); view.value = input.value; input.focus(); return;
    }
    var chip = t.closest('.chip');
    if (chip) {
      prefs.situation = chip.getAttribute('aria-pressed') === 'true' ? null : chip.dataset.situation;
      main.querySelectorAll('.chip').forEach(function (c) { c.setAttribute('aria-pressed', String(c.dataset.situation === prefs.situation)); }); return;
    }
    if (t.closest('#submit-btn') && !t.closest('#typed-form')) submit();
    if (t.closest('#dont-know')) submit('dont_know');
    if (t.closest('#continue-btn')) action(acknowledge);
    if (t.closest('#explain-btn')) action(explain);
    if (t.closest('#flag-btn')) flagForm();
    if (t.closest('#retry-btn')) action(retryAction || exercise);
    if (t.closest('#end-btn')) go('summary');
    if (t.closest('#new-session')) go('start');
    if (t.closest('#resume-btn')) go('exercise');
    if (t.closest('#discard-btn')) action(discardSession);
    if (t.closest('#check-btn')) route();
  });
  document.addEventListener('keydown', function (e) {
    if (screen === 'exercise' && view && view.kind === 'mc' && !busy && !view.busy) {
      var options = state.item.options;
      if (/^[1-4]$/.test(e.key)) { e.preventDefault(); var o = options[Number(e.key) - 1]; if (o) select(o.id); return; }
      if (['ArrowDown', 'ArrowRight', 'ArrowUp', 'ArrowLeft'].includes(e.key)) {
        e.preventDefault(); var at = options.findIndex(function (o) { return o.id === view.selected; });
        var step = ['ArrowDown', 'ArrowRight'].includes(e.key) ? 1 : -1;
        select(options[(at === -1 ? (step > 0 ? 0 : options.length - 1) : (at + step + options.length) % options.length)].id); return;
      }
      if (e.key === 'Enter' && (e.target.closest('.option') || e.target === document.body || e.target.id === 'submit-btn')) { e.preventDefault(); submit(); }
    }
    if (screen === 'feedback' && e.key === 'Enter' && (e.target === document.body || e.target.id === 'continue-btn')) { e.preventDefault(); action(acknowledge); }
  });
  document.addEventListener('click', function (e) {
    if (e.target.closest('.skip-link')) { e.preventDefault(); focus('main'); return; }
    if (busy && e.target.closest('a[href^="#/"]')) e.preventDefault();
  });
  // Another tab moved the shared record to a new revision: adopt it and reload the authoritative state.
  window.addEventListener('storage', function (e) {
    if (e.key !== null && e.key !== storageKey) return;
    var incoming = readRecord();
    if ((incoming.rev || 0) === (state.rev || 0)) return;
    adopt(incoming);
    route();
  });
  window.addEventListener('hashchange', route);
  route();
})();
