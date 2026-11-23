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
  var prefs = { budget: 10, topics: [], skills: [], format: 'auto', open: false };
  var catalog = null;
  var screen = '', busy = false, epoch = 0, retryAction = null, reconnect = null;
  // explaining: the optional explanation in flight, {answerId, failed}; report: the open report form, {answerId, text}.
  var explaining = null, report = null, explanationResults = Object.create(null);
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
    // Keep structurally valid older drafts, including oversized text, for explicit server rejection and editable recovery.
    return isObject(body) && (body.kind === 'slots' ? hasKeys(body, answerKeys.concat('values')) : hasKeys(body, answerKeys)) && isText(body.presentation_id) && isText(body.exercise_id) &&
      Number.isInteger(body.exercise_revision) && body.exercise_revision >= 1 &&
      ['text', 'choice', 'dont_know', 'slots'].includes(body.kind) &&
      (body.kind !== 'slots' || (isObject(body.values) && Object.keys(body.values).length > 0)) &&
      (body.raw_text === null || typeof body.raw_text === 'string') &&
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
      (item.type !== 'multiple_choice' || Array.isArray(item.options)) &&
      (item.type !== 'stacked' || (Array.isArray(item.segments) && Array.isArray(item.slots)));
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
      var next = Object.assign({}, state, { rev: (state.rev || 0) + (bump ? 1 : 0), timer: timer });
      try { localStorage.setItem(storageKey, JSON.stringify(next)); }
      catch (_) {
        var error = new Error('Не вдалося зберегти відповідь у браузері. Її не надіслано. Звільніть місце у сховищі та спробуйте ще раз.');
        error.storage = true;
        throw error;
      }
      state.rev = next.rev;
      state.timer = timer;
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
  function focus(id, options) { var el = document.getElementById(id); if (el) el.focus(options); }
  function show(html, name, id) {
    main.innerHTML = html; screen = name;
    // A retry belongs only to its error screen, never to a later navigation state.
    if (name !== 'error') retryAction = null;
    // The notice waits for the first screen that is not the loading placeholder, so it is not lost behind it.
    if (recoveryNote && name !== 'loading') {
      main.insertAdjacentHTML('afterbegin', '<p class="pending-note" role="status">' + noticeText + '</p>');
      recoveryNote = false;
    }
    if (id) focus(id, name === 'feedback' ? { preventScroll: true } : undefined);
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
    if (error.storage && state.pending && view) {
      view.busy = false;
      drawExercise();
      main.insertAdjacentHTML('afterbegin', '<p class="pending-note" role="alert">' + V.esc(error.message) + '</p><button class="btn btn--secondary" id="retry-btn" type="button">Спробувати ще раз</button>');
      retryAction = retry;
      return;
    }
    retryAction = retry;
    if (error.status === 401) { show(V.login(), 'login', 'secret'); return; }
    if (error.code === 'feedback_pending' || error.code === 'stale_presentation') {
      show(V.answeredElsewhere(), 'conflict', 'conflict-title'); return;
    }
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
  function newView(item) {
    // A stacked task keeps one value per control, by control id: the alias of a chosen option or a typed text.
    return { itemId: item.presentation_id, kind: item.type === 'stacked' ? 'stacked' : item.type === 'multiple_choice' ? 'mc' : 'typed', selected: null, value: '', values: {}, errorControl: null, busy: false, fieldError: false };
  }
  // Session strip numbers; the feedback screen shows the same strip as the exercise it follows.
  function position() {
    return { index: session.items_done, minutesLeft: Math.ceil(session.remaining_seconds / 60), budget: session.budget_seconds, used: Math.max(0, session.budget_seconds - session.remaining_seconds) };
  }
  function drawExercise() {
    var item = state.item;
    if (!view || view.itemId !== item.presentation_id) view = newView(item);
    var pos = position();
    show(view.kind === 'mc' ? V.exerciseMc(item, view, pos) : view.kind === 'stacked' ? V.exerciseStacked(item, view, pos) : V.exerciseTyped(item, view, pos), 'exercise');
    if (view.busy) focus('pending');
    else if (view.kind === 'stacked') {
      var wanted = view.focusOption ? Array.from(main.querySelectorAll('.option')).find(function (o) { return o.dataset.control === view.focusOption.control && o.dataset.option === view.focusOption.option; }) : null;
      view.focusOption = null;
      (wanted || main.querySelector('input[aria-invalid="true"]') || main.querySelector('.option[aria-checked="true"], input, .option')).focus();
    }
    else if (view.kind === 'mc') (main.querySelector('.option[aria-checked="true"]') || main.querySelector('.option')).focus();
    else focus('answer');
  }
  function drawFeedback(result) {
    feedback = result;
    timer.active = Math.max(timer.active, result.elapsed_ms);
    timer.interrupted = Math.max(timer.interrupted, result.interruption_ms);
    var item = state.item || { before: '', after: '' };
    var savedExplanation = explanationResults[result.answer_id];
    var explanationPending = explaining !== null && explaining.answerId === result.answer_id;
    show(V.feedback(result, item, explanationPending || savedExplanation !== undefined, session ? position() : null), 'feedback', 'continue-btn');
    document.getElementById('feedback-title').scrollIntoView({ block: 'start' });
    if (savedExplanation !== undefined) explanationStatus(savedExplanation);
    if (report && report.answerId === result.answer_id) reportForm();
  }
  async function exercise(statusSnapshot) {
    var ticket = epoch;
    if (!state.sessionId) { go('start'); return; }
    show(V.loading(), 'loading', 'loading-title');
    session = statusSnapshot || await sessionGet('/sessions/' + encodeURIComponent(state.sessionId));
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
      if (readiness.ready_items > 0) prefs.open = true;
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
  // The server limits raw_text in code points; the field's maxlength counts UTF-16 units. Both must hold.
  function overLimit(text) {
    return Array.from(text).length > V.answerMax || text.length > V.answerMax;
  }
  function fieldCode(text) {
    return !text.trim() ? 'blank' : overLimit(text) ? 'tooLong' : null;
  }
  // Updates the typed field's error state in place, so the caret and focus survive each keystroke.
  function renderFieldError(input) {
    var note = document.getElementById("answer-error");
    if (!view.fieldError) {
      input.removeAttribute('aria-invalid');
      input.setAttribute('aria-describedby', 'chars-hint');
      if (note) note.remove();
      return;
    }
    input.setAttribute('aria-invalid', 'true');
    input.setAttribute('aria-describedby', 'chars-hint answer-error');
    var message = V.fieldMessage(view.fieldError);
    if (note) { note.textContent = message; return; }
    note = document.createElement("p");
    note.className = "field-error"; note.id = "answer-error"; note.setAttribute("role", "alert");
    note.textContent = message;
    document.getElementById("chars-hint").after(note);
  }
  // A stacked task keeps one error line for all of its controls; typing or a character button takes it back.
  function clearStackedError(input) {
    if (!view.fieldError) return;
    view.fieldError = false; input.removeAttribute('aria-invalid'); input.removeAttribute('aria-describedby');
    var note = document.getElementById('answer-error'); if (note) note.remove();
  }
  function insertChar(char, inputId) {
    var input = document.getElementById(inputId || 'answer'), at = input.selectionStart, end = input.selectionEnd;
    var next = input.value.slice(0, at) + char + input.value.slice(end);
    if (inputId) {
      // A stacked task shows one error line under all of its controls.
      view.values[input.dataset.control] = overLimit(next) ? input.value : next;
      if (overLimit(next)) { view.fieldError = 'tooLong'; view.errorControl = input.dataset.control; drawExercise(); return; }
      input.value = next; input.setSelectionRange(at + 1, at + 1); clearStackedError(input); input.focus(); return;
    }
    if (overLimit(next)) {
      view.fieldError = 'tooLong'; renderFieldError(input); input.focus(); return;
    }
    input.value = next; input.setSelectionRange(at + 1, at + 1); view.value = next;
    if (view.fieldError) { view.fieldError = fieldCode(next); renderFieldError(input); }
    input.focus();
  }
  // Only a server-rejected overlength text needs reconciliation when its presentation has moved.
  // Other 422 responses keep the prior same-presentation draft recovery and retry behavior.
  async function restoreRejected(pending, ticket) {
    if (pending.body.kind === 'slots') {
      if (ticket !== epoch) return false;
      var now = await sessionGet('/sessions/' + encodeURIComponent(state.sessionId));
      if (ticket !== epoch || state.pending !== pending || now.pending_feedback ||
          now.presentation_id !== pending.body.presentation_id) return false;
      state.pending = null; retryAction = null;
      if (!view || view.itemId !== pending.body.presentation_id) view = newView(state.item);
      view.busy = false; view.values = Object.assign({}, pending.body.values); view.fieldError = 'rejected'; view.errorControl = null;
      await persist();
      if (ticket === epoch) drawExercise();
      return true;
    }
    if (pending.body.kind !== 'text') return false;
    var rawText = pending.body.raw_text;
    if (typeof rawText !== 'string' || Array.from(rawText).length <= V.answerMax) {
      if (ticket !== epoch) return false;
      var current = await sessionGet('/sessions/' + encodeURIComponent(state.sessionId));
      if (ticket !== epoch || state.pending !== pending || current.pending_feedback ||
          current.presentation_id !== pending.body.presentation_id) return false;
      state.pending = null; retryAction = null;
      if (!view || view.itemId !== pending.body.presentation_id) view = newView(state.item);
      view.busy = false; view.value = rawText; view.fieldError = 'rejected';
      await persist();
      if (ticket === epoch) drawExercise();
      return true;
    }
    if (state.pending !== pending) return true;
    var sessionId = state.sessionId;
    state.pending = null; retryAction = null;
    if ((!view || view.itemId !== pending.body.presentation_id) && state.item &&
        state.item.presentation_id === pending.body.presentation_id) view = newView(state.item);
    if (view && view.itemId === pending.body.presentation_id) {
      view.busy = false; view.value = rawText; view.fieldError = 'rejected';
    }
    await persist();
    try {
      var status = await sessionGet('/sessions/' + encodeURIComponent(sessionId));
      if (state.sessionId !== sessionId || ticket !== epoch) return true;
      await exercise(status);
    } catch (error) {
      if (ticket === epoch && state.sessionId === sessionId) {
        if (error.stale) reconcile();
        else if (error.missing) showMissing();
        else fail(error, exercise);
      }
    }
    return true;
  }
  async function sendAnswer() {
    var ticket = epoch;
    // Every entry point, including Retry and route recovery, must durably save before dispatch.
    await persist();
    if (view) { view.busy = true; drawExercise(); }
    var pending = state.pending, result;
    try { result = await Api.post('/answers', pending.body, pending.key); }
    catch (error) {
      if (error.status === 422 && await restoreRejected(pending, ticket)) return;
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
  function stackedControls() {
    return state.item.slots.reduce(function (all, slot) { return all.concat(slot.controls); }, []);
  }
  async function submit(kind) {
    if (busy || screen !== 'exercise' || !view || view.busy) return;
    if (kind !== 'dont_know' && view.kind === 'mc' && view.selected === null) return;
    if (kind !== 'dont_know' && view.kind === 'stacked') {
      if (!V.stackedReady(state.item, view)) return;
      var bad = stackedControls().find(function (c) { return !c.options && fieldCode(view.values[c.control_id] || ''); });
      if (bad) { view.fieldError = fieldCode(view.values[bad.control_id] || ''); view.errorControl = bad.control_id; drawExercise(); return; }
    }
    if (kind !== 'dont_know' && view.kind === 'typed' && fieldCode(view.value)) {
      view.fieldError = fieldCode(view.value); drawExercise(); return;
    }
    view.fieldError = false;
    await action(async function () {
      if (state.pending) { await sendAnswer(); return; }
      tick();
      var item = state.item;
      state.pending = { key: crypto.randomUUID(), body: {
        presentation_id: item.presentation_id, exercise_id: item.exercise_id, exercise_revision: item.revision,
        kind: kind === 'dont_know' ? kind : view.kind === 'stacked' ? 'slots' : view.kind === 'mc' ? 'choice' : 'text',
        raw_text: kind !== 'dont_know' && view.kind === 'typed' ? view.value : null,
        choice_id: kind !== 'dont_know' && view.kind === 'mc' ? view.selected : null,
        submitted_at_ms: Date.now(), elapsed_ms: Math.floor(timer.active), interruption_ms: Math.floor(timer.interrupted)
      } };
      if (kind !== 'dont_know' && view.kind === 'stacked') {
        state.pending.body.values = {};
        stackedControls().forEach(function (c) { state.pending.body.values[c.control_id] = view.values[c.control_id]; });
      }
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
    feedback = null; view = null; report = null;
    if (ticket === epoch) await exercise();
  }
  function toggleItem(list, id) {
    var i = list.indexOf(id);
    if (i === -1) list.push(id); else list.splice(i, 1);
  }
  function syncStart() {
    var toggle = document.getElementById('scope-toggle'), panel = document.getElementById('scope-panel');
    if (toggle && panel) {
      toggle.setAttribute('aria-expanded', String(prefs.open));
      panel.hidden = !prefs.open;
    }
    main.querySelectorAll('.chip[data-topic]').forEach(function (c) {
      var id = c.dataset.topic;
      c.setAttribute('aria-pressed', String(id === '' ? prefs.topics.length === 0 : prefs.topics.indexOf(id) !== -1));
    });
    main.querySelectorAll('.chip[data-skill]').forEach(function (c) {
      var id = c.dataset.skill;
      c.setAttribute('aria-pressed', String(id === '' ? prefs.skills.length === 0 : prefs.skills.indexOf(id) !== -1));
    });
    main.querySelectorAll('input[name="format"]').forEach(function (r) { r.checked = r.value === prefs.format; });
    var hint = document.getElementById('scope-hint');
    if (hint) {
      var text = V.scopeHint(prefs);
      hint.textContent = text;
      hint.hidden = !text;
    }
    var summary = document.getElementById('scope-summary');
    if (summary) summary.textContent = V.scopeSummary(prefs, catalog);
  }
  async function createSession(budget, topics, skills, format) {
    var ticket = epoch, rev = state.rev;
    // Pending feedback of the saved session must be shown before any new session is created.
    if (state.sessionId) {
      var recheck = await sessionGet('/sessions/' + encodeURIComponent(state.sessionId));
      if (recheck.pending_feedback) { go('exercise'); return; }
    }
    session = await Api.post('/sessions', {
      budget_seconds: budget * 60,
      topics: topics.slice(),
      skills: skills.slice(),
      format: format
    });
    // The revision seen before the request: a tab that was overtaken must not write the new session pointer.
    state = { sessionId: session.id, rev: rev }; timer = { active: 0, interrupted: 0 }; view = null; feedback = null; await persist();
    // The new session is saved either way; navigate only if the user is still on the originating screen.
    if (ticket === epoch) go('exercise');
  }
  async function start() {
    var startButton = document.getElementById('start-btn');
    if (startButton && startButton.disabled) return;
    prefs.budget = Number(document.querySelector('input[name="budget"]:checked').value);
    prefs.format = document.querySelector('input[name="format"]:checked').value;
    await createSession(prefs.budget, prefs.topics, prefs.skills, prefs.format);
  }
  async function startUnrestricted() {
    prefs.topics = []; prefs.skills = []; prefs.format = 'auto'; prefs.open = false;
    await createSession(prefs.budget, [], [], 'auto');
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
        if (s.reason === 'content_pending' || (s.reason === 'no_eligible_item' && s.items_done === 0 && s.items_answered === 0)) prefs.open = true;
        show(V.summary(s, prefs, catalog), 'summary', 'summary-title'); return;
      }
      await Api.get('/readiness'); if (ticket !== epoch) return;
      if (!catalog) {
        var scope = await Api.post('/scope/parse', { text: '' });
        if (ticket !== epoch) return;
        catalog = { topics: scope.allowed_topics, skills: scope.allowed_skills, skillLabels: scope.skill_labels };
      }
      show(V.start(prefs, false, catalog), 'start', 'start-title');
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
        show(V.start(prefs, true, catalog), 'offline', 'start-title');
        reconnect = setTimeout(route, 4000);
      } else fail(error, route);
    }
  }
  function select(id, control) {
    if (busy || !view || view.busy || screen !== 'exercise') return;
    if (control) { view.values[control] = id; view.focusOption = { control: control, option: id }; if (view.fieldError) view.fieldError = false; }
    else view.selected = id;
    drawExercise();
  }
  // Optional explanation: no global lock. It writes only to its own status region, and only while the same
  // answer is still on screen. The Explain button stays disabled while the request is in flight.
  function explanationStatus(text) {
    document.getElementById('explanation-status').textContent = text;
  }
  // The button is a disclosure: disabled and expanded while the explanation is loading or shown.
  function explainButton(open) {
    var button = document.getElementById('explain-btn');
    button.disabled = open;
    button.setAttribute('aria-expanded', String(open));
  }
  async function explain() {
    var answerId = feedback.answer_id;
    if ((explaining && explaining.answerId === answerId) || explanationResults[answerId] !== undefined) return;
    var request = { answerId: answerId, failed: false };
    explaining = request;
    explainButton(true);
    explanationStatus('Завантажуємо пояснення…');
    var text;
    try {
      var r = await Api.post('/answers/' + encodeURIComponent(answerId) + '/explanation');
      text = r.explanation_uk || 'Додаткове пояснення недоступне. Усе, що вдалося перевірити за словником, показано вище.';
      explanationResults[answerId] = text;
    } catch (_) {
      request.failed = true;
      text = 'Пояснення зараз недоступне. Результат перевірки й оцінка не змінилися.';
    } finally {
      if (explaining === request) explaining = null;
    }
    if (screen !== 'feedback' || !feedback || feedback.answer_id !== answerId) return;
    explanationStatus(text);
    explainButton(!request.failed);
  }
  // The report draft belongs to one answer: it survives explanation updates and same-answer re-renders.
  function reportForm() {
    document.getElementById('report-container').innerHTML = '<form id="flag-form"><label class="label" for="flag-reason">Що не так із завданням?</label><input class="input" id="flag-reason" required maxlength="500" value="' + V.esc(report.text) + '"><div class="actions"><button class="btn btn--secondary">Надіслати повідомлення</button></div></form>';
  }
  function flagForm() {
    if (!report || report.answerId !== feedback.answer_id) report = { answerId: feedback.answer_id, text: '' };
    reportForm();
    focus('flag-reason');
  }
  async function flag() {
    var reason = document.getElementById('flag-reason').value.trim(); if (!reason) return;
    var ticket = epoch;
    var revision = state.item ? state.item.revision : state.pending.body.exercise_revision;
    await Api.post('/bank/' + encodeURIComponent(feedback.item_id) + '/flag', { revision: revision, reason: reason, void_evidence: false });
    if (ticket !== epoch) return;
    report = null;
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
  main.addEventListener('change', function (e) {
    if (e.target.name === 'budget') { prefs.budget = Number(e.target.value); syncStart(); }
    if (e.target.name === 'format') { prefs.format = e.target.value; syncStart(); }
  });
  main.addEventListener('input', function (e) {
    if (e.target.id === 'flag-reason') { report.text = e.target.value; return; }
    if (e.target.dataset.control && view && view.kind === 'stacked') {
      view.values[e.target.dataset.control] = e.target.value;
      clearStackedError(e.target);
      return;
    }
    if (e.target.id !== 'answer' || !view) return;
    view.value = e.target.value;
    if (view.fieldError) { view.fieldError = fieldCode(view.value); renderFieldError(e.target); }
  });
  main.addEventListener('click', function (e) {
    var t = e.target, option = t.closest('.option');
    if (option) { select(option.dataset.option, option.dataset.control); return; }
    var ch = t.closest('.char');
    if (ch && view && !busy) { insertChar(ch.dataset.char, ch.dataset.for); return; }
    if (t.closest('#scope-toggle')) { prefs.open = !prefs.open; syncStart(); return; }
    var chip = t.closest('.chip');
    if (chip) {
      if (chip.dataset.topic !== undefined) {
        if (chip.dataset.topic === '') prefs.topics = [];
        else toggleItem(prefs.topics, chip.dataset.topic);
        syncStart();
      } else if (chip.dataset.skill !== undefined) {
        if (chip.dataset.skill === '') prefs.skills = [];
        else toggleItem(prefs.skills, chip.dataset.skill);
        syncStart();
      }
      return;
    }
    if (t.closest('#reset-scope')) {
      prefs.topics = []; prefs.skills = []; prefs.format = 'auto';
      syncStart();
      return;
    }
    if (t.closest('#change-selection-btn')) { prefs.open = true; go('start'); return; }
    if (t.closest('#start-unrestricted-btn')) { action(startUnrestricted); return; }
    if (t.closest('#submit-btn') && !t.closest('#typed-form')) submit();
    if (t.closest('#dont-know')) submit('dont_know');
    if (t.closest('#continue-btn')) action(acknowledge);
    if (t.closest('#explain-btn')) explain();
    if (t.closest('#flag-btn')) flagForm();
    if (t.closest('#retry-btn')) action(screen === 'content' ? exercise : retryAction || exercise);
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
    if (screen === 'exercise' && view && view.kind === 'stacked' && !busy && !view.busy && e.target.closest && e.target.closest('.option')) {
      // Digits and arrows work inside the focused list only; Tab moves to the next control.
      var current = e.target.closest('.option'), group = Array.from(current.parentNode.querySelectorAll('.option'));
      if (/^[1-4]$/.test(e.key)) { e.preventDefault(); var picked = group[Number(e.key) - 1]; if (picked) select(picked.dataset.option, picked.dataset.control); return; }
      if (['ArrowDown', 'ArrowRight', 'ArrowUp', 'ArrowLeft'].includes(e.key)) {
        e.preventDefault(); var step2 = ['ArrowDown', 'ArrowRight'].includes(e.key) ? 1 : -1, next = group[(group.indexOf(current) + step2 + group.length) % group.length];
        select(next.dataset.option, next.dataset.control); return;
      }
      if (e.key === 'Enter') { e.preventDefault(); submit(); }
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
