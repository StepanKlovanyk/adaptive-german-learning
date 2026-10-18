// Learner routing and durable request identities. No grading or answer keys live here.
(function () {
  'use strict';
  var Api = window.Api, V = window.Views, main = document.getElementById('main');
  var storageKey = 'delearn-local-action-v1';
  var saved;
  try { saved = JSON.parse(localStorage.getItem(storageKey) || '{}'); } catch (_) { saved = {}; }
  var state = saved, session = null, view = null, feedback = null;
  var prefs = { budget: 10, situation: null, focus: '' };
  var screen = '', busy = false, epoch = 0, retryAction = null, reconnect = null;
  // explaining: the optional explanation in flight, {answerId, failed}; report: the open report form, {answerId, text}.
  var explaining = null, report = null;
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
  function persist() {
    tick();
    try { localStorage.setItem(storageKey, JSON.stringify(state)); }
    catch (_) { throw new Error('Для безпечного повторного надсилання потрібне локальне сховище браузера.'); }
  }
  setInterval(function () { if (state.item) { try { persist(); } catch (_) {} } }, 1000);
  document.addEventListener('visibilitychange', function () { tick(); });
  window.addEventListener('pagehide', function () { try { persist(); } catch (_) {} });
  function focus(id) { var el = document.getElementById(id); if (el) el.focus(); }
  function show(html, name, id) { main.innerHTML = html; screen = name; if (id) focus(id); }
  function nav(section) {
    document.querySelectorAll('[data-nav]').forEach(function (a) {
      if (a.dataset.nav === section) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    });
  }
  function go(path) {
    if (location.hash === '#/' + path) route(); else location.hash = '#/' + path;
  }
  function fail(error, retry) {
    retryAction = retry;
    if (error.status === 401) { show(V.login(), 'login', 'secret'); return; }
    show(V.error(error.message), 'error', 'error-title');
  }
  async function action(fn) {
    if (busy) return;
    busy = true;
    try { await fn(); } catch (error) { fail(error, fn); }
    finally { busy = false; }
  }
  function newView(item) {
    return { itemId: item.presentation_id, kind: item.type === 'multiple_choice' ? 'mc' : 'typed', selected: null, value: '', busy: false, fieldError: false };
  }
  function drawExercise() {
    var item = state.item;
    if (!view || view.itemId !== item.presentation_id) view = newView(item);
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
    show(V.feedback(result, item, explaining !== null && explaining.answerId === result.answer_id), 'feedback', 'continue-btn');
    if (report && report.answerId === result.answer_id) reportForm();
  }
  async function exercise() {
    var ticket = epoch;
    if (!state.sessionId) { go('start'); return; }
    show(V.loading(), 'loading', 'loading-title');
    session = await Api.get('/sessions/' + encodeURIComponent(state.sessionId));
    if (ticket !== epoch) return;
    if (session.pending_feedback) { drawFeedback(session.pending_feedback); return; }
    if (session.status !== 'active') { go('summary'); return; }
    // A completed acknowledgement is authoritative even if its response was lost.
    if (state.ack && !session.pending_feedback) { state.ack = null; state.pending = null; state.acknowledged = true; persist(); }
    var response = await Api.request('/sessions/' + encodeURIComponent(state.sessionId) + '/next');
    if (ticket !== epoch) return;
    if (response.status === 204) { go('summary'); return; }
    if (response.status === 202) {
      var readiness = await Api.get('/readiness');
      if (ticket !== epoch) return;
      show(V.pending(response.data, readiness.ready_items === 0), 'content', 'content-title');
      return;
    }
    var item = response.data;
    if (!state.item || state.item.presentation_id !== item.presentation_id) {
      state.item = item; state.pending = null; state.ack = null; state.acknowledged = false;
      timer = { active: 0, interrupted: 0 }; state.timer = timer; tickAt = performance.now(); view = null; persist();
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
  function insertChar(char) {
    var input = document.getElementById('answer'), at = input.selectionStart, end = input.selectionEnd;
    var next = input.value.slice(0, at) + char + input.value.slice(end);
    if (overLimit(next)) {
      view.fieldError = 'tooLong'; renderFieldError(input); input.focus(); return;
    }
    input.value = next; input.setSelectionRange(at + 1, at + 1); view.value = next;
    if (view.fieldError) { view.fieldError = fieldCode(next); renderFieldError(input); }
    input.focus();
  }
  // A definitive rejection (422) stores nothing. If this presentation is still open with no saved feedback,
  // drop the rejected identity and restore the raw text as an editable draft. A new key comes with the next submit.
  async function restoreRejected(pending) {
    if (pending.body.kind !== 'text') return false;
    var status = await Api.get('/sessions/' + encodeURIComponent(state.sessionId));
    if (status.pending_feedback || status.presentation_id !== pending.body.presentation_id) return false;
    state.pending = null; persist(); retryAction = null;
    if (!view || view.itemId !== pending.body.presentation_id) view = newView(state.item);
    view.busy = false; view.value = pending.body.raw_text; view.fieldError = 'rejected';
    drawExercise();
    return true;
  }
  async function sendAnswer() {
    if (view) { view.busy = true; drawExercise(); }
    var pending = state.pending, result;
    try { result = await Api.post('/answers', pending.body, pending.key); }
    catch (error) {
      if (error.status === 422 && await restoreRejected(pending)) return;
      throw error;
    }
    drawFeedback(result);
  }
  async function submit(kind) {
    if (busy || screen !== 'exercise' || !view || view.busy) return;
    if (kind !== 'dont_know' && view.kind === 'mc' && view.selected === null) return;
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
        kind: kind === 'dont_know' ? kind : view.kind === 'mc' ? 'choice' : 'text',
        raw_text: kind !== 'dont_know' && view.kind === 'typed' ? view.value : null,
        choice_id: kind !== 'dont_know' && view.kind === 'mc' ? view.selected : null,
        submitted_at_ms: Date.now(), elapsed_ms: Math.floor(timer.active), interruption_ms: Math.floor(timer.interrupted)
      } };
      persist();
      retryAction = sendAnswer;
      await sendAnswer();
    });
  }
  async function acknowledge() {
    if (!feedback) return;
    var button = document.getElementById('continue-btn'); if (button) button.disabled = true;
    tick();
    if (!state.ack) state.ack = { received_at_ms: Date.now(), elapsed_ms: Math.max(feedback.elapsed_ms, Math.floor(timer.active)), interruption_ms: Math.max(feedback.interruption_ms, Math.floor(timer.interrupted)) };
    persist();
    await Api.post('/feedback/' + encodeURIComponent(feedback.answer_id) + '/ack', state.ack);
    state.acknowledged = true; state.ack = null; state.pending = null; persist();
    feedback = null; view = null; report = null;
    await exercise();
  }
  async function start() {
    prefs.budget = Number(document.querySelector('input[name="budget"]:checked').value);
    prefs.focus = document.getElementById('focus-input').value;
    var parsed = await Api.post('/scope/parse', { text: prefs.focus + ' ' + (prefs.situation || '') });
    session = await Api.post('/sessions', { budget_seconds: prefs.budget * 60, topics: parsed.topics, skills: parsed.skills, format: 'auto' });
    state = { sessionId: session.id }; timer = { active: 0, interrupted: 0 }; view = null; feedback = null; persist();
    go('exercise');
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
        var s = await Api.get('/sessions/' + encodeURIComponent(state.sessionId) + '/summary');
        if (ticket !== epoch) return;
        show(V.summary(s), 'summary', 'summary-title'); return;
      }
      await Api.get('/readiness'); if (ticket !== epoch) return;
      show(V.start(prefs, false), 'start', 'start-title');
      if (state.sessionId) {
        var resume = document.createElement('button'); resume.className = 'btn btn--secondary'; resume.id = 'resume-btn'; resume.textContent = 'Повернутися до сесії'; main.querySelector('.footer-row').prepend(resume);
        var current = await Api.get('/sessions/' + encodeURIComponent(state.sessionId));
        if (current.pending_feedback && ticket === epoch) {
          document.getElementById('start-btn').disabled = true;
          var notice = document.createElement('p'); notice.className = 'pending-note'; notice.setAttribute('role', 'status');
          notice.textContent = 'Спершу перегляньте результат останньої відповіді й натисніть «Далі».';
          main.querySelector('#start-form').prepend(notice);
        }
      }
    } catch (error) {
      if (ticket !== epoch) return;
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
  // Optional explanation: no global lock. It writes only to its own status region, and only while the same
  // answer is still on screen. The Explain button stays disabled while the request is in flight.
  function explanationStatus(text) {
    document.getElementById('explanation-status').textContent = text;
  }
  async function explain() {
    var answerId = feedback.answer_id;
    if (explaining && explaining.answerId === answerId) return;
    var request = { answerId: answerId, failed: false };
    explaining = request;
    document.getElementById('explain-btn').disabled = true;
    explanationStatus('Завантажуємо пояснення…');
    var text;
    try {
      var r = await Api.post('/answers/' + encodeURIComponent(answerId) + '/explanation');
      text = r.explanation_uk || 'Додаткове пояснення недоступне. Усе, що вдалося перевірити за словником, показано вище.';
    } catch (_) {
      request.failed = true;
      text = 'Пояснення зараз недоступне. Результат перевірки й оцінка не змінилися.';
    } finally {
      if (explaining === request) explaining = null;
    }
    if (screen !== 'feedback' || !feedback || feedback.answer_id !== answerId) return;
    explanationStatus(text);
    document.getElementById('explain-btn').disabled = !request.failed;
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
    await Api.post('/bank/' + encodeURIComponent(feedback.item_id) + '/flag', { revision: state.item.revision, reason: reason, void_evidence: false });
    report = null;
    state.acknowledged = true; state.pending = null; state.ack = null; persist(); feedback = null; await exercise();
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
  main.addEventListener('input', function (e) {
    if (e.target.id === 'flag-reason') { report.text = e.target.value; return; }
    if (e.target.id !== 'answer' || !view) return;
    view.value = e.target.value;
    if (view.fieldError) { view.fieldError = fieldCode(view.value); renderFieldError(e.target); }
  });
  main.addEventListener('click', function (e) {
    var t = e.target, option = t.closest('.option');
    if (option) { select(option.dataset.option); return; }
    var ch = t.closest('.char');
    if (ch && view && !busy) { insertChar(ch.dataset.char); return; }
    var chip = t.closest('.chip');
    if (chip) {
      prefs.situation = chip.getAttribute('aria-pressed') === 'true' ? null : chip.dataset.situation;
      main.querySelectorAll('.chip').forEach(function (c) { c.setAttribute('aria-pressed', String(c.dataset.situation === prefs.situation)); }); return;
    }
    if (t.closest('#submit-btn') && !t.closest('#typed-form')) submit();
    if (t.closest('#dont-know')) submit('dont_know');
    if (t.closest('#continue-btn')) action(acknowledge);
    if (t.closest('#explain-btn')) explain();
    if (t.closest('#flag-btn')) flagForm();
    if (t.closest('#retry-btn')) action(retryAction || exercise);
    if (t.closest('#end-btn')) go('summary');
    if (t.closest('#new-session')) go('start');
    if (t.closest('#resume-btn')) go('exercise');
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
  window.addEventListener('hashchange', route);
  route();
})();
