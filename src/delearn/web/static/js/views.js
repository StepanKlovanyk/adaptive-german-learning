// HTML builders for each screen. Each returns a string; app.js inserts it and handles events by delegation.
window.Views = (function () {
  var M = { start: { budgets: [10, 15, 20].map(function (min) { return { min: min, note: 'Час для практики' }; }), situations: ['Jobcenter', 'Arzt'] } };

  function esc(value) {
    return String(value).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  // Ukrainian decimal comma.
  function num(value, digits) {
    return Number(value).toFixed(digits === undefined ? 2 : digits).replace('.', ',');
  }

  function pct(value) {
    return (value * 100).toFixed(1);
  }

  var ICON = {
    ok: '<svg class="icon" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3 3 7-7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    no: '<svg class="icon" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>'
  };
  var SPIN = '<span class="spinner" aria-hidden="true"></span>';

  function start(prefs, offline) {
    var budgets = M.start.budgets.map(function (b) {
      return '<label class="choice"><input type="radio" name="budget" value="' + b.min + '"' + (prefs.budget === b.min ? ' checked' : '') + '>' +
        '<span class="choice-title">' + b.min + ' хв</span>' +
        '<span class="choice-note">' + esc(b.note) + '</span></label>';
    }).join('');
    var chips = M.start.situations.map(function (s) {
      return '<button type="button" class="chip" data-situation="' + esc(s) + '" aria-pressed="' + (prefs.situation === s) + '">' + esc(s) + '</button>';
    }).join('');
    return (offline
      ? '<div class="banner" role="status"><strong>Немає зв\'язку з сервером.</strong> Сесію зараз не можна почати. Спроба підключення повториться автоматично.</div>'
      : '') +
      '<section class="screen" aria-labelledby="start-title">' +
      '<h1 id="start-title" tabindex="-1">Нова сесія</h1>' +
      '<p class="lead">Система сама обере наступне завдання. Оберіть час і, за бажанням, фокус сесії.</p>' +
      '<form id="start-form" novalidate>' +
        '<fieldset class="field"><legend>Час сесії</legend><div class="choices">' + budgets + '</div></fieldset>' +
        '<div class="field">' +
          '<label class="label" for="focus-input">Фокус сесії <span class="hint">(необов\'язково)</span></label>' +
          '<input class="input" id="focus-input" type="text" placeholder="Наприклад: Jobcenter" autocomplete="off" value="' + esc(prefs.focus) + '" aria-describedby="focus-hint">' +
          '<p class="hint" id="focus-hint">Демо-фільтр за відомими темами й навичками. Нерозпізнаний запит не змінює фокус.</p>' +
        '</div>' +
        '<fieldset class="field"><legend>Ситуація <span class="hint">(демо)</span></legend><div class="chips">' + chips + '</div></fieldset>' +
        '<p class="due-strip">Планувальник ділить час між новим матеріалом і повтореннями.</p>' +
        '<div class="footer-row footer-row--end">' +
          '<button type="submit" class="btn btn--primary" id="start-btn"' + (offline ? ' disabled' : '') + '>Почати сесію</button>' +
        '</div>' +
      '</form></section>';
  }

  // Sentence with the gap. `filled` is inline HTML for a filled gap; empty gap otherwise.
  function promptHtml(item, filled) {
    var gap = filled || '<span class="gap" lang="uk"><span class="visually-hidden">пропуск</span></span>';
    var sep = /^[.,;!?]/.test(item.after) ? '' : ' ';
    return esc(item.before) + ' ' + gap + sep + esc(item.after);
  }

  function footer(view, kind) {
    var canSubmit = kind === 'typed' ? !view.busy : (view.selected !== null && !view.busy);
    var keys = kind === 'mc' ? '1–4 вибрати · Enter перевірити' : 'Enter перевірити';
    return '<div class="footer-row">' +
      '<p class="keys" aria-hidden="true">' + keys + '</p>' +
      '<button type="button" class="btn btn--secondary" id="dont-know"' + (view.busy ? ' disabled' : '') + '>Не знаю</button>' +
      '<button type="' + (kind === 'typed' ? 'submit' : 'button') + '" class="btn btn--primary" id="submit-btn"' + (canSubmit ? '' : ' disabled') + '>' +
        (view.busy ? SPIN + ' Перевіряємо…' : 'Перевірити') +
      '</button></div>' +
      (view.busy ? '<p class="pending-note" id="pending" tabindex="-1" role="status">Відповідь надіслано. Перевіряємо, зачекайте.</p>' : '');
  }

  function shell(item, view, pos, body) {
    var tags = '<div class="tags"><span class="tag">' + esc(item.kind) + '</span><span class="tag tag--muted">' + esc(item.skill.label) + '</span>' +
      (item.situation ? '<span class="tag tag--muted">' + esc(({ general: 'Загальне', appointments: 'Зустрічі', work: 'Робота', housing: 'Житло', shopping: 'Покупки', travel: 'Подорожі' })[item.situation] || item.situation) + '</span>' : '') + '</div>';
    var pct100 = Math.round(pos.used / pos.budget * 100);
    return '<section class="screen" aria-labelledby="exercise-title">' +
      '<h1 class="visually-hidden" id="exercise-title" tabindex="-1">Завдання</h1>' +
      '<div class="session-bar"><span>Завдання ' + (pos.index + 1) + '</span><span>Залишилось ' + pos.minutesLeft + ' хв</span></div>' +
      '<div class="track" role="progressbar" aria-label="Використаний час сесії" aria-valuemin="0" aria-valuemax="' + pos.budget + '" aria-valuenow="' + pos.used + '">' +
        '<div class="track-fill" style="width:' + pct100 + '%"></div></div>' +
      '<div class="card">' + tags + body + '</div>' +
    '</section>';
  }

  function exerciseMc(item, view, pos) {
    var options = item.options.map(function (o, i) {
      var checked = view.selected === o.id;
      var focusable = view.selected === null ? i === 0 : checked;
      return '<button type="button" class="option" role="radio" aria-checked="' + checked + '" tabindex="' + (focusable ? 0 : -1) + '" data-option="' + esc(o.id) + '"' + (view.busy ? ' disabled' : '') + '>' +
        '<span class="kbd" aria-hidden="true">' + (i + 1) + '</span>' +
        '<span class="option-text" lang="de">' + esc(o.text) + '</span></button>';
    }).join('');
    var body =
      '<p class="instruction" id="instruction">' + esc(item.instruction) + '</p>' +
      '<p class="prompt" lang="de">' + promptHtml(item) + '</p>' +
      '<div class="options" role="radiogroup" aria-labelledby="instruction">' + options + '</div>' +
      footer(view, 'mc');
    return shell(item, view, pos, body);
  }

  function exerciseTyped(item, view, pos) {
    var busy = view.busy;
    var body =
      '<p class="instruction" id="instruction">' + esc(item.instruction) + '</p>' +
      '<p class="prompt" lang="de">' + promptHtml(item) + '</p>' +
      (item.hint ? '<p class="hint">Підказка: <span lang="de">' + esc(item.hint) + '</span></p>' : '') +
      '<form id="typed-form" class="typed" novalidate>' +
        '<label class="label" for="answer">Форма слова</label>' +
        '<input class="input input--german" id="answer" name="answer" type="text" lang="de" autocomplete="off" autocapitalize="none" spellcheck="false"' +
          ' maxlength="256" value="' + esc(view.value) + '" aria-describedby="chars-hint' + (view.fieldError ? ' answer-error' : '') + '"' +
          (view.fieldError ? ' aria-invalid="true"' : '') + (busy ? ' readonly' : '') + '>' +
        '<div class="chars" role="group" aria-label="Символи німецької мови">' +
          ['ä', 'ö', 'ü', 'ß'].map(function (c) {
            return '<button type="button" class="char" data-char="' + c + '"' + (busy ? ' disabled' : '') + '>' + c + '</button>';
          }).join('') +
        '</div>' +
        '<p class="hint" id="chars-hint">Умлаути (ä, ö, ü) і ß вводьте як є.</p>' +
        (view.fieldError ? '<p class="field-error" id="answer-error" role="alert">Спершу введіть форму слова.</p>' : '') +
        footer(view, 'typed') +
      '</form>';
    return shell(item, view, pos, body);
  }

  function feedback(fb, item) {
    var ok = fb.verdict === 'correct';
    var uncertain = fb.verdict !== 'correct' && fb.verdict !== 'incorrect';
    var sentence = '<p class="prompt" lang="de">' + promptHtml(item, '<span class="gap gap--ok" lang="de">' + esc(fb.filled) + '</span>') + '</p>';
    var compare = '<dl class="compare">' +
      '<div><dt>Ваша відповідь</dt><dd lang="de"' + (ok || uncertain ? '' : ' class="is-wrong"') + '>' + esc(fb.your_answer) + '</dd></div>' +
      (ok ? '' : '<div><dt>Прийнятна форма</dt><dd lang="de" class="is-ok">' + fb.accepted.map(esc).join(' / ') + '</dd></div>') +
      '</dl>';
    var diagnosis = '<h2 class="panel-title">Діагностика</h2><ul class="diagnosis">' + fb.diagnosis.map(function (d) {
      var good = d.status === 'ok', neutral = d.status === 'unknown';
      return '<li class="feature ' + (neutral ? 'feature--neutral' : good ? 'feature--ok' : 'feature--error') + '">' + (neutral ? '<span aria-hidden="true">?</span>' : good ? ICON.ok : ICON.no) +
        '<span><strong>' + esc(d.feature) + ':</strong> ' + esc(d.note) + '</span></li>';
    }).join('') + '</ul>';
    return '<section class="screen" aria-labelledby="feedback-title">' +
      '<h1 class="verdict ' + (uncertain ? 'verdict--uncertain' : ok ? 'verdict--correct' : 'verdict--incorrect') + '" id="feedback-title" tabindex="-1">' +
        (uncertain ? '<span aria-hidden="true">?</span>' : ok ? ICON.ok : ICON.no) + ' ' + (ok ? 'Правильно' : uncertain ? (fb.verdict === 'ambiguous' ? 'Неоднозначна відповідь' : 'Не вдалося визначити') : 'Неправильно') + '</h1>' +
      sentence + compare + diagnosis +
      '<p class="explanation">' + esc(fb.explanation) + '</p>' +
      '<p class="skill-update">Навичка «' + esc(fb.skill.label) + '»: оцінка ' + num(fb.skill.before) + ' → ' + num(fb.skill.after) + '.</p>' +
      (uncertain ? '<p class="note">Недостатньо певних ознак для оцінки помилки. Невизначеність не означає неправильну відповідь.</p>' : '') +
      '<div class="actions"><button type="button" class="btn btn--secondary" id="explain-btn">Пояснити</button><button type="button" class="btn btn--secondary" id="flag-btn">Повідомити про помилку</button></div><div id="extra-status" role="status"></div>' +
      '<div class="footer-row">' +
        '<p class="keys" aria-hidden="true">Enter далі</p>' +
        '<button type="button" class="btn btn--primary" id="continue-btn">Далі</button>' +
      '</div>' +
    '</section>';
  }

  function summary(s) {
    function stat(value, label) {
      return '<div class="stat"><div class="stat-value">' + esc(value) + '</div><div class="stat-label">' + esc(label) + '</div></div>';
    }
    function deltas(rows) {
      return rows.map(function (r) {
        return '<li><span>' + esc(r.label) + '</span><span class="delta">' + num(r.before) + ' → ' + num(r.after) + '</span></li>';
      }).join('');
    }
    return '<section class="screen screen--wide" aria-labelledby="summary-title">' +
      '<h1 id="summary-title" tabindex="-1">' + (s.status === 'active' ? 'Підсумок сесії' : 'Сесію завершено') + '</h1>' +
      '<p class="lead">Ліміт сесії ' + s.budget_min + ' хв. Нижче — що змінила ця сесія в оцінках моделі.</p>' +
      '<div class="stats">' +
        stat(s.items_answered, 'відповідей') +
        stat(s.items_correct + ' з ' + s.items_answered, 'правильних відповідей') +
        stat(s.items_done, 'підтверджено') +
      '</div>' +
      '<div class="columns">' +
        '<section><h2 class="panel-title">Що зміцнилось</h2><ul class="delta-list">' + deltas(s.strengthened) + '</ul></section>' +
        '<section><h2 class="panel-title">Що потребує повторення</h2><ul class="delta-list">' + deltas(s.weakened) + '</ul></section>' +
      '</div>' +
      '<section class="next-review"><h2 class="panel-title">Наступне повторення</h2><p>Час наступного повторення не визначено. Перегляньте поточні оцінки у прогресі.</p></section>' +
      '<p class="note">Цифри — оцінки моделі, а не підсумкова оцінка і не тест. Інтервали невизначеності не визначено.</p>' +
      '<div class="actions">' +
        '<button type="button" class="btn btn--primary" id="new-session">Нова сесія</button>' +
        '<a class="btn btn--secondary" href="#/progress">Переглянути прогрес</a>' +
      '</div>' +
    '</section>';
  }

  function progress(p) {
    if (!p) {
      return '<section class="screen state-panel" aria-labelledby="progress-title">' +
        '<h1 id="progress-title" tabindex="-1">Ще немає даних</h1>' +
        '<p class="lead">Пройдіть першу сесію, і тут з\'являться оцінки навичок і слова до повторення.</p>' +
        '<div class="actions"><a class="btn btn--primary" href="#/start">Почати сесію</a></div>' +
      '</section>';
    }
    var skills = p.skills.map(function (s) {

      return '<li class="skill-row">' +
        '<div><div class="skill-name">' + esc(s.label) + '</div><div class="skill-meta">' + (s.parameter_status === 'fitted' ? 'Оцінені параметри' : 'Початкові параметри') + '</div></div>' +
        '<div class="meter" aria-hidden="true">' +
          '<span class="meter-mark" style="left:' + pct(s.mastery) + '%"></span>' +
        '</div>' +
        '<div class="skill-value">' + num(s.mastery) + '</div>' +
      '</li>';
    }).join('');
    var words = p.words.map(function (w) {
      return '<tr><td lang="de">' + esc(w.lexeme) + '</td><td class="num">' + num(w.recall) + '</td></tr>';
    }).join('');
    return '<section class="screen screen--wide" aria-labelledby="progress-title">' +
      '<h1 id="progress-title" tabindex="-1">Прогрес</h1>' +
      '<p class="lead">Оцінки моделі. Інтервали невизначеності не визначено. Це не тест і не рейтинг.</p>' +
      '<h2 class="panel-title">Граматичні навички</h2>' +
      '<ul class="skills">' + skills + '</ul>' +
      '<h2 class="panel-title">Введені слова</h2>' +
      '<table class="table">' +
        '<caption>До повторення зараз: ' + p.words_due + '. Показано всі введені одиниці.</caption>' +
        '<thead><tr><th scope="col">Слово</th><th scope="col" class="num">Ймовірність згадати</th></tr></thead>' +
        '<tbody>' + words + '</tbody>' +
      '</table>' +
      '<h2 class="panel-title forecast-title">Прогноз пам\'яті</h2>' +
      '<p class="forecast">Прогноз на майбутній час не визначено.</p>' +
    '</section>';
  }

  function login(message) {
    return '<section class="screen"><h1 id="login-title" tabindex="-1">Локальний доступ</h1><p class="lead">Введіть ключ доступу, налаштований для локального застосунку. Це не ключ провайдера.</p><form id="login-form"><label class="label" for="secret">Ключ доступу</label><input class="input" id="secret" type="password" autocomplete="off" required><p role="alert">' + esc(message || '') + '</p><div class="actions"><button class="btn btn--primary" id="login-btn">Підключитися</button></div></form></section>';
  }

  function pending(p, empty) {
    return '<section class="screen state-panel"><h1 id="content-title" tabindex="-1">' + (empty ? 'Банк завдань порожній' : 'Очікуємо перевірений матеріал') + '</h1><p class="lead">' + esc(p.message || 'Готового завдання для цього фокусу поки немає.') + '</p><p class="pending-note" role="status">' + (p.job_status === 'pending' ? 'Сервіс генерації недоступний або запит потребує перевірки оператором. Неперевірені завдання не показуємо.' : 'Запит збережено. Оновлення стану не запускає нових викликів генерації.') + '</p><div class="actions"><button class="btn btn--primary" id="retry-btn">Оновити стан</button><button class="btn btn--secondary" id="end-btn">Підсумок сесії</button></div></section>';
  }

  function error(message) {
    return '<section class="screen state-panel state-panel--error" aria-labelledby="error-title" role="alert">' +
      '<h1 id="error-title" tabindex="-1">Не вдалося завантажити завдання</h1>' +
      '<p>' + esc(message || 'Сервер не відповів. Збережені сервером відповіді не втрачено. Повторення використовує той самий запит.') + '</p>' +
      '<div class="actions">' +
        '<button type="button" class="btn btn--primary" id="retry-btn">Спробувати ще раз</button>' +
        '<button type="button" class="btn btn--secondary" id="end-btn">Підсумок сесії</button>' +
      '</div>' +
    '</section>';
  }

  function loading() {
    return '<section class="screen" aria-labelledby="loading-title">' +
      '<h1 class="visually-hidden" id="loading-title" tabindex="-1">Завантаження</h1>' +
      '<p class="status-line" role="status">' + SPIN + ' Завантажуємо наступне завдання…</p>' +
    '</section>';
  }

  return {
    login: login,
    pending: pending,
    esc: esc,
    start: start,
    exerciseMc: exerciseMc,
    exerciseTyped: exerciseTyped,
    feedback: feedback,
    summary: summary,
    progress: progress,
    error: error,
    loading: loading
  };
})();
