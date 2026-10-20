// HTML builders for each screen. Each returns a string; app.js inserts it and handles events by delegation.
window.Views = (function () {
  var M = { start: { budgets: [10, 15, 20].map(function (min) { return { min: min }; }), situations: ['Jobcenter', 'Arzt'] } };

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

  // Shared with the server's raw_text limit (counted in code points) and the field's maxlength.
  var ANSWER_MAX = 256;
  var FIELD_MESSAGE = {
    blank: 'Спершу введіть форму слова.',
    tooLong: 'Відповідь задовга: можна ввести не більше ' + ANSWER_MAX + ' символів.',
    rejected: 'Сервер не прийняв цю відповідь. Перевірте текст і надішліть ще раз.'
  };

  function start(prefs, offline) {
    var budgets = M.start.budgets.map(function (b) {
      return '<label class="choice"><input type="radio" name="budget" value="' + b.min + '"' + (prefs.budget === b.min ? ' checked' : '') + '>' +
        '<span class="choice-title"><span class="choice-num">' + b.min + '</span> <span class="choice-unit">хв</span></span></label>';
    }).join('');
    var chips = M.start.situations.map(function (s) {
      return '<button type="button" class="chip" data-situation="' + esc(s) + '" aria-pressed="' + (prefs.situation === s) + '">' + esc(s) + '</button>';
    }).join('');
    return (offline
      ? '<div class="banner" role="status"><strong>Немає зв\'язку з сервером.</strong> Сесію зараз не можна почати. Ми автоматично спробуємо підключитися знову.</div>'
      : '') +
      '<section class="screen" aria-labelledby="start-title">' +
      '<h1 id="start-title" tabindex="-1">Нова сесія</h1>' +
      '<p class="lead">Система сама добере завдання. Виберіть тривалість сесії і, якщо хочете, на чому зосередитись.</p>' +
      '<form id="start-form" novalidate>' +
        '<fieldset class="field"><legend>Тривалість</legend><div class="choices">' + budgets + '</div></fieldset>' +
        '<div class="field">' +
          '<label class="label" for="focus-input">На чому зосередитись <span class="hint">(необов\'язково)</span></label>' +
          '<input class="input" id="focus-input" type="text" placeholder="Наприклад: Jobcenter" autocomplete="off" value="' + esc(prefs.focus) + '" aria-describedby="focus-hint">' +
          '<p class="hint" id="focus-hint">Розпізнаються лише відомі теми й навички. Якщо запит не розпізнано, сесія піде без фокусу.</p>' +
        '</div>' +
        '<fieldset class="field"><legend>Ситуація <span class="hint">(демо)</span></legend><div class="chips">' + chips + '</div></fieldset>' +
        '<p class="due-strip">Час сесії розподілиться між новим матеріалом і повторенням.</p>' +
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

  function footer(view, kind, count) {
    var canSubmit = kind === 'typed' ? !view.busy : (view.selected !== null && !view.busy);
    var keys = kind === 'mc' ? '1–' + count + ' вибрати, Enter перевірити' : 'Enter перевірити';
    return '<div class="footer-row">' +
      '<p class="keys" aria-hidden="true">' + keys + '</p>' +
      '<button type="button" class="btn btn--secondary" id="dont-know"' + (view.busy ? ' disabled' : '') + '>Не знаю</button>' +
      '<button type="' + (kind === 'typed' ? 'submit' : 'button') + '" class="btn btn--primary" id="submit-btn"' + (canSubmit ? '' : ' disabled') + '>' +
        (view.busy ? SPIN + ' Перевіряємо…' : 'Перевірити') +
      '</button></div>' +
      (view.busy ? '<p class="pending-note" id="pending" tabindex="-1" role="status">Відповідь надіслано, зачекайте на результат.</p>' : '');
  }

  // The card holds the item; the footer sits below it and stays pinned on phones. Typed items wrap both in the answer form.
  function shell(item, view, pos, body, footerHtml, typed) {
    var tags = '<div class="tags"><span class="tag">' + esc(item.kind) + '</span><span class="tag tag--muted">' + esc(item.skill.label) + '</span>' +
      (item.situation ? '<span class="tag tag--muted">' + esc(({ general: 'Загальне', appointments: 'Зустрічі', work: 'Робота', housing: 'Житло', shopping: 'Покупки', travel: 'Подорожі' })[item.situation] || item.situation) + '</span>' : '') + '</div>';
    var pct100 = Math.round(pos.used / pos.budget * 100);
    var card = '<div class="card">' + tags + body + '</div>' + footerHtml;
    return '<section class="screen" aria-labelledby="exercise-title">' +
      '<h1 class="visually-hidden" id="exercise-title" tabindex="-1">Завдання</h1>' +
      '<div class="session-bar"><span>Завдання ' + (pos.index + 1) + '</span><span>Залишилось ' + pos.minutesLeft + ' хв</span></div>' +
      '<div class="track" role="progressbar" aria-label="Використаний час сесії" aria-valuemin="0" aria-valuemax="' + pos.budget + '" aria-valuenow="' + pos.used + '">' +
        '<div class="track-fill" style="width:' + pct100 + '%"></div></div>' +
      (typed ? '<form id="typed-form" class="typed" novalidate>' + card + '</form>' : card) +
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
      '<div class="options" role="radiogroup" aria-labelledby="instruction">' + options + '</div>';
    return shell(item, view, pos, body, footer(view, 'mc', item.options.length), false);
  }

  function exerciseTyped(item, view, pos) {
    var busy = view.busy;
    var body =
      '<p class="instruction" id="instruction">' + esc(item.instruction) + '</p>' +
      '<p class="prompt" lang="de">' + promptHtml(item) + '</p>' +
      (item.hint ? '<p class="hint">Підказка: <span lang="de">' + esc(item.hint) + '</span></p>' : '') +
      '<label class="label" for="answer">Форма слова</label>' +
      '<input class="input input--german" id="answer" name="answer" type="text" lang="de" autocomplete="off" autocapitalize="none" spellcheck="false"' +
        ' maxlength="' + ANSWER_MAX + '" value="' + esc(view.value) + '" aria-describedby="chars-hint' + (view.fieldError ? ' answer-error' : '') + '"' +
        (view.fieldError ? ' aria-invalid="true"' : '') + (busy ? ' readonly' : '') + '>' +
      '<div class="chars" role="group" aria-label="Символи німецької мови">' +
        ['ä', 'ö', 'ü', 'ß'].map(function (c) {
          return '<button type="button" class="char" data-char="' + c + '"' + (busy ? ' disabled' : '') + '>' + c + '</button>';
        }).join('') +
      '</div>' +
      '<p class="hint" id="chars-hint">Кнопки ä, ö, ü, ß вставляють літеру в поле.</p>' +
      (view.fieldError ? '<p class="field-error" id="answer-error" role="alert">' + FIELD_MESSAGE[view.fieldError] + '</p>' : '');
    return shell(item, view, pos, body, footer(view, 'typed'), true);
  }

  function feedback(fb, item, explaining) {
    var ok = fb.verdict === 'correct';
    var uncertain = fb.verdict !== 'correct' && fb.verdict !== 'incorrect';
    var sentence = '<p class="prompt" lang="de">' + promptHtml(item, '<span class="gap gap--ok" lang="de">' + esc(fb.filled) + '</span>') + '</p>';
    var compare = '<dl class="compare">' +
      '<div><dt>Ваша відповідь</dt><dd lang="de"' + (ok || uncertain ? '' : ' class="is-wrong"') + '>' + esc(fb.your_answer) + '</dd></div>' +
      (ok ? '' : '<div><dt>Правильна форма</dt><dd lang="de" class="is-ok">' + fb.accepted.map(esc).join(' / ') + '</dd></div>') +
      '</dl>';
    // One rail cell per feature the diagnosis returns; --i staggers the status bars.
    var diagnosis = '<h2 class="panel-title">Розбір відповіді</h2><ul class="diagnosis">' + fb.diagnosis.map(function (d, i) {
      var good = d.status === 'ok', neutral = d.status === 'unknown';
      var note = neutral && fb.verdict === 'incorrect' && fb.skill_scoreable === false ? 'Не зараховано: замало даних, помилку не зараховано' : d.note;
      var glyph = neutral ? '<span class="feature__mark" aria-hidden="true">?</span>' : good ? ICON.ok : ICON.no;
      return '<li class="feature ' + (neutral ? 'feature--neutral' : good ? 'feature--ok' : 'feature--error') + '" style="--i:' + i + '">' +
        '<span class="feature__head">' + glyph + '<strong>' + esc(d.feature) + ':</strong></span> ' +
        '<span class="feature__note">' + esc(note) + '</span></li>';
    }).join('') + '</ul>';
    return '<section class="screen" aria-labelledby="feedback-title">' +
      '<div class="card">' +
        '<h1 class="verdict ' + (uncertain ? 'verdict--uncertain' : ok ? 'verdict--correct' : 'verdict--incorrect') + '" id="feedback-title" tabindex="-1">' +
          (uncertain ? '<span aria-hidden="true">?</span>' : ok ? ICON.ok : ICON.no) + ' ' + (ok ? 'Правильно' : uncertain ? (fb.verdict === 'ambiguous' ? 'Неоднозначна відповідь' : 'Не вдалося визначити') : 'Неправильно') + '</h1>' +
        sentence + compare + diagnosis +
        '<p class="explanation">' + esc(fb.explanation) + '</p>' +
        '<div class="ledger">' +
          '<p class="skill-update">Оцінка навички «' + esc(fb.skill.label) + '»: було ' + num(fb.skill.before) + ', стало ' + num(fb.skill.after) + '.</p>' +
          '<div class="ledger__track" aria-hidden="true">' +
            '<span class="ledger__mark ledger__mark--was" style="left:' + pct(fb.skill.before) + '%"></span>' +
            '<span class="ledger__mark ledger__mark--now" style="left:' + pct(fb.skill.after) + '%"></span>' +
          '</div>' +
        '</div>' +
        (uncertain ? '<p class="note">Щоб оцінити помилку, даних замало. Це не означає, що відповідь неправильна.</p>' : '') +
        '<div class="actions"><button type="button" class="btn btn--secondary" id="explain-btn"' + (explaining ? ' disabled' : '') + '>Пояснити</button><button type="button" class="btn btn--secondary" id="flag-btn">Повідомити про помилку в завданні</button></div>' +
        '<div id="explanation-status" role="status">' + (explaining ? 'Завантажуємо пояснення…' : '') + '</div><div id="report-container"></div>' +
      '</div>' +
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
      '<p class="lead">Тривалість сесії — ' + s.budget_min + ' хв. Нижче видно, як змінилися оцінки навичок.</p>' +
      '<div class="stats">' +
        stat(s.items_answered, 'відповідей') +
        stat(s.items_correct + ' з ' + s.items_answered, 'правильних відповідей') +
        stat(s.items_done, 'завдань завершено') +
      '</div>' +
      '<div class="columns">' +
        '<section><h2 class="panel-title">Що покращилось</h2><ul class="delta-list">' + deltas(s.strengthened) + '</ul></section>' +
        '<section><h2 class="panel-title">Що варто повторити</h2><ul class="delta-list">' + deltas(s.weakened) + '</ul></section>' +
      '</div>' +
      '<section class="next-review"><h2 class="panel-title">Наступне повторення</h2><p>Коли повторювати наступного разу, поки не розраховано. Поточні оцінки — у розділі «Прогрес».</p></section>' +
      '<p class="note">Це оцінки моделі, а не тест чи підсумкова оцінка. Наскільки вони точні, поки не розраховується.</p>' +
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
        '<p class="lead">Пройдіть першу сесію, і тут з\'являться оцінки навичок та слова для повторення.</p>' +
        '<div class="actions"><a class="btn btn--primary" href="#/start">Почати сесію</a></div>' +
      '</section>';
    }
    // The bar shows only the computed mastery value; a dashed bar marks a prior estimate with no answers yet.
    var skills = p.skills.map(function (s) {
      return '<li class="skill-row">' +
        '<div><div class="skill-name">' + esc(s.label) + '</div><div class="skill-meta">' + (s.answered ? 'Оновлено за вашими відповідями' : 'Початкова оцінка: відповідей ще немає') + '</div></div>' +
        '<div class="meter' + (s.answered ? '' : ' meter--prior') + '" aria-hidden="true">' +
          '<span class="meter-fill" style="width:' + pct(s.mastery) + '%"></span>' +
        '</div>' +
        '<div class="skill-value">' + num(s.mastery) + '</div>' +
      '</li>';
    }).join('');
    var words = p.words.map(function (w) {
      return '<tr><td><span lang="de">' + esc(w.lexeme) + '</span>' + (w.skill_label ? '<div class="skill-meta">' + esc(w.skill_label) + '</div>' : '') + '</td><td class="num">' + num(w.recall) + '</td></tr>';
    }).join('');
    return '<section class="screen screen--wide" aria-labelledby="progress-title">' +
      '<h1 id="progress-title" tabindex="-1">Прогрес</h1>' +
      '<p class="lead">Це оцінки моделі, а не тест чи рейтинг. Якщо відповідей на навичку ще немає, показано початкову оцінку.</p>' +
      '<h2 class="panel-title">Граматичні навички</h2>' +
      '<p class="legend">Пунктирна — початкова оцінка</p>' +
      '<ul class="skills">' + skills + '</ul>' +
      '<h2 class="panel-title">Слова, з якими ви працювали</h2>' +
      '<table class="table">' +
        '<caption>Слів до повторення зараз: ' + p.words_due + '. У таблиці — усі слова, з якими ви вже працювали.</caption>' +
        '<thead><tr><th scope="col">Слово і навичка</th><th scope="col" class="num">Ймовірність згадати</th></tr></thead>' +
        '<tbody>' + words + '</tbody>' +
      '</table>' +
      '<h2 class="panel-title forecast-title">Прогноз пам\'яті</h2>' +
      '<p class="forecast">Прогноз на майбутнє поки не розраховується.</p>' +
    '</section>';
  }

  function login(message) {
    return '<section class="screen"><h1 id="login-title" tabindex="-1">Локальний доступ</h1><p class="lead">Введіть ключ доступу, налаштований для локального застосунку. Це не ключ провайдера.</p><form id="login-form"><label class="label" for="secret">Ключ доступу</label><input class="input" id="secret" type="password" autocomplete="off" required><p role="alert">' + esc(message || '') + '</p><div class="actions"><button class="btn btn--primary" id="login-btn">Підключитися</button></div></form></section>';
  }

  function pending(p, empty) {
    return '<section class="screen state-panel"><h1 id="content-title" tabindex="-1">' + (empty ? 'Банк завдань порожній' : 'Очікуємо перевірений матеріал') + '</h1><p class="lead">' + esc(p.message || 'Готового завдання для цього фокусу поки немає.') + '</p><p class="pending-note" role="status">' + (p.job_status === 'pending' ? 'Сервіс генерації недоступний, або запит чекає на перевірку оператором. Неперевірені завдання ми не показуємо.' : 'Запит збережено. Кнопка «Оновити стан» не запускає нову генерацію.') + '</p><div class="actions"><button class="btn btn--primary" id="retry-btn">Оновити стан</button><button class="btn btn--secondary" id="end-btn">Підсумок сесії</button></div></section>';
  }

  function error(message) {
    return '<section class="screen state-panel state-panel--error" aria-labelledby="error-title" role="alert">' +
      '<h1 id="error-title" tabindex="-1">Не вдалося виконати запит</h1>' +
      '<p>' + esc(message || 'Сервер не відповів. Збережені відповіді не втрачено, а повторна спроба надішле той самий запит.') + '</p>' +
      '<div class="actions">' +
        '<button type="button" class="btn btn--primary" id="retry-btn">Спробувати ще раз</button>' +
        '<button type="button" class="btn btn--secondary" id="end-btn">Підсумок сесії</button>' +
      '</div>' +
    '</section>';
  }

  function loading() {
    return '<section class="screen" aria-labelledby="loading-title">' +
      '<h1 class="visually-hidden" id="loading-title" tabindex="-1">Завантаження</h1>' +
      '<p class="status-line" role="status">' + SPIN + ' Завантажуємо дані…</p>' +
      '<div class="skeleton" aria-hidden="true"><span class="skeleton__bar skeleton__bar--short"></span><span class="skeleton__bar skeleton__bar--prompt"></span><span class="skeleton__bar skeleton__bar--long"></span></div>' +
    '</section>';
  }

  function missing() {
    return '<section class="screen state-panel" aria-labelledby="missing-title">' +
      '<h1 id="missing-title" tabindex="-1">Збережену сесію не знайдено</h1>' +
      '<p>Сервер не має цієї сесії, тому продовжити її не можна. Локальне посилання залишиться, доки ви його не приберете. Нову сесію без вашого рішення ми не створюємо.</p>' +
      '<div class="actions">' +
        '<button type="button" class="btn btn--primary" id="discard-btn">Прибрати локальне посилання й почати нову сесію</button>' +
        '<button type="button" class="btn btn--secondary" id="check-btn">Перевірити ще раз</button>' +
      '</div>' +
    '</section>';
  }

  return {
    answerMax: ANSWER_MAX,
    fieldMessage: function (code) { return FIELD_MESSAGE[code]; },
    login: login,
    missing: missing,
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
