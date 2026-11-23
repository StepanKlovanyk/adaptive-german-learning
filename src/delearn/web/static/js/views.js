// HTML builders for each screen. Each returns a string; app.js inserts it and handles events by delegation.
window.Views = (function () {
  var M = {
    start: {
      budgets: [10, 15, 20].map(function (min) { return { min: min }; }),
      formats: [
        { value: 'auto', label: 'Авто (рекомендовано)', summary: 'авто' },
        { value: 'type_form', label: 'Лише введення', summary: 'лише введення' },
        { value: 'multiple_choice', label: 'Лише вибір варіанта', summary: 'лише вибір варіанта' }
      ]
    }
  };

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
  var TOPICS = {
    general: 'Загальне',
    appointments: 'Зустрічі',
    work: 'Робота',
    housing: 'Житло',
    shopping: 'Покупки',
    travel: 'Подорожі',
    authorities: 'Органи влади',
    health: 'Здоров\'я',
    job_search: 'Пошук роботи',
    education: 'Освіта',
    finance: 'Фінанси',
    children: 'Діти',
    media: 'Медіа',
    lessons: 'Заняття',
    mobility: 'Мобільність'
  };
  // Topics the packaged banks and their balance quotas cover (the twelve DTZ fields). The server also
  // accepts general, appointments and travel, but no task carries them, so they are not offered as chips.
  var OFFERED_TOPICS = ['work', 'housing', 'shopping', 'authorities', 'health', 'job_search', 'education', 'finance', 'children', 'media', 'lessons', 'mobility'];

  // Keyboard hint with key caps; the text content reads as one plain sentence.
  function kbd(label) { return '<kbd>' + label + '</kbd>'; }

  // Shared with the server's raw_text limit (counted in code points) and the field's maxlength.
  var ANSWER_MAX = 256;
  var FIELD_MESSAGE = {
    blank: 'Спершу введіть відповідь.',
    tooLong: 'Відповідь задовга: можна ввести не більше ' + ANSWER_MAX + ' символів.',
    rejected: 'Сервер не прийняв цю відповідь. Перевірте текст і надішліть ще раз.'
  };

  function scopeSummary(prefs, catalog) {
    var labels = (catalog && catalog.skillLabels) || {};
    var topicsText = prefs.topics.length
      ? prefs.topics.map(function (id) { return TOPICS[id] || id; }).join(', ')
      : 'будь-які';
    var skillsText = prefs.skills.length
      ? prefs.skills.map(function (id) { return labels[id] || id; }).join(', ')
      : 'обирає система';
    var fmt = M.start.formats.find(function (f) { return f.value === prefs.format; }) || M.start.formats[0];
    return prefs.budget + ' хв · Теми: ' + topicsText + ' · Завдання: ' + skillsText + ' · Формат: ' + fmt.summary;
  }

  function scopeHint(prefs) {
    if (prefs.topics.length > 0 && prefs.skills.length > 0) {
      return 'Чим вужчий вибір, тим імовірніше, що матеріалу не знайдеться.';
    }
    if (prefs.topics.length === 0 && prefs.skills.length === 0 && prefs.format === 'auto') {
      return 'Без обмежень система сама підбирає слабкі навички та повторення.';
    }
    return '';
  }

  function start(prefs, offline, catalog) {
    var topicIds = ((catalog && catalog.topics) || OFFERED_TOPICS)
      .filter(function (id) { return OFFERED_TOPICS.indexOf(id) !== -1; });
    var skillIds = (catalog && catalog.skills) || [];
    var skillLabels = (catalog && catalog.skillLabels) || {};
    var budgets = M.start.budgets.map(function (b) {
      return '<label class="choice"><input type="radio" name="budget" value="' + b.min + '"' + (prefs.budget === b.min ? ' checked' : '') + '>' +
        '<span class="choice-title"><span class="choice-num">' + b.min + '</span> <span class="choice-unit">хв</span></span></label>';
    }).join('');
    var topicChips = '<button type="button" class="chip" data-topic="" aria-pressed="' + (prefs.topics.length === 0) + '">Будь-яка тема</button>' +
      topicIds.map(function (id) {
        return '<button type="button" class="chip" data-topic="' + esc(id) + '" aria-pressed="' + (prefs.topics.indexOf(id) !== -1) + '">' + esc(TOPICS[id] || id) + '</button>';
      }).join('');
    var skillChips = '<button type="button" class="chip" data-skill="" aria-pressed="' + (prefs.skills.length === 0) + '">Обирає система</button>' +
      skillIds.map(function (id) {
        return '<button type="button" class="chip" data-skill="' + esc(id) + '" aria-pressed="' + (prefs.skills.indexOf(id) !== -1) + '">' + esc(skillLabels[id] || id) + '</button>';
      }).join('');
    var formats = M.start.formats.map(function (f) {
      return '<label class="choice choice--format"><input type="radio" name="format" value="' + esc(f.value) + '"' + (prefs.format === f.value ? ' checked' : '') + '>' +
        '<span class="choice-label">' + esc(f.label) + '</span></label>';
    }).join('');
    var hint = scopeHint(prefs);
    return (offline
      ? '<div class="banner" role="status"><strong>Немає зв\'язку з сервером.</strong> Сесію зараз не можна почати. Ми автоматично спробуємо підключитися знову.</div>'
      : '') +
      '<section class="screen" aria-labelledby="start-title">' +
      '<h1 id="start-title" tabindex="-1">Нова сесія</h1>' +
      '<p class="lead">Система сама добере завдання. Виберіть тривалість сесії і, якщо хочете, налаштуйте зміст.</p>' +
      '<form id="start-form" class="start-form" novalidate>' +
        '<div class="card">' +
          '<fieldset class="field"><legend>Тривалість</legend><div class="choices">' + budgets + '</div></fieldset>' +
          '<div class="disclosure disclosure--scope">' +
            '<button type="button" class="disclosure__btn" id="scope-toggle" aria-expanded="' + Boolean(prefs.open) + '" aria-controls="scope-panel"><span>Налаштувати зміст <span class="optional">(необов\'язково)</span></span></button>' +
            '<div class="scope-panel" id="scope-panel"' + (prefs.open ? '' : ' hidden') + '>' +
              '<div class="scope-groups">' +
                '<fieldset class="field"><legend>Теми</legend><div class="chips" data-group="topics">' + topicChips + '</div></fieldset>' +
                '<fieldset class="field"><legend>Типи завдань</legend><div class="chips" data-group="skills">' + skillChips + '</div></fieldset>' +
              '</div>' +
              '<p class="hint scope-hint" id="scope-hint"' + (hint ? '' : ' hidden') + '>' + esc(hint) + '</p>' +
              '<fieldset class="field" aria-describedby="format-hint">' +
                '<legend>Формат відповіді</legend>' +
                '<div class="choices choices--format">' + formats + '</div>' +
                '<p class="hint" id="format-hint">Вибір із варіантів легший, але гірше показує, що ви справді знаєте. Результати все одно зараховуються.</p>' +
              '</fieldset>' +
              '<div class="scope-actions">' +
                '<button type="button" class="btn btn--quiet" id="reset-scope">Скинути все</button>' +
              '</div>' +
            '</div>' +
          '</div>' +
        '</div>' +
        '<p class="scope-summary" id="scope-summary" aria-live="polite">' + esc(scopeSummary(prefs, catalog)) + '</p>' +
        '<div class="footer-row footer-row--start">' +
          '<button type="submit" class="btn btn--primary" id="start-btn"' + (offline ? ' disabled' : '') + '>Почати сесію</button>' +
        '</div>' +
        '<p class="note due-strip">Час сесії розподілиться між новим матеріалом і повторенням.</p>' +
      '</form></section>';
  }

  // Languages of the prompt and of the answer: German for grammar tasks, one of each for translation tasks.
  function promptLang(item) { return item.prompt_lang || 'de'; }
  function answerLang(item) { return item.answer_lang || 'de'; }
  function translating(item) { return item.skill && item.skill.id.indexOf('translate_') === 0; }

  // Sentence with the gap. `filled` is inline HTML for a filled gap; empty gap otherwise.
  // The punctuation after the gap is attached to it without a space.
  function promptHtml(item, filled) {
    var gap = filled || '<span class="gap" lang="uk"><span class="visually-hidden">пропуск</span></span>';
    var sep = /^[.,;!?]/.test(item.after) ? '' : ' ';
    return esc(item.before) + ' ' + gap + sep + esc(item.after);
  }

  // ready and choices belong to a stacked task: its choice controls are all answered, and some control is a choice.
  function footer(view, kind, count, ready, choices) {
    var canSubmit = ready !== undefined ? ready && !view.busy : kind === 'typed' ? !view.busy : (view.selected !== null && !view.busy);
    var keys = choices ? kbd('1') + '–' + kbd(count) + ' вибрати, ' + kbd('Tab') + ' наступне поле, ' + kbd('Enter') + ' перевірити' :
      kind === 'mc' ? kbd('1') + '–' + kbd(count) + ' вибрати, ' + kbd('Enter') + ' перевірити' : kbd('Enter') + ' перевірити';
    return '<div class="footer-row">' +
      '<p class="keys" aria-hidden="true">' + keys + '</p>' +
      '<div class="footer-buttons">' +
        '<button type="button" class="btn btn--secondary" id="dont-know"' + (view.busy ? ' disabled' : '') + '>Не знаю</button>' +
        '<button type="' + (kind === 'typed' ? 'submit' : 'button') + '" class="btn btn--primary" id="submit-btn"' + (canSubmit ? '' : ' disabled') + (view.busy ? ' aria-busy="true"' : '') + '>' +
          (view.busy ? 'Перевіряємо…' : 'Перевірити') +
        '</button>' +
      '</div></div>' +
      (view.busy ? '<p class="pending-note" id="pending" tabindex="-1" role="status">Відповідь надіслано, зачекайте на результат.</p>' : '');
  }

  // Session strip above the sheet: task count, time left, and a time track.
  function sessionStrip(pos) {
    var pct100 = Math.round(pos.used / pos.budget * 100);
    return '<div class="session-bar"><span class="session-count">Завдання ' + (pos.index + 1) + '</span><span>Залишилось ' + pos.minutesLeft + ' хв</span></div>' +
      '<div class="track" role="progressbar" aria-label="Використаний час сесії" aria-valuemin="0" aria-valuemax="' + pos.budget + '" aria-valuenow="' + pos.used + '">' +
        '<div class="track-fill" style="width:' + pct100 + '%"></div></div>' +
      '<a class="btn btn--quiet session-summary" id="view-summary" href="#/summary">Переглянути підсумок</a>';
  }

  function tagsHtml(item) {
    return '<div class="tags"><span class="tag">' + esc(item.kind) + '</span><span class="tag">' + esc(item.skill.label) + '</span>' +
      (item.situation ? '<span class="tag">' + esc(TOPICS[item.situation] || item.situation) + '</span>' : '') +
      (item.unjudged ? '<span class="tag tag--unjudged" id="unjudged-badge">Без незалежної перевірки</span>' : '') + '</div>';
  }

  // The card holds the item; the footer sits below it and stays pinned on phones. Typed items wrap both in the answer form.
  function shell(item, view, pos, body, footerHtml, typed) {
    var card = '<div class="card">' + tagsHtml(item) + body + '</div>' + footerHtml;
    return '<section class="screen" aria-labelledby="exercise-title">' +
      '<h1 class="visually-hidden" id="exercise-title" tabindex="-1">Завдання</h1>' +
      sessionStrip(pos) +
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

  // A stacked task: one sentence with a gap per slot, and under it a control for each typed slot and each part of a chosen slot.
  function slotGap(index) {
    return '<span class="gap gap--n" data-n="' + (index + 1) + '" lang="uk"><span class="visually-hidden">пропуск ' + (index + 1) + '</span></span>';
  }
  function stackedSentence(item, fill) {
    var order = item.slots.map(function (s) { return s.slot_id; });
    return item.segments.map(function (part) {
      return part.slot === undefined ? esc(part.text) : fill(part.slot, order.indexOf(part.slot));
    }).join('');
  }
  function stackedControls(item) {
    var all = [];
    item.slots.forEach(function (slot) { slot.controls.forEach(function (c) { all.push({ slot: slot, control: c }); }); });
    return all;
  }
  // A choice control must be answered before sending; a typed one is checked on sending and reports its own error.
  function stackedReady(item, view) {
    return stackedControls(item).every(function (c) { return !c.control.options || view.values[c.control.control_id] !== undefined; });
  }
  function stackedOptions(view, slot, control, labelId, base) {
    return '<div class="options" role="radiogroup" aria-labelledby="' + labelId + '">' + control.options.map(function (o, i) {
      var checked = view.values[control.control_id] === o.id;
      var focusable = view.values[control.control_id] === undefined ? i === 0 : checked;
      return '<button type="button" class="option" role="radio" aria-checked="' + checked + '" tabindex="' + (focusable ? 0 : -1) + '"' +
        ' data-control="' + esc(control.control_id) + '" data-option="' + esc(o.id) + '"' + (view.busy ? ' disabled' : '') + '>' +
        '<span class="kbd" aria-hidden="true">' + (i + 1) + '</span>' +
        '<span class="option-text" lang="' + slot.answer_lang + '">' + esc(o.text) + '</span></button>';
    }).join('') + '</div>';
  }
  function stackedTyped(view, slot, control, inputId, wrong) {
    var german = slot.answer_lang === 'de';
    return '<label class="label" for="' + inputId + '">' + (slot.answer_lang === 'de' ? 'Форма слова' : 'Переклад') + '</label>' +
      '<input class="input input--german" id="' + inputId + '" data-control="' + esc(control.control_id) + '" type="text" lang="' + slot.answer_lang + '"' +
        ' autocomplete="off" autocapitalize="none" spellcheck="false" maxlength="' + ANSWER_MAX + '" value="' + esc(view.values[control.control_id] || '') + '"' +
        (wrong ? ' aria-invalid="true" aria-describedby="answer-error"' : '') + (view.busy ? ' readonly' : '') + '>' +
      (german ? '<div class="chars" role="group" aria-label="Символи німецької мови">' +
        ['ä', 'ö', 'ü', 'ß'].map(function (c) {
          return '<button type="button" class="char" data-char="' + c + '" data-for="' + inputId + '"' + (view.busy ? ' disabled' : '') + '>' + c + '</button>';
        }).join('') + '</div>' : '');
  }

  function exerciseStacked(item, view, pos) {
    var n = 0;
    var slots = item.slots.map(function (slot, i) {
      var controls = slot.controls.map(function (control) {
        n += 1;
        var labelId = 'ctl-label-' + n, inputId = 'ctl-' + n;
        if (control.options) {
          return '<div class="control">' + (control.label ? '<p class="control-label" id="' + labelId + '">' + esc(control.label) + '</p>' : '') +
            stackedOptions(view, slot, control, control.label ? labelId : 'slot-' + i) + '</div>';
        }
        return '<div class="control">' + stackedTyped(view, slot, control, inputId, view.fieldError && view.errorControl === control.control_id) + '</div>';
      }).join('');
      return '<fieldset class="field slot"><legend id="slot-' + i + '">Пропуск ' + (i + 1) + '. ' + esc(slot.label) + '</legend>' +
        '<p class="instruction slot-instruction">' + esc(slot.instruction) + '</p>' +
        (slot.hint ? '<p class="hint">Підказка: <span lang="de">' + esc(slot.hint) + '</span></p>' : '') + controls + '</fieldset>';
    }).join('');
    var body =
      '<p class="prompt">' + stackedSentence(item, function (id, index) { return slotGap(index); }) + '</p>' + slots +
      (view.fieldError ? '<p class="field-error" id="answer-error" role="alert">' + FIELD_MESSAGE[view.fieldError] + '</p>' : '');
    var most = Math.max.apply(null, [0].concat(stackedControls(item).map(function (c) { return c.control.options ? c.control.options.length : 0; })));
    return shell(item, view, pos, body, footer(view, 'typed', most, stackedReady(item, view), most > 0), true);
  }

  function exerciseTyped(item, view, pos) {
    var busy = view.busy;
    var german = answerLang(item) === 'de';
    var body =
      '<p class="instruction" id="instruction">' + esc(item.instruction) + '</p>' +
      '<p class="prompt" lang="' + promptLang(item) + '">' + promptHtml(item) + '</p>' +
      (item.hint ? '<p class="hint">Підказка: <span lang="de">' + esc(item.hint) + '</span></p>' : '') +
      '<div class="field">' +
        '<label class="label" for="answer">' + (translating(item) ? 'Переклад' : 'Форма слова') + '</label>' +
        '<input class="input input--german" id="answer" name="answer" type="text" lang="' + answerLang(item) + '" autocomplete="off" autocapitalize="none" spellcheck="false"' +
          ' maxlength="' + ANSWER_MAX + '" value="' + esc(view.value) + '" aria-describedby="chars-hint' + (view.fieldError ? ' answer-error' : '') + '"' +
          (view.fieldError ? ' aria-invalid="true"' : '') + (busy ? ' readonly' : '') + '>' +
        (german ? '<div class="chars" role="group" aria-label="Символи німецької мови">' +
          ['ä', 'ö', 'ü', 'ß'].map(function (c) {
            return '<button type="button" class="char" data-char="' + c + '"' + (busy ? ' disabled' : '') + '>' + c + '</button>';
          }).join('') +
        '</div>' : '') +
        '<p class="hint" id="chars-hint">' + (german ? 'Кнопки ä, ö, ü, ß вставляють літеру в поле.' : 'Введіть переклад українською.') + '</p>' +
        (view.fieldError ? '<p class="field-error" id="answer-error" role="alert">' + FIELD_MESSAGE[view.fieldError] + '</p>' : '') +
      '</div>';
    return shell(item, view, pos, body, footer(view, 'typed'), true);
  }

  // The answer marked in place: the wrong answer struck out, the expected form inserted (direction: feedback).
  function markedSentence(fb, item) {
    var wrong = fb.verdict === 'incorrect';
    var lang = answerLang(item);
    var inserted = '<ins lang="' + lang + '">' + esc(fb.filled) + '</ins>';
    return promptHtml(item, (wrong && fb.your_answer ? '<del lang="' + lang + '">' + esc(fb.your_answer) + '</del> ' : '') + inserted);
  }

  // The expected form and the skill name are already on screen (answer rows, score line), and the outcome sentence repeats
  // the verdict and the rail note, so only the facts that carry something else are kept. Older results without facts keep the whole text.
  // When the rail shows per-feature cells, the expected features and the certain mismatches are already in it.
  function detailText(fb) {
    if (!Array.isArray(fb.facts)) return fb.explanation;
    var railed = Array.isArray(fb.features) && fb.features.length > 0;
    return fb.facts.filter(function (f) {
      if (railed && (f.fact_id === 'certain' || f.fact_id.indexOf('constraint-') === 0)) return false;
      return f.fact_id !== 'key' && f.fact_id !== 'target' && f.fact_id !== 'acceptance' && !(f.fact_id === 'outcome' && fb.verdict !== 'invalid_item');
    }).map(function (f) { return f.statement; }).join(' ');
  }

  // Feedback of a stacked task: the sentence with every gap marked, then one row for each slot.
  function stackedMarked(fb, item) {
    return stackedSentence(item, function (id, index) {
      var row = fb.slots.find(function (r) { return r.slot_id === id; });
      var lang = item.slots[index].answer_lang;
      if (row.status === 'ok') return '<ins lang="' + lang + '">' + esc(row.filled) + '</ins>';
      if (row.status === 'error' && row.your_answer) return '<del lang="' + lang + '">' + esc(row.your_answer) + '</del> <ins lang="' + lang + '">' + esc(row.filled) + '</ins>';
      return '<span class="unrated" lang="' + lang + '">' + esc(row.filled) + '</span>';
    });
  }

  function stackedRows(fb, item) {
    var dontKnow = fb.answer_kind === 'dont_know';
    return '<h2 class="visually-hidden">Розбір відповіді</h2><ol class="slot-results">' + fb.slots.map(function (r, i) {
      var lang = item.slots[i].answer_lang;
      var good = r.status === 'ok', unrated = r.status !== 'ok' && r.status !== 'error';
      var state = unrated ? 'Без оцінки:' : good ? 'Правильно:' : 'Помилка:';
      var glyph = unrated ? '<span class="feature__mark" aria-hidden="true">?</span>' : good ? ICON.ok : ICON.no;
      // A single cell or an unrated slot would only repeat the answer rows and the note above.
      var cells = unrated || r.diagnosis.length < 2 ? '' : r.diagnosis.map(function (d, k) {
        var neutral = d.status === 'unknown', fine = d.status === 'ok';
        return '<li class="feature ' + (neutral ? 'feature--neutral' : fine ? 'feature--ok' : 'feature--error') + '" style="--i:' + k + '">' +
          '<p class="feature__name">' + (neutral ? '<span class="feature__mark" aria-hidden="true">?</span>' : fine ? ICON.ok : ICON.no) +
          '<span class="visually-hidden">' + (neutral ? 'Без оцінки:' : fine ? 'Правильно:' : 'Помилка:') + '</span>' + esc(d.feature) + '</p>' +
          '<p class="feature__note">' + esc(d.note) + '</p></li>';
      }).join('');
      return '<li class="slot-result slot-result--' + (unrated ? 'neutral' : good ? 'ok' : 'error') + '">' +
        '<h3 class="slot-result__name">' + glyph + '<span class="visually-hidden">' + state + '</span>Пропуск ' + (i + 1) + '. ' + esc(r.label) + '</h3>' +
        (r.note ? '<p class="note">' + esc(r.note) + '</p>' : '') +
        '<dl class="compare">' +
          (dontKnow ? '' : '<div><dt>Ваша відповідь</dt><dd lang="' + lang + '">' + esc(r.your_answer || '—') + '</dd></div>') +
          (good ? '' : '<div><dt>Правильна відповідь</dt><dd lang="' + lang + '">' + r.accepted.map(esc).join(' / ') + '</dd></div>') +
        '</dl>' +
        (cells ? '<ul class="diagnosis" style="--cols:' + Math.max(2, Math.min(r.diagnosis.length, 4)) + '">' + cells + '</ul>' : '') +
      '</li>';
    }).join('') + '</ol>';
  }

  function feedbackStacked(fb, item, explaining, pos) {
    var ok = fb.verdict === 'correct', dontKnow = fb.answer_kind === 'dont_know', uncertain = dontKnow || (fb.verdict !== 'correct' && fb.verdict !== 'incorrect');
    var explained = Boolean(explaining);
    return '<section class="screen" aria-labelledby="feedback-title">' +
      (pos ? sessionStrip(pos) : '') +
      '<div class="card">' +
        tagsHtml(item) +
        '<p class="prompt">' + stackedMarked(fb, item) + '</p>' +
        '<h1 class="verdict ' + (uncertain ? 'verdict--uncertain' : ok ? 'verdict--correct' : 'verdict--incorrect') + '" id="feedback-title" tabindex="-1">' +
          (uncertain ? '<span class="icon icon--mark" aria-hidden="true">?</span>' : ok ? ICON.ok : ICON.no) + ' ' +
          (dontKnow ? 'Ви обрали «Не знаю»' : ok ? 'Правильно' : uncertain ? 'Не вдалося визначити' : 'Неправильно') + '</h1>' +
        (uncertain && !dontKnow ? '<p class="note note--verdict">Це не означає, що відповідь неправильна.</p>' : '') +
        stackedRows(fb, item) +
        '<div class="disclosure">' +
          '<button type="button" class="disclosure__btn" id="explain-btn" aria-expanded="' + explained + '" aria-controls="explanation-status"' + (explained ? ' disabled' : '') + '>Пояснити</button>' +
          '<div id="explanation-status" role="status">' + (explaining ? 'Завантажуємо пояснення…' : '') + '</div>' +
        '</div>' +
        '<div class="card__foot"><button type="button" class="btn btn--quiet" id="flag-btn">Повідомити про помилку в завданні</button></div>' +
        '<div id="report-container"></div>' +
      '</div>' +
      '<div class="footer-row">' +
        '<p class="keys" aria-hidden="true">' + kbd('Enter') + ' далі</p>' +
        '<div class="footer-buttons"><button type="button" class="btn btn--primary" id="continue-btn">Далі</button></div>' +
      '</div>' +
    '</section>';
  }

  // pos is optional: it adds the session strip, as on the exercise screen.
  function feedback(fb, item, explaining, pos) {
    if (fb.stacked) return feedbackStacked(fb, item, explaining, pos);
    var ok = fb.verdict === 'correct';
    var dontKnow = fb.answer_kind === 'dont_know';
    var spellingNote = fb.acceptance && fb.acceptance.outcome === 'accepted_with_note';
    var rejected = fb.acceptance && (fb.acceptance.reason_code === 'answer_mismatch' || fb.acceptance.reason_code === 'noun_case');
    var uncertain = dontKnow || (fb.verdict !== 'correct' && fb.verdict !== 'incorrect');
    var compare = '<dl class="compare">' +
      '<div><dt>Ваша відповідь</dt><dd lang="' + answerLang(item) + '">' + esc(fb.your_answer) + '</dd></div>' +
      (ok ? '' : '<div><dt>' + (translating(item) ? 'Правильна відповідь' : 'Правильна форма') + '</dt><dd lang="' + answerLang(item) + '">' + fb.accepted.map(esc).join(' / ') + '</dd></div>') +
      '</dl>';
    // Feature rail: one cell per feature the diagnosis returns; --i staggers the status bars.
    var hasFeatures = Array.isArray(fb.features) && fb.features.length > 0;
    var cells = hasFeatures ? fb.features : fb.diagnosis;
    var rail = '<h2 class="visually-hidden">Розбір відповіді</h2><ul class="diagnosis" style="--cols:' + Math.max(2, Math.min(cells.length, 4)) + '">' + cells.map(function (d, i) {
      var good = d.status === 'ok', neutral = d.status === 'unknown';
      var note = hasFeatures ? 'очікується: ' + d.expected : neutral && fb.verdict === 'incorrect' && fb.skill_scoreable === false ? (rejected ? 'Навичку не оцінено: замало даних' : 'Не зараховано: замало даних, помилку не зараховано') : d.note;
      var glyph = neutral ? '<span class="feature__mark" aria-hidden="true">?</span>' : good ? ICON.ok : ICON.no;
      var state = neutral ? 'Без оцінки:' : good ? 'Правильно:' : 'Помилка:';
      var label = hasFeatures ? d.feature.charAt(0).toUpperCase() + d.feature.slice(1) : d.feature;
      return '<li class="feature ' + (neutral ? 'feature--neutral' : good ? 'feature--ok' : 'feature--error') + '" style="--i:' + i + '">' +
        '<p class="feature__name">' + glyph + '<span class="visually-hidden">' + state + '</span>' + esc(label) + '</p>' +
        '<p class="feature__note">' + esc(note) + '</p></li>';
    }).join('') + '</ul>';
    var detail = detailText(fb);
    var explained = Boolean(explaining);
    return '<section class="screen" aria-labelledby="feedback-title">' +
      (pos ? sessionStrip(pos) : '') +
      '<div class="card">' +
        (item.skill ? tagsHtml(item) : '') +
        (item.instruction ? '<p class="instruction">' + esc(item.instruction) + '</p>' : '') +
        '<p class="prompt" lang="' + promptLang(item) + '">' + markedSentence(fb, item) + '</p>' +
        '<h1 class="verdict ' + (uncertain ? 'verdict--uncertain' : ok ? 'verdict--correct' : 'verdict--incorrect') + '" id="feedback-title" tabindex="-1">' +
          (uncertain ? '<span class="icon icon--mark" aria-hidden="true">?</span>' : ok ? ICON.ok : ICON.no) + ' ' + (dontKnow ? 'Ви обрали «Не знаю»' : spellingNote ? 'Зараховано з приміткою' : ok ? 'Правильно' : rejected ? 'Не зараховано' : uncertain ? (fb.verdict === 'ambiguous' ? 'Неоднозначна відповідь' : 'Не вдалося визначити') : 'Неправильно') + '</h1>' +
        (uncertain && !dontKnow ? '<p class="note note--verdict">Це не означає, що відповідь неправильна.</p>' : '') +
        (rejected ? '<p class="note note--verdict">' + esc(fb.facts.find(function (f) { return f.fact_id === 'outcome'; }).statement) + '</p>' : '') +
        (fb.acceptance ? fb.facts.filter(function (f) { return f.fact_id === 'acceptance'; }).map(function (f) { return '<p class="note note--verdict">' + esc(f.statement) + '</p>'; }).join('') : '') +
        compare + rail +
        (detail ? '<p class="explanation">' + esc(detail) + '</p>' : '') +
        (fb.skill.before === null || fb.skill.before === undefined ? '' :
          '<p class="ledger skill-update">Оцінка навички «' + esc(fb.skill.label) + '»: було <span class="num">' + num(fb.skill.before) + '</span>, стало <span class="num">' + num(fb.skill.after) + '</span>.</p>' +
          '<div class="ledger__track" aria-hidden="true">' +
            '<span class="ledger__mark ledger__mark--was" style="left:' + pct(fb.skill.before) + '%"></span>' +
            '<span class="ledger__mark ledger__mark--now" style="left:' + pct(fb.skill.after) + '%"></span>' +
          '</div>') +
        '<div class="disclosure">' +
          '<button type="button" class="disclosure__btn" id="explain-btn" aria-expanded="' + explained + '" aria-controls="explanation-status"' + (explained ? ' disabled' : '') + '>Пояснити</button>' +
          '<div id="explanation-status" role="status">' + (explaining ? 'Завантажуємо пояснення…' : '') + '</div>' +
        '</div>' +
        '<div class="card__foot"><button type="button" class="btn btn--quiet" id="flag-btn">Повідомити про помилку в завданні</button></div>' +
        '<div id="report-container"></div>' +
      '</div>' +
      '<div class="footer-row">' +
        '<p class="keys" aria-hidden="true">' + kbd('Enter') + ' далі</p>' +
        '<div class="footer-buttons"><button type="button" class="btn btn--primary" id="continue-btn">Далі</button></div>' +
      '</div>' +
    '</section>';
  }

  function hasRestriction(prefs) {
    return Boolean(prefs && (prefs.topics.length > 0 || prefs.skills.length > 0 || prefs.format !== 'auto'));
  }

  function summary(s, prefs, catalog) {
    if (s.reason === 'no_eligible_item' && s.items_answered === 0 && s.items_done === 0 && hasRestriction(prefs)) {
      return '<section class="screen state-panel" aria-labelledby="summary-title">' +
        '<h1 id="summary-title" tabindex="-1">Для цього вибору немає завдань</h1>' +
        '<p class="lead">Для вибраних тем, типів завдань і формату поки немає готових завдань. Змініть вибір або почніть без обмежень.</p>' +
        '<p class="scope-summary" id="scope-summary">' + esc(scopeSummary(prefs, catalog)) + '</p>' +
        '<div class="actions">' +
          '<button type="button" class="btn btn--primary" id="change-selection-btn">Змінити вибір</button>' +
          '<button type="button" class="btn btn--secondary" id="start-unrestricted-btn">Почати без обмежень</button>' +
        '</div>' +
      '</section>';
    }
    function stat(value, label) {
      return '<div class="stat"><div class="stat-value">' + esc(value) + '</div><div class="stat-label">' + esc(label) + '</div></div>';
    }
    function deltas(rows) {
      return rows.map(function (r) {
        return '<li><span>' + esc(r.label) + '</span><span class="delta">' + num(r.before) + ' → ' + num(r.after) + '</span></li>';
      }).join('');
    }
    var active = Math.floor(s.active_seconds);
    var expired = s.status === 'expired';
    var title = expired ? 'Строк сесії минув' : s.status === 'active' ? 'Підсумок сесії' : s.items_answered === 0 && s.items_done === 0 ? 'Сесія без завдань' : 'Сесію завершено';
    var availability = s.availability;
    var reasons = {
      gain_threshold: 'Модель не прогнозує достатньої користі від додаткової практики зараз; для дострокової практики потрібна додатна прогнозована користь.',
      time_infeasible: 'Залишку часу недостатньо для доступних завдань. Спробуйте нову сесію з більшим бюджетом.',
      budget_exhausted: 'Обраний бюджет часу вичерпано.',
      new_dose_cap: 'Досягнуто ліміту нового матеріалу в цій сесії: його залишку недостатньо для наступного нового завдання.',
      review_reservation: 'Час зарезервовано для повторень, тому нове завдання зараз не добирається.',
      unit_cap: 'Досягнуто обмеження кількості повторень однієї одиниці в цій сесії.',
      lemma_cap: 'Досягнуто обмеження кількості завдань на одне слово в цій сесії.',
      repeat_time_spacing: 'Перед повторенням потрібна пауза щонайменше дві хвилини.',
      repeat_exercise_spacing: 'Перед повторенням потрібні щонайменше п’ять інших завдань.',
      format_unavailable: 'У вибраному форматі немає готових завдань. Спробуйте інший формат або зверніться до оператора.'
    };
    if (availability && availability.new_material_blocked_count > 0) {
      reasons.new_dose_cap += ' Залишилося нових завдань: ' + availability.new_material_blocked_count + '. Вони залишаються для добору в наступній сесії з цим фокусом. Почніть нову сесію з достатнім бюджетом часу; інші умови добору зберігаються.';
    }
    var details = availability ? availability.constraints.map(function (reason) { return '<p>' + esc(reasons[reason]) + '</p>'; }).join('') : '';
    var review = s.reason === 'no_eligible_item' && availability && availability.next_review_at_ms !== null ? new Date(availability.next_review_at_ms) : null;
    var reviewText = review ? '<p>Найближчий строк повторення за моделлю: <time id="model-review-time" datetime="' + review.toISOString() + '">' + esc(review.toLocaleString('uk-UA')) + '</time>. Перевірте добір, почавши нову сесію після цього часу. Це орієнтир за моделлю, а не гарантія доступності: інші умови добору зберігаються.</p>' : '';
    var stop = s.reason === 'no_eligible_item' ?
      '<section class="next-review" id="summary-reason" role="status"><h2 class="panel-title">Чому добір зупинено</h2>' +
        '<p>Зараз немає завдання, що відповідає умовам добору: обраному фокусу, доступному часу й формату та обмеженням повторення.</p>' +
        details + reviewText +
        '<p>Нові завдання й повторення, строк яких настав, добираються за невід’ємної прогнозованої користі; інша практика — лише за додатної прогнозованої користі. Це не означає, що банк порожній або що всі навички опановано.</p>' +
        '<p>Спробуйте іншу навичку через «Нова сесія» або поверніться до цього фокусу пізніше.' + (review ? '' : ' Точний час доступності практики поки не визначено.') + '</p></section>' : '';
    // An answer whose feedback was shown but not continued is not yet counted: time and completion are recorded on Continue.
    var pendingAction = s.status === 'active' && s.pending_feedback ?
      '<div id="summary-pending"><p class="pending-note" role="status">Останню відповідь збережено й перевірено. Щоб завершити завдання та врахувати його активний час, поверніться до результату й натисніть «Далі».</p>' +
        '<div class="actions"><a class="btn btn--primary" href="#/exercise">Повернутися до результату</a></div></div>' : '';
    return '<section class="screen screen--wide" aria-labelledby="summary-title">' +
      '<h1 id="summary-title" tabindex="-1">' + title + '</h1>' +
      (expired ? '<p class="lead" id="summary-expiry">Час сесії вичерпано.' + (s.items_answered > 0 ? ' Надіслані відповіді збережено, навіть якщо їхні результати не було переглянуто.' : '') + '</p>' : '') +
      '<p class="lead" id="summary-time">Активний час — ' + Math.floor(active / 60) + ' хв ' + active % 60 + ' с. Обраний бюджет — ' + String(s.budget_min).replace('.', ',') + ' хв.</p>' +
      '<p class="note">Враховано активний час завершених завдань і перегляду результатів; перерви не включено.</p>' +
      pendingAction +
      '<div class="stats">' +
        stat(s.items_answered, 'відповідей') +
        stat(s.items_correct + ' з ' + s.items_answered, 'правильних відповідей') +
        stat(s.items_done, 'завдань завершено') +
      '</div>' + stop +
      '<div class="columns">' +
        '<section><h2 class="panel-title">Що покращилось</h2><ul class="delta-list">' + deltas(s.strengthened) + '</ul></section>' +
        '<section><h2 class="panel-title">Що варто повторити</h2><ul class="delta-list">' + deltas(s.weakened) + '</ul></section>' +
      '</div>' +
      '<section class="next-review"><h2 class="panel-title">Наступне повторення</h2><p>' + (review ? 'Найближчий строк за моделлю наведено вище; доступність завдань залежить також від інших умов добору.' : 'Коли повторювати наступного разу, поки не розраховано.') + ' Поточні оцінки — у розділі «Прогрес».</p></section>' +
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
        '<div class="skill-head">' +
          '<div class="skill-name">' + esc(s.label) + '</div>' +
          '<div class="skill-value">' + num(s.mastery) + '</div>' +
          '<div class="skill-meta">' + (s.answered ? 'Оновлено за вашими відповідями' : 'Початкова оцінка: відповідей ще немає') + '</div>' +
        '</div>' +
        '<div class="meter' + (s.answered ? '' : ' meter--prior') + '" aria-hidden="true">' +
          '<span class="meter-fill" style="width:' + pct(s.mastery) + '%"></span>' +
        '</div>' +
      '</li>';
    }).join('');
    var words = p.words.map(function (w) {
      return '<tr><td><span class="word" lang="de">' + esc(w.lexeme) + '</span>' + (w.skill_label ? '<span class="skill-meta">' + esc(w.skill_label) + '</span>' : '') + '</td><td class="num">' + num(w.recall) + '</td></tr>';
    }).join('');
    return '<section class="screen screen--wide" aria-labelledby="progress-title">' +
      '<h1 id="progress-title" tabindex="-1">Прогрес</h1>' +
      '<p class="lead">Це оцінки моделі, а не тест чи рейтинг. Якщо відповідей на навичку ще немає, показано початкову оцінку.</p>' +
      '<h2 class="section-title">Граматичні навички</h2>' +
      '<p class="legend">Заповнена смуга — оцінка за вашими відповідями. Пунктирна — початкова оцінка.</p>' +
      '<ul class="skills">' + skills + '</ul>' +
      '<h2 class="section-title">Слова, з якими ви працювали</h2>' +
      '<table class="table">' +
        '<caption>Слів до повторення зараз: ' + p.words_due + '. У таблиці — усі слова, з якими ви вже працювали.</caption>' +
        '<thead><tr><th scope="col">Слово і навичка</th><th scope="col" class="num">Ймовірність згадати</th></tr></thead>' +
        '<tbody>' + words + '</tbody>' +
      '</table>' +
      '<h2 class="section-title">Прогноз пам\'яті</h2>' +
      '<p class="forecast">Прогноз на майбутнє поки не розраховується.</p>' +
    '</section>';
  }

  function login(message) {
    return '<section class="screen"><h1 id="login-title" tabindex="-1">Локальний доступ</h1><p class="lead">Введіть ключ доступу, налаштований для локального застосунку. Це не ключ провайдера.</p><form id="login-form"><label class="label" for="secret">Ключ доступу</label><input class="input" id="secret" type="password" autocomplete="off" required><p role="alert">' + esc(message || '') + '</p><div class="actions"><button class="btn btn--primary" id="login-btn">Підключитися</button></div></form></section>';
  }

  function pending(p, empty) {
    var unavailable = p.job_status === 'pending' || p.job_status === 'queued';
    return '<section class="screen state-panel"><h1 id="content-title" tabindex="-1">' + (empty ? 'Банк завдань порожній' : 'Очікуємо перевірений матеріал') + '</h1><p class="lead">' + esc(p.message || 'Готового завдання для цього фокусу поки немає.') + '</p><p class="pending-note" role="status">' +
      (unavailable ? 'Готового матеріалу для цього фокусу ще немає. ' +
        (p.job_status === 'pending' ? 'Сервіс генерації недоступний, або запит чекає на перевірку оператором. ' : 'Запит у черзі: потрібна робота налаштованого сервісу генерації або допомога оператора. ') +
        'Неперевірені завдання ми не показуємо. ' : 'Запит збережено. ') +
      'Кнопка «Оновити стан» не запускає нову генерацію.</p><div class="actions"><button type="button" class="btn btn--primary" id="retry-btn">Оновити стан</button>' +
      (empty ? '' : '<button type="button" class="btn btn--secondary" id="change-selection-btn">Змінити вибір</button>') +
      '<button type="button" class="btn btn--secondary" id="end-btn">Підсумок сесії</button></div></section>';
  }

  function answeredElsewhere() {
    return '<section class="screen state-panel" aria-labelledby="conflict-title" role="status">' +
      '<h1 id="conflict-title" tabindex="-1">Відповідь уже надіслано з іншої вкладки</h1>' +
      '<p>Повторно відповідати не потрібно. Завантажте поточний стан, щоб продовжити сесію.</p>' +
      '<div class="actions"><button type="button" class="btn btn--primary" id="retry-btn">Завантажити поточний стан</button></div>' +
      '</section>';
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
      '<p class="status-line" role="status">Завантажуємо дані…</p>' +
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
    scopeSummary: scopeSummary,
    scopeHint: scopeHint,
    login: login,
    missing: missing,
    pending: pending,
    esc: esc,
    start: start,
    exerciseMc: exerciseMc,
    exerciseTyped: exerciseTyped,
    exerciseStacked: exerciseStacked,
    stackedReady: stackedReady,
    feedback: feedback,
    summary: summary,
    progress: progress,
    error: error,
    answeredElsewhere: answeredElsewhere,
    loading: loading
  };
})();
