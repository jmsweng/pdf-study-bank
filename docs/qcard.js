/* Question cards: shared by study_questions.py (local app) and questions.html (GitHub Pages).
 *
 * QCard.render(q, st, h) returns a card element.
 *   q  : {id, topic, level, qtype, stem, choices:[{letter, text, why}], answer, explanation, objective,
 *         check:{verdict, evidence, note, source_ref, searched}, key_check:{verdict, pick, note}}
 *   st : {open, chosen, submitted, revealed, flagged}    (owned by the page)
 *   h  : {onOpen, onChoose(letter), onSubmit, onReveal, actions(div), cls, noSubmit}   (callbacks; the page re-renders)
 *         noSubmit: test mode - choices can be changed freely, no Submit / Show answer row
 *         meta: 'all' (default) | 'level' (only the difficulty tag) | 'none' (no tag row), to avoid hints in tests
 *   st.skipped: shown after a test for a question left unanswered
 */
(function(){
const QTYPES = {};
function setTypes(map){ Object.assign(QTYPES, map || {}) }
function typeLabel(k){
  if(!k) return '';
  if(QTYPES[k]) return QTYPES[k];
  const s = String(k).replace(/[_-]+/g, ' ').trim();
  return s ? s[0].toUpperCase() + s.slice(1) : '';
}
const LEVEL_NAMES = ['', 'Basics', 'Fundamentals', 'Student', 'Junior practitioner', 'Practitioner', 'Exam level',
  'Senior specialist', 'Expert', 'Subspecialist', 'Stumper'];
// where an item was written from: "LLM + Book, pp. 12–18 | check: ..." -> "Book, pp. 12–18"
const fromBook = src => { const m = String(src || '').replace(/^LLM \+ /, '').replace(/ \| .*$/, ''); return / pp?\. /.test(m) ? m : '' };

function el(tag, cls, text){ const e = document.createElement(tag); if(cls) e.className = cls; if(text != null) e.textContent = text; return e }

// "**bold**" in model text -> <b>, everything else as plain text (never HTML)
function rich(text){
  const f = document.createDocumentFragment();
  String(text || '').split(/\*\*(.+?)\*\*/g).forEach((part, i) => { if(part) f.append(i % 2 ? el('b', '', part) : part) });
  return f;
}

const CHECK_LOOK = {
  supported:     ['✓ Book', 'ck-ok',  'The book supports the answer and learning objective'],
  not_in_source: ['? Not in source', 'ck-none', "None of the sources checked settle this question. Verify it yourself."],
  contradicted:  ['✗ Contradicted', 'ck-bad', 'A source appears to contradict the answer or teaching point'],
  unchecked:     ['– Not checked', 'ck-none', 'This question was not fact-checked'],
};
function checkBadge(q){
  const ck = q.check; if(!ck || !ck.verdict) return null;
  const ref = ck.source_ref;
  let [label, cls, tip] = CHECK_LOOK[ck.verdict] || CHECK_LOOK.unchecked;
  if(ck.verdict === 'supported' && ref && ref.label && / p\. /.test(ref.label)) label = '✓ Book · ' + ref.label.replace(/^.*?, (p\. .*)$/, '$1');
  const b = el('span', 'tag ' + cls, label + (ck.stale ? ' (before edit)' : ''));
  b.title = (ck.stale ? 'Checked before this question was edited. ' : '') + tip + '.'
    + (ref && ck.verdict !== 'not_in_source' ? ' Source: ' + ref.label + '.' : '')
    + (ck.note ? ' ' + ck.note : '');
  return b;
}
function keyBadge(q){
  const k = q.key_check; if(!k || k.verdict !== 'disputed') return null;
  const b = el('span', 'tag ck-bad', '⚠ Key disputed' + (k.stale ? ' (before edit)' : ''));
  b.title = 'When the model answered this question without seeing the key, it chose ' + (k.pick || 'a different answer')
    + '. The question may be ambiguous or the key wrong.';
  return b;
}
function evidenceBox(q){
  const ck = q.check || {}, from = fromBook(q.source);
  const ref = ck.source_ref, bad = ck.verdict === 'contradicted', ok = ck.verdict === 'supported';
  if(!ck.evidence && !(ck.searched && ck.searched.length)){
    if(!from) return null;
    const s = el('div', 'evsrc', 'Written from ' + from + (ck.verdict ? '' : ' (not fact-checked)')); return s;
  }
  const d = el('details', 'ev ' + (bad ? 'bad' : ok ? 'ok' : 'none')); if(bad) d.open = true;
  const head = bad ? 'Fact-check: why it was flagged' : ok ? 'Fact-check evidence' : ck.evidence ? "Fact-check: closest passage (doesn't confirm it)" : 'Fact-check: sources searched';
  d.appendChild(el('summary', '', head + (ref && ck.evidence ? ' · ' + ref.label : '')));
  const p = el('div');
  if(from){ const w = el('div', '', 'Written from ' + from); w.style.marginBottom = '4px'; p.appendChild(w) }
  if(ck.evidence){ p.append(el('q', '', ck.evidence)); if(ck.note) p.append(' — ' + ck.note) }
  else if(ck.note) p.append(ck.note);
  if(ref && ref.url && ck.evidence){
    const a = el('a', '', ref.kind === 'book' ? 'Open ' + ref.label : (ref.title || 'Open source')); a.href = ref.url; a.target = '_blank'; a.rel = 'noopener';
    const line = el('div'); line.style.marginTop = '4px'; line.append('Source: ', a); p.appendChild(line);
  }
  if(ck.searched && ck.searched.length){
    const s = el('div', '', (ck.evidence ? 'Also searched: ' : '') + ck.searched.join('; ')); s.style.marginTop = '4px'; p.appendChild(s);
  }
  d.appendChild(p); return d;
}

function render(q, st, h){
  h = h || {};
  const done = !!(st.submitted || st.revealed);
  const right = st.submitted && st.chosen === q.answer;
  const d = el('div', 'qcard' + (st.open ? ' open' : '') + (h.cls ? ' ' + h.cls : '')); d.dataset.id = q.id;

  const meta = el('div', 'meta'), show = h.meta || 'all';
  const lv = el('span', 'tag lvl' + (q.level >= 7 ? ' hard' : ''), `L${q.level} ${LEVEL_NAMES[q.level] || ''}`); lv.title = `Difficulty ${q.level}/10`;
  if(show === 'level') meta.append(lv);
  if(show !== 'all'){ if(meta.childNodes.length) d.append(meta) }
  else {
  meta.append(el('span', 'tag', q.topic));
  meta.append(lv);
  if(q.qtype) meta.append(el('span', 'tag qt', typeLabel(q.qtype)));
  if(st.submitted) meta.append(el('span', 'tag ' + (right ? 'res-ok' : 'res-bad'), right ? '✓ Correct' : '✗ Incorrect'));
  else if(st.skipped) meta.append(el('span', 'tag res-bad', '– Unanswered'));
  else if(st.revealed) meta.append(el('span', 'tag', 'Answer shown'));
  if(st.flagged) meta.append(el('span', 'tag flag', '⚑ Flagged'));
  const kb = keyBadge(q); if(kb) meta.append(kb);
  if(q.duplicate){ const du = el('span', 'tag ck-bad', '≈ In bank'); du.title = `Similar (${q.duplicate.score}) to a question in ${q.duplicate.file}: ${q.duplicate.text}`; meta.append(du) }
  const cb = checkBadge(q); if(cb) meta.append(cb);
  d.append(meta);
  }

  const stem = el('div', 'stem'); stem.append(rich(q.stem));
  if(!st.open){
    stem.tabIndex = 0; stem.setAttribute('role', 'button'); stem.setAttribute('aria-expanded', 'false');
    stem.onclick = () => h.onOpen && h.onOpen();
    stem.onkeydown = e => { if(e.key === 'Enter' || e.key === ' '){ e.preventDefault(); h.onOpen && h.onOpen() } };
  }
  d.append(stem);

  if(!st.open){
    const hint = el('button', 'hint', 'Show answer choices ▾'); hint.onclick = () => h.onOpen && h.onOpen();
    d.append(hint);
  } else {
    const list = el('div', 'choices'); list.setAttribute('role', 'radiogroup'); list.setAttribute('aria-label', 'Answer choices');
    q.choices.forEach(c => {
      const isAns = c.letter === q.answer, isSel = st.chosen === c.letter;
      let cls = 'choice';
      if(done){ if(isAns) cls += ' right'; else if(isSel && st.submitted) cls += ' wrong' }
      else if(isSel) cls += ' sel';
      const b = el('button', cls); b.type = 'button'; b.disabled = done;
      b.setAttribute('role', 'radio'); b.setAttribute('aria-checked', isSel);
      b.append(el('span', 'ltr', c.letter + '.'), el('span', '', c.text));
      if(done && isAns) b.append(el('span', 'mark', '✓'));
      else if(done && isSel && st.submitted) b.append(el('span', 'mark', '✗ your answer'));
      b.onclick = () => h.onChoose && h.onChoose(c.letter);
      list.append(b);
    });
    d.append(list);
    if(!done && h.noSubmit){ /* test mode: the page moves on with its own controls */ }
    else if(!done){
      const row = el('div', 'submitrow');
      const sub = el('button', 'primary', 'Submit'); sub.disabled = !st.chosen; sub.onclick = () => h.onSubmit && h.onSubmit();
      const rev = el('button', 'linkbtn', 'Show answer without answering'); rev.onclick = () => h.onReveal && h.onReveal();
      row.append(sub, rev); d.append(row);
    } else {
      const ex = el('div', 'expl');
      const ans = q.choices.find(c => c.letter === q.answer) || {text: ''};
      const v = st.submitted
        ? el('div', 'verdict ' + (right ? 'ok' : 'bad'), right ? 'Correct.' : `Incorrect. The answer is ${q.answer}: ${ans.text}.`)
        : el('div', 'verdict ' + (st.skipped ? 'bad' : 'none'), (st.skipped ? 'Not answered. ' : '') + `The answer is ${q.answer}: ${ans.text}.`);
      ex.append(v);
      String(q.explanation || '').split(/\n\s*\n/).filter(s => s.trim()).forEach(par => { const p = el('p'); p.append(rich(par.trim())); ex.append(p) });
      q.choices.filter(c => c.letter !== q.answer && c.why).forEach(c => {
        const p = el('p', 'why'); p.append(el('b', '', `(Choice ${c.letter})`), ' ', rich(c.why)); ex.append(p);
      });
      if(q.objective){ const o = el('div', 'objective'); o.append(el('h4', '', 'Learning objective')); const p = el('div'); p.append(rich(q.objective)); o.append(p); ex.append(o) }
      const k = q.key_check;
      if(k && k.verdict === 'disputed') ex.append(el('div', 'keynote', '⚠ Answer-key check: ' + (k.note || `answering blind, the model chose ${k.pick}.`)));
      const evb = evidenceBox(q); if(evb) ex.append(evb);
      d.append(ex);
    }
  }
  if(h.actions){ const a = el('div', 'actions'); h.actions(a); if(a.childNodes.length) d.append(a) }
  return d;
}

window.QCard = { render, QTYPES, setTypes, typeLabel, LEVEL_NAMES, el, rich, checkBadge };
})();
