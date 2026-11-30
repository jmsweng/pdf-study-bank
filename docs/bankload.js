/* Finds and loads every .csv bank in a folder (docs/cards/ or docs/questions/) for the GitHub Pages sites.
 *
 * A static site can't list a folder by itself, so this tries, and combines:
 *   1. <folder>/index.json   {"files": ["a.csv", ...]}  (kept up to date by the bank builders)
 *   2. the GitHub API        (on <you>.github.io, finds CSVs you added by hand without updating index.json)
 *   3. a directory listing   (what `python -m http.server` shows when you test locally)
 * plus an older single-file bank next to the page (cards.csv / questions.csv), if there is one.
 *
 * StudyBank.load('cards', 'cards.csv', parseCSV) -> {rows, files, label}
 * StudyBank.brand(kind)  names the page after the books' subject (site.json, written by the local apps)
 * Rows from all files are combined; a row whose id (or text) was already seen is skipped.
 */
(function(){
  async function getJSON(url){ const r = await fetch(url, {cache: 'no-cache'}); if(!r.ok) throw new Error('HTTP ' + r.status); return r.json() }

  async function fromManifest(folder){
    try{
      const d = await getJSON(`${folder}/index.json`);
      return (Array.isArray(d) ? d : d.files || []).filter(f => /\.csv$/i.test(f));
    }catch(e){ return [] }
  }

  async function fromGitHub(folder){
    const host = location.hostname;
    if(!host.endsWith('.github.io')) return [];
    const owner = host.split('.')[0];
    const first = location.pathname.split('/').filter(Boolean)[0];
    const repo = first && !first.includes('.') ? first : host;   // project site /<repo>/, or a user site <owner>.github.io
    for(const base of ['docs/', '']){                             // Pages serves /docs or the repo root
      try{
        const list = await getJSON(`https://api.github.com/repos/${owner}/${repo}/contents/${base}${folder}`);
        if(Array.isArray(list)) return list.filter(f => f.type === 'file' && /\.csv$/i.test(f.name)).map(f => f.name);
      }catch(e){}
    }
    return [];
  }

  async function fromListing(folder){
    if(location.hostname.endsWith('.github.io')) return [];
    try{
      const r = await fetch(`${folder}/`, {cache: 'no-cache'});
      if(!r.ok || !/html/i.test(r.headers.get('content-type') || '')) return [];
      const doc = new DOMParser().parseFromString(await r.text(), 'text/html');
      return [...doc.querySelectorAll('a[href]')].map(a => decodeURIComponent(a.getAttribute('href').split(/[?#]/)[0]))
        .filter(h => /\.csv$/i.test(h) && !h.includes('/')).map(h => h);
    }catch(e){ return [] }
  }

  async function load(folder, legacyFile, parseCSV){
    const lists = await Promise.all([fromManifest(folder), fromGitHub(folder), fromListing(folder)]);
    const names = [...new Set(lists.flat())].sort();
    const urls = names.map(n => `${folder}/${encodeURIComponent(n)}`);
    if(legacyFile) urls.push(legacyFile);
    const files = [], rows = [], seen = new Set();
    const texts = await Promise.all(urls.map(u => fetch(u, {cache: 'no-cache'}).then(r => r.ok ? r.text() : null).catch(() => null)));
    texts.forEach((t, i) => {
      if(t == null) return;
      const label = urls[i] === legacyFile ? legacyFile : `${folder}/${names[i]}`;
      let n = 0;
      parseCSV(t).forEach(r => {
        const key = (r.id || '').trim() || (r.front || r.stem || '').trim().toLowerCase();
        if(!key || seen.has(key)) return;
        seen.add(key); rows.push(r); n++;
      });
      files.push({name: label, rows: n});
    });
    const label = files.length === 1 ? files[0].name : files.length ? `${files.length} files in ${folder}/` : `${folder}/`;
    return {rows, files, label};
  }

  // Several files picked in ⚙ Settings -> one combined list of rows
  async function fromFiles(fileList, parseCSV){
    const rows = [], seen = new Set(), files = [];
    for(const f of fileList){
      let n = 0;
      parseCSV(await f.text()).forEach(r => {
        const key = (r.id || '').trim() || (r.front || r.stem || '').trim().toLowerCase();
        if(!key || seen.has(key)) return;
        seen.add(key); rows.push(r); n++;
      });
      files.push({name: f.name, rows: n});
    }
    return {rows, files, label: files.length === 1 ? files[0].name : `${files.length} files`};
  }

  // site.json: {"subject": "...", "exam": "..."} written by the local apps whenever they save a bank
  const TITLE_LS = 'study_site_title_v1';
  let _siteMeta = {};
  function applyBrand(kind, d){
    let custom = '';
    try{ custom = (localStorage.getItem(TITLE_LS) || '').trim() }catch(e){}
    const what = kind === 'questions' ? 'Question Bank' : 'Flashcards';
    const subj = (d && d.subject || '').trim();
    const full = custom || (subj ? `${subj[0].toUpperCase() + subj.slice(1)} ${what}` : `Study ${what}`);
    document.title = full;
    const h = document.querySelector('header h1'); if(h) h.textContent = `📚 ${full}`;
  }
  async function brand(kind){
    let d = {};
    try{ d = await getJSON('site.json') }catch(e){}
    _siteMeta = d;
    applyBrand(kind, d);
    return d;
  }
  function setTitle(title, kind){
    const t = String(title || '').trim();
    try{ if(t) localStorage.setItem(TITLE_LS, t); else localStorage.removeItem(TITLE_LS) }catch(e){}
    applyBrand(kind, _siteMeta);
  }
  function customTitle(){ try{ return localStorage.getItem(TITLE_LS) || '' }catch(e){ return '' } }

  // Lazy KaTeX rendering for $...$, $$...$$, \(...\), \[...\] (fails silently offline)
  const KATEX_CDN = 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/';
  let katexPromise = null;
  function ensureKatex(){
    if(window.renderMathInElement) return Promise.resolve(true);
    if(katexPromise) return katexPromise;
    katexPromise = new Promise(resolve => {
      const css = document.createElement('link'); css.rel = 'stylesheet'; css.href = KATEX_CDN + 'katex.min.css'; document.head.appendChild(css);
      const s1 = document.createElement('script'); s1.src = KATEX_CDN + 'katex.min.js';
      s1.onload = () => {
        const s2 = document.createElement('script'); s2.src = KATEX_CDN + 'contrib/auto-render.min.js';
        s2.onload = () => resolve(true); s2.onerror = () => resolve(false); document.head.appendChild(s2);
      };
      s1.onerror = () => resolve(false);
      document.head.appendChild(s1);
    });
    return katexPromise;
  }
  function renderMath(root){
    if(!root || !/(\$|\\\(|\\\[)/.test(root.textContent || '')) return;
    ensureKatex().then(ok => {
      if(!ok || !window.renderMathInElement) return;
      try{
        window.renderMathInElement(root, {
          delimiters: [{left: '$$', right: '$$', display: true}, {left: '$', right: '$', display: false},
                       {left: '\\[', right: '\\]', display: true}, {left: '\\(', right: '\\)', display: false}],
          throwOnError: false,
        });
      }catch(e){}
    });
  }

  function printQuiz(qs, title){
    if(!qs || !qs.length) return;
    const esc = s => String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    const rich = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/\n/g, '<br>');
    const w = window.open('', '_blank');
    if(!w) return;
    const qHtml = qs.map((q, i) => `
      <div class="q">
        <div class="qhead"><b>${i + 1}.</b> <span class="meta">${esc(q.topic || '')}${q.level ? ' · L' + q.level : ''}</span></div>
        <div class="stem">${rich(q.stem)}</div>
        <ol type="A">${(q.choices || []).map(c => `<li>${esc(c.text)}</li>`).join('')}</ol>
      </div>`).join('');
    const keyHtml = qs.map((q, i) => {
      const ans = (q.choices || []).find(c => c.letter === q.answer);
      return `<div class="k"><b>${i + 1}. ${esc(q.answer)}${ans ? ' — ' + esc(ans.text) : ''}</b>`
        + (q.explanation ? `<div class="ex">${rich(q.explanation)}</div>` : '')
        + (q.objective ? `<div class="ob"><i>Objective:</i> ${rich(q.objective)}</div>` : '') + `</div>`;
    }).join('');
    w.document.write(`<!doctype html><html><head><meta charset="utf-8"><title>${esc(title || 'Practice Quiz')}</title>
      <style>body{font:13pt/1.45 Georgia,serif;max-width:740px;margin:24px auto;color:#111}
      h1{font-size:18pt;margin:0 0 14px;border-bottom:1.5px solid #333;padding-bottom:6px}
      .q{margin:0 0 18px;break-inside:avoid}.meta{font:9pt sans-serif;color:#555}
      .stem{margin:4px 0 6px}ol{margin:4px 0 0 22px;padding:0}li{margin:2px 0}
      .key{page-break-before:always}.k{margin:0 0 12px;break-inside:avoid;font-size:11pt}
      .ex{margin-top:3px}.ob{margin-top:3px;color:#444}
      @media print{button{display:none}}</style></head><body>
      <button onclick="window.print()" style="float:right;padding:6px 14px">Print / Save PDF</button>
      <h1>${esc(title || 'Practice Quiz')} (${qs.length} questions)</h1>${qHtml}
      <div class="key"><h1>Answer Key</h1>${keyHtml}</div></body></html>`);
    w.document.close();
    setTimeout(() => w.print(), 250);
  }

  window.StudyBank = { load, fromFiles, brand, setTitle, customTitle, renderMath, printQuiz };
})();
