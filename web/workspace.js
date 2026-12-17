'use strict';
const h = React.createElement;
const { useState, useEffect, useRef } = React;
const glyphs = {
  book: 'M12 6C9 4 5 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-3-1-7-1-10 1v14',
  search: 'M17 10.5a6.5 6.5 0 1 1-13 0 6.5 6.5 0 0 1 13 0ZM16 16l5 5',
  save: 'M6 3.5h12v17L12 16l-6 4.5z',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  back: 'M20 12H4m6-6-6 6 6 6',
  up: 'M5 19 19 5M6 5h13v13',
  trend: 'M3 17l6-6 4 4 8-10m-7 0h7v7',
  tune: 'M4 7h5m4 0h7M4 17h10m4 0h2M9 4v6h4V4zM14 14v6h4v-6z',
  close: 'M5 5l14 14M5 19 19 5',
  down: 'M6 9l6 6 6-6',
};
function icon(name, size = 19, fill = 'none') {
  return h(
    'svg',
    {
      width: size,
      height: size,
      viewBox: '0 0 24 24',
      fill,
      stroke: 'currentColor',
      strokeWidth: 1.7,
      strokeLinecap: 'round',
      strokeLinejoin: 'round',
      'aria-hidden': true,
    },
    h('path', { d: glyphs[name] }),
  );
}
const range = (n) => Array.from({ length: n }, (_, i) => i);
function Mark() {
  return h(
    'svg',
    { width: 34, height: 32, viewBox: '0 0 34 32', 'aria-hidden': true },
    h('path', { d: 'M1 6 12 2l8 3L9 9v18L1 24z', fill: '#162d64' }),
    h('path', { d: 'M11 11 23 6l8 3-12 5v16l-8-3z', fill: '#335cea' }),
    h('path', { d: 'M21 16 33 11v7l-12 5z', fill: '#729bff' }),
  );
}
function Figure({ variant }) {
  const paths = range(37).map((i) => {
    const t = i / 36;
    const points = range(156).map((j) => {
      const x = j / 155;
      const a = 2 * Math.PI * x;
      const wave = Math.sin(a * 1.22 - 1.3 + t * 2.7) * Math.sin(Math.PI * x);
      const y = variant
        ? 83 +
          31 * Math.sin(x * 9 + 2 * t) +
          23 * (t - 0.5) * Math.cos(x * 8) +
          17 * (t - 0.5)
        : 82 + wave * 48 + (t - 0.5) * 48 * Math.cos(2 * a + 0.3);
      return (
        (j ? 'L' : 'M') +
        (14 + x * 368 + 15 * Math.sin(t * 3 + x * 3)).toFixed(1) +
        ' ' +
        y.toFixed(1)
      );
    });
    return h('path', {
      key: i,
      d: points.join(' '),
      strokeWidth: 0.9,
      stroke: i % 6 ? '#3c62d2' : '#102f87',
      fill: 'none',
      opacity: 0.45 + t * 0.48,
    });
  });
  return h(
    'svg',
    { className: 'figure', viewBox: '0 0 404 163', 'aria-hidden': true },
    h(
      'defs',
      null,
      h(
        'pattern',
        { id: 'dots', width: 13, height: 13, patternUnits: 'userSpaceOnUse' },
        h('circle', { cx: 1, cy: 1, r: 0.72, fill: '#bfcbea' }),
      ),
    ),
    h('rect', { width: 404, height: 163, fill: 'url(#dots)' }),
    ...paths,
  );
}
const intros = [
  'How tokens share context across a sequence',
  'How layers learn from prediction errors',
  'How retrieved evidence shapes an answer',
  'How repeated denoising produces images',
  'How agents learn from delayed rewards',
  'How words become vectors',
  'How shared filters recognise patterns',
  'How neighbouring nodes exchange information',
  'How training objectives shape predictions',
  'How a network remembers earlier inputs',
  'How small updates adapt a large model',
  'How two networks learn through competition',
  'How a gradient history changes an update',
  'How pictures and captions share a space',
  'How models act on observations',
];
function Sketch({ index }) {
  const style = index % 6;
  const ink = [
    '#2b53bf',
    '#167465',
    '#a85129',
    '#714b98',
    '#246394',
    '#78602c',
  ][style];
  let shapes = [];
  const line = (x1, y1, x2, y2, o = 0.58) =>
    shapes.push(h('line', { key: shapes.length, x1, y1, x2, y2, opacity: o }));
  const dot = (cx, cy, r = 2.4, solid = true) =>
    shapes.push(
      h('circle', {
        key: shapes.length,
        cx,
        cy,
        r,
        fill: solid ? ink : '#fff',
      }),
    );
  if (style === 0) {
    for (let i = 0; i < 5; i++)
      for (let j = 0; j < 5; j++)
        line(
          7 + i * 10,
          8,
          7 + j * 10,
          33,
          i === j || i + j === 4 ? 0.9 : 0.25,
        );
    for (let i = 0; i < 5; i++) {
      dot(7 + i * 10, 8);
      dot(7 + i * 10, 33, 2.5, false);
    }
  } else if (style === 1) {
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 4; j++) {
        line(6, 9 + 12 * i, 27, 4 + 11 * j);
        if (i < 2) line(27, 4 + 11 * j, 48, 14 + 14 * i);
      }
    for (let i = 0; i < 3; i++) dot(6, 9 + i * 12);
    for (let i = 0; i < 4; i++) dot(27, 4 + 11 * i, 2.6, false);
    dot(48, 14);
    dot(48, 28);
  } else if (style === 2) {
    for (let i = 0; i < 3; i++) {
      const x = 5 + i * 5,
        y = 11 - 4 * i;
      shapes.push(
        h('rect', {
          key: shapes.length,
          x,
          y,
          width: 19,
          height: 25,
          fill: '#fff',
        }),
      );
      line(x + 4, y + 6, x + 14, y + 6);
      line(x + 4, y + 10, x + 14, y + 10);
    }
    line(34, 15, 46, 15, 1);
    line(46, 15, 46, 31, 1);
    dot(46, 31, 4);
  } else if (style === 3) {
    for (let i = 0; i < 50; i++)
      dot(
        5 + ((i * 31) % 45),
        21 + Math.sin(i * 5.7) * (((i * 31) % 45) * 0.36 + 1),
        0.8,
      );
  } else if (style === 4) {
    const pts = [
      [6, 30],
      [17, 14],
      [29, 26],
      [43, 10],
      [47, 31],
    ];
    pts.forEach(([x, y], i) => {
      if (i) line(...pts[i - 1], x, y, 1);
      dot(x, y, 3, i !== 3);
    });
    line(6, 30, 47, 31);
  } else {
    line(5, 35, 49, 35);
    line(9, 4, 9, 39);
    for (let i = 0; i < 18; i++)
      dot(14 + ((17 * i) % 31), 24 + Math.cos(i * 12) * 6 - i * 0.75, 1.4);
  }
  return h(
    'svg',
    {
      className: 'sketch',
      viewBox: '0 0 54 42',
      stroke: ink,
      strokeWidth: 1,
      fill: 'none',
      'aria-hidden': true,
    },
    ...shapes,
  );
}
const formatDate = (s) =>
  s
    ? new Date(s + 'T00:00:00').toLocaleDateString('en-GB', {
        day: 'numeric',
        month: 'short',
        year: 'numeric',
      })
    : '';
const labelRef = ([i, j]) => '[' + (i + 1) + '.' + (j + 1) + ']';
const names = {
  overview: 'Overview',
  comparison: 'Across studies',
  caution: 'What remains uncertain',
  concept: 'The idea',
  mechanism: 'How it works',
  example: 'In a paper',
  answer: 'Check your understanding',
};
function refs(result, list) {
  return list.map(([i, j]) => {
    const p = result.sources[i],
      id = 'passage-' + p.id + '-' + j;
    return h(
      'a',
      {
        className: 'cite',
        key: id,
        href: '#' + id,
        title: p.title,
        'aria-label': 'See passage ' + (j + 1) + ' in ' + p.title,
        onClick: () => {
          const el = document.getElementById(id)?.closest('details');
          if (el) el.open = true;
        },
      },
      labelRef([i, j]),
    );
  });
}
function Paper({ paper: p, saved, toggle, run, index, numbered }) {
  const url = safeLink(p.url);
  return h(
    'article',
    { className: 'paper', id: 'paper-' + p.id },
    h(
      'div',
      { className: 'paperBody' },
      h(
        'div',
        { className: 'meta' },
        numbered && h('b', null, '[' + (index + 1) + '] '),
        p.classic && h('b', null, 'Foundation · '),
        [formatDate(p.date), p.field, p.kind].filter(Boolean).join('  ·  '),
      ),
      h(
        'h3',
        null,
        url
          ? h(
              'a',
              { href: url, target: '_blank', rel: 'noreferrer' },
              p.title,
              ' ',
              icon('up', 14),
            )
          : p.title,
      ),
      h('div', { className: 'authors' }, p.authors),
      h(
        'div',
        { className: 'paperActions' },
        h(
          'button',
          { onClick: () => run('gaps', p.title, p) },
          'Research potential',
          icon('arrow', 15),
        ),
        h(
          'button',
          { onClick: () => run('learn', p.title, p) },
          'Study this paper',
        ),
      ),
      h(
        'details',
        null,
        h('summary', null, 'Source passages (' + p.evidence.length + ')'),
        p.evidence.length
          ? p.evidence.map((item, i) =>
              h(Evidence, {
                key: item.passage_sha256 + '-' + item.offset + '-' + i,
                item,
                source: p.id,
                index: i,
              }),
            )
          : h('p', null, 'No supporting passage extracted.'),
      ),
    ),
    h(
      'button',
      {
        className: 'bookmark',
        onClick: () => toggle(p),
        'aria-label': saved ? 'Saved' : 'Save',
        'aria-pressed': saved,
        title: saved ? 'Remove from reading list' : 'Save to reading list',
      },
      icon('save', 20, saved ? 'currentColor' : 'none'),
    ),
  );
}
function SelfTest({ question, answer, links }) {
  return h(
    'details',
    { className: 'quiz' },
    h(
      'summary',
      null,
      h('span', null, 'Check your understanding'),
      h('strong', null, question),
      h('em', null, 'Reveal answer ', icon('down', 15)),
    ),
    h('p', null, answer, ' ', links),
  );
}
function Synthesis({ result, run, working }) {
  const extra = result.analysis,
    lesson = result.lesson,
    survey = result.survey,
    gap = result.mode === 'gaps';
  if (!result.sources.length) return null;
  return h(
    'section',
    { className: 'synthesis' },
    h(
      'div',
      { className: 'meta' },
      gap
        ? 'Research potential'
        : result.mode === 'learn'
          ? 'Study notes'
          : 'Literature survey',
      '  /  ',
      result.sources.length,
      ' ',
      result.sources.length === 1 ? 'paper' : 'papers',
    ),
    h('h2', null, lesson?.name || result.objective),
    result.mode === 'learn' &&
      !lesson &&
      result.sources[0]?.evidence?.length > 0 &&
      h(
        'div',
        { className: 'proposal' },
        h('h3', null, 'Start with the evidence'),
        h(
          'blockquote',
          null,
          result.sources[0].evidence[0].quote,
          ' ',
          refs(result, [[0, 0]]),
        ),
      ),
    lesson &&
      h(
        React.Fragment,
        null,
        h(
          'p',
          { className: 'lead' },
          lesson.idea,
          ' ',
          refs(result, lesson.refs),
        ),
        h(SelfTest, { question: lesson.check, answer: lesson.answer }),
      ),
    gap &&
      h(
        'p',
        { className: 'guide' },
        'Treat each idea as a hypothesis. Search for later work before claiming a gap.',
      ),
    gap &&
      result.signals?.slice(0, 2).map((s, i) => {
        const idea = extra?.notes?.find((x) => x.refs[0][0] === s.refs[0][0]);
        return h(
          'section',
          { className: 'proposal', key: i },
          h(
            'h3',
            null,
            s.extension
              ? 'Starting point for an extension'
              : 'What the paper flags',
          ),
          h('blockquote', null, s.text, ' ', refs(result, s.refs)),
          idea &&
            h(
              React.Fragment,
              null,
              h('h3', null, 'A question to investigate'),
              h('p', { className: 'lead' }, idea.question),
              h('h3', null, 'Why it could matter'),
              h('p', null, idea.value),
              h('h3', null, 'How to test it'),
              h('p', null, idea.experiment),
              h(
                'button',
                {
                  className: 'outline',
                  onClick: () => run('topic', idea.prior_search),
                },
                'Check for related work ',
                icon('arrow', 16),
              ),
            ),
        );
      }),
    !gap &&
      extra?.notes?.map((n) =>
        n.kind === 'answer'
          ? lesson
            ? null
            : h(SelfTest, {
                key: n.kind,
                question: n.check,
                answer: n.text,
                links: refs(result, n.refs),
              })
          : n.kind === 'concept' && lesson
            ? null
            : h(
                'section',
                { key: n.kind },
                h('h3', null, names[n.kind]),
                h('p', null, n.text, ' ', refs(result, n.refs)),
              ),
      ),
    working &&
      h(
        'div',
        { className: 'progress', role: 'status' },
        gap
          ? 'Developing a testable question from the evidence…'
          : lesson
            ? 'Connecting the idea to recent papers…'
            : 'Reading the selected passages locally…',
      ),
    extra?.status === 'unavailable' &&
      h(
        'p',
        { className: 'guide' },
        'Local generation is unavailable. You can still read the source passages below.',
      ),
    extra?.status === 'insufficient' &&
      h(
        'p',
        { className: 'guide' },
        'No additional explanation passed the evidence checks. Review the passages below.',
      ),
    survey &&
      h(
        React.Fragment,
        null,
        h('h3', null, 'Paper by paper'),
        [...survey.comparisons, ...survey.insights].map((v, i) =>
          h(
            'p',
            { key: i },
            v.kind === 'Excerpt' ? '“' + v.text + '”' : v.text,
            ' ',
            refs(result, v.refs),
          ),
        ),
      ),
    h(
      'small',
      null,
      [extra?.engine, survey?.engine].filter(Boolean).join('  ·  '),
      '  ',
      'Select a citation to inspect its source.',
    ),
  );
}

function safeLink(url) {
  return typeof url === 'string' &&
    (/^https?:\/\//i.test(url) ||
      /^\/api\/pdfs\/[a-f0-9]{64}#page=\d+$/.test(url))
    ? url
    : undefined;
}
function Evidence({ item, source, index }) {
  const [check, setCheck] = useState('');
  async function verify() {
    try {
      const res = await fetch('/api/verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source,
          passage_sha256: item.passage_sha256,
          offset: item.offset,
          quote: item.quote,
          page: item.page,
        }),
      });
      if (!res.ok) throw Error();
      setCheck(
        (await res.json()).verified
          ? 'Exact passage verified'
          : 'Passage no longer matches',
      );
    } catch {
      setCheck('Verification unavailable');
    }
  }
  return h(
    'div',
    { className: 'passage', id: 'passage-' + source + '-' + index },
    h('strong', null, item.facet),
    h('blockquote', null, item.quote),
    h('small', null, item.section, item.page ? ' · page ' + item.page : ''),
    item.page &&
      safeLink(item.url) &&
      h(
        'a',
        { href: item.url, target: '_blank', rel: 'noreferrer' },
        ' · Open page',
      ),
    h(
      'div',
      { className: 'actions' },
      h('button', { onClick: verify }, 'Verify passage'),
      h('small', { role: 'status' }, check),
    ),
  );
}
function exportReport(result) {
  const lines = [
    '# ' + result.objective,
    '',
    result.status,
    ...(result.analysis?.notes || []).flatMap((n) => [
      '',
      '## ' + names[n.kind],
      n.text + ' ' + n.refs.map(labelRef).join(' '),
    ]),
    '',
    ...(result.survey?.insights.length
      ? [
          '## Cited synthesis',
          result.survey.engine,
          ...[...result.survey.comparisons, ...result.survey.insights].map(
            (item) =>
              '\n' +
              (item.kind === 'Excerpt' ? '> ' : '') +
              (item.kind === 'Excerpt'
                ? item.text.replaceAll('\n', '\n> ')
                : item.text) +
              ' ' +
              item.refs
                .map(([i, j]) => '[' + (i + 1) + '.' + (j + 1) + ']')
                .join(' '),
          ),
          '',
        ]
      : []),
    '## Retrieval plan',
    ...result.plan.map((q) => '- ' + q),
  ];
  for (const [i, p] of result.sources.entries()) {
    lines.push(
      '',
      '## [' + (i + 1) + '] ' + p.title,
      [p.authors, p.date, p.kind].filter(Boolean).join(' · '),
      '',
      p.url || '',
    );
    for (const [j, e] of p.evidence.entries())
      lines.push(
        '',
        '[' +
          (i + 1) +
          '.' +
          (j + 1) +
          '] ' +
          e.facet +
          ' · ' +
          e.section +
          (e.page ? ' · p. ' + e.page : ''),
        '',
        '> ' + e.quote.replaceAll('\n', '\n> '),
      );
  }
  const ref = (id) => result.sources.findIndex((p) => p.id === id) + 1;
  for (const q of result.questions)
    lines.push(
      '',
      'Research question [' + ref(q.source) + ']: ' + q.question,
      '> ' + q.quote,
    );
  for (const t of result.tensions)
    lines.push(
      '',
      'Comparison to verify: ' +
        t.metric +
        ' [' +
        t.sources.map(ref).join(', ') +
        ']',
      ...t.quotes.map((q) => '> ' + q),
    );
  lines.push(
    '',
    'Publication years in selected sources: ' + JSON.stringify(result.years),
  );
  const href = URL.createObjectURL(
    new Blob([lines.join('\n')], { type: 'text/markdown' }),
  );
  const a = document.createElement('a');
  a.href = href;
  a.download = 'paperpulse-review.md';
  a.click();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
}
function Notes({ result }) {
  const name = (id) =>
    result.sources.find((p) => p.id === id)?.title || 'Source';
  return h(
    'section',
    { className: 'review' },
    h(
      'div',
      { className: 'sectionbar' },
      h('h2', null, 'Review notes'),
      h('button', { onClick: () => exportReport(result) }, 'Export Markdown'),
    ),
    h('p', null, result.coverage),
    h(
      'details',
      null,
      h('summary', null, 'Retrieval plan'),
      h(
        'ol',
        null,
        result.plan.map((q) => h('li', { key: q }, q)),
      ),
    ),
    result.sources.length > 0 &&
      h(
        'details',
        null,
        h('summary', null, 'Compare reported methods and results'),
        h(
          'div',
          { className: 'tablewrap' },
          h(
            'table',
            null,
            h(
              'thead',
              null,
              h(
                'tr',
                null,
                ...['Paper', 'Methods', 'Results'].map((x) =>
                  h('th', { key: x }, x),
                ),
              ),
            ),
            h(
              'tbody',
              null,
              result.sources.map((p) =>
                h(
                  'tr',
                  { key: p.id },
                  h('th', null, h('a', { href: '#paper-' + p.id }, p.title)),
                  ...['Methods', 'Results'].map((f) =>
                    h(
                      'td',
                      { key: f },
                      p.evidence.find((e) => e.facet === f)?.quote ||
                        'No passage extracted',
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    h('h3', null, 'Questions for further study'),
    result.questions.length
      ? result.questions.map((q) =>
          h(
            'p',
            { key: q.source },
            q.question,
            ' ',
            h('a', { href: '#paper-' + q.source }, name(q.source)),
            h('small', null, ' — ' + q.quote),
          ),
        )
      : h('p', null, 'No explicit limitation found in the selected passages.'),
    h('h3', null, 'Comparisons to verify'),
    result.tensions.length
      ? result.tensions.map((t, i) =>
          h(
            'p',
            { key: i },
            'Opposite reported directions for ' +
              t.metric +
              '. Check datasets and measurement conditions. ',
            t.sources.map((id, j) =>
              h(
                'a',
                { key: id, href: '#paper-' + id },
                'Source ' + (j + 1) + ' ',
              ),
            ),
          ),
        )
      : h(
          'p',
          null,
          'No opposing metric directions detected by the passage rules.',
        ),
    Object.keys(result.years).length > 0 &&
      h(
        'small',
        null,
        'Selected papers by year · ' +
          Object.entries(result.years)
            .map(([y, n]) => y + ' (' + n + ')')
            .join(', '),
      ),
  );
}

function App() {
  const [view, setView] = useState('study'),
    [query, setQuery] = useState(''),
    [stats, setStats] = useState(null),
    [trends, setTrends] = useState(null);
  const [result, setResult] = useState(null),
    [busy, setBusy] = useState(false),
    [working, setWorking] = useState(false),
    [error, setError] = useState('');
  const [source, setSource] = useState('all'),
    [start, setStart] = useState(''),
    [end, setEnd] = useState(''),
    [exact, setExact] = useState(false),
    [level, setLevel] = useState('introductory');
  const [more, setMore] = useState(false),
    [filters, setFilters] = useState(false);
  const [saved, setSaved] = useState(() => {
    try {
      const a = JSON.parse(
        localStorage.getItem('paperpulse.library.v1') || '[]',
      );
      return Array.isArray(a)
        ? a.filter((p) => p?.title && Array.isArray(p.evidence))
        : [];
    } catch {
      return [];
    }
  });
  const current = useRef(null),
    notes = useRef(new Map()),
    history = useRef([]),
    input = useRef(null);
  const study = view === 'study',
    research = view === 'research',
    reading = view === 'saved';
  const selected =
    source !== 'all' || start || end || exact || level === 'advanced';
  useEffect(() => {
    fetch('/api/library')
      .then((r) => {
        if (!r.ok) throw Error();
        return r.json();
      })
      .then((s) => {
        setStats(s);
        return fetch('/api/trends');
      })
      .then((r) => r.json())
      .then(setTrends)
      .catch(() => setTrends({}));
    function shortcut(e) {
      if (
        e.key === '/' &&
        !['TEXTAREA', 'INPUT', 'SELECT'].includes(
          document.activeElement.tagName,
        )
      ) {
        e.preventDefault();
        input.current?.focus();
      }
    }
    document.addEventListener('keydown', shortcut);
    return () => {
      current.current?.abort();
      document.removeEventListener('keydown', shortcut);
    };
  }, []);
  function toggle(p) {
    const next = saved.some((x) => x.id === p.id)
      ? saved.filter((x) => x.id !== p.id)
      : [p, ...saved];
    setSaved(next);
    try {
      localStorage.setItem('paperpulse.library.v1', JSON.stringify(next));
    } catch {
      setError('Bookmarks will last for this session only.');
    }
  }
  function stop() {
    current.current?.abort();
    setBusy(false);
    setWorking(false);
    setError('');
    window.scrollTo(0, 0);
  }
  function clearFilters() {
    setStart('');
    setEnd('');
    setSource('all');
    setExact(false);
    setLevel('introductory');
  }
  function open(next) {
    stop();
    history.current = [];
    setView(next);
    setResult(null);
    setQuery('');
    setFilters(false);
    clearFilters();
  }
  function back() {
    const last = history.current.pop();
    if (!last) {
      open(view);
      return;
    }
    stop();
    setView(last.view);
    setQuery(last.query);
    setResult(last.result);
    setFilters(false);
    setSource(last.source);
    setStart(last.start);
    setEnd(last.end);
    setExact(last.exact);
    setLevel(last.level);
    if (last.result?.analysis_id && !last.result.analysis)
      loadNotes(last.result);
  }
  function remember() {
    history.current.push({
      view,
      query,
      result,
      source,
      start,
      end,
      exact,
      level,
    });
    if (history.current.length > 10) history.current.shift();
  }
  function trend(t) {
    remember();
    stop();
    clearFilters();
    setView('research');
    setQuery(t.name);
    setResult({
      mode: 'trend',
      sources: t.papers,
      status: 'Recent papers · ' + t.name,
    });
  }
  async function post(url, body, controller) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    if (!res.ok)
      throw Error('Could not load this selection. Please try again.');
    return res.json();
  }
  async function loadNotes(data, controller = new AbortController()) {
    const cached = notes.current.get(data.analysis_id);
    if (cached) {
      setResult({ ...data, analysis: cached });
      return;
    }
    current.current = controller;
    setWorking(true);
    try {
      const a = await post('/api/analysis/' + data.analysis_id, {}, controller);
      if (a.status === 'ready') {
        notes.current.set(data.analysis_id, a);
        if (notes.current.size > 16)
          notes.current.delete(notes.current.keys().next().value);
      }
      if (!controller.signal.aborted) setResult({ ...data, analysis: a });
    } catch (e) {
      if (!controller.signal.aborted)
        setResult({ ...data, analysis: { status: 'unavailable' } });
    } finally {
      if (!controller.signal.aborted) setWorking(false);
    }
  }
  async function run(mode, word, paper = null) {
    const q = word.trim();
    if (!q) {
      input.current?.focus();
      return;
    }
    if (!paper && start && end && start > end) {
      setError('The end date must be after the start date.');
      return;
    }
    remember();
    stop();
    const controller = new AbortController();
    current.current = controller;
    setView(mode === 'learn' ? 'study' : 'research');
    setQuery(q);
    setFilters(false);
    if (paper) clearFilters();
    setResult(null);
    setBusy(true);
    try {
      const data = await post(
        '/api/search',
        {
          query: q.slice(0, 600),
          mode,
          source: paper ? 'all' : source,
          start: paper ? null : start || null,
          end: paper ? null : end || null,
          level,
          paper_id: paper?.id || null,
          limit: mode === 'learn' ? 5 : mode === 'topic' ? 10 : 6,
        },
        controller,
      );
      if (controller.signal.aborted) return;
      data.mode = mode;
      setResult(data);
      setBusy(false);
      if (data.analysis_id) await loadNotes(data, controller);
    } catch (e) {
      if (!controller.signal.aborted) setError(e.message);
    } finally {
      if (!controller.signal.aborted) {
        setWorking(false);
        setBusy(false);
      }
    }
  }
  const list = reading
    ? saved
    : result?.sources || (research ? stats?.recent : []) || [];
  const isReport = ['survey', 'learn', 'gaps'].includes(result?.mode);
  function submit(e) {
    e.preventDefault();
    run(study ? 'learn' : exact ? 'paper' : 'topic', query);
  }
  const options = (values) =>
    values.map(([v, n]) => h('option', { key: v, value: v }, n));
  const noResult = !result && !busy;
  return h(
    React.Fragment,
    null,
    h(
      'header',
      null,
      h(
        'div',
        { className: 'bar' },
        h(
          'button',
          { className: 'brand', onClick: () => open('study') },
          h(Mark),
          'PaperPulse',
        ),
        h(
          'nav',
          { 'aria-label': 'Main sections' },
          ...['study', 'research'].map((v) =>
            h(
              'button',
              {
                key: v,
                'aria-current': view === v ? 'page' : undefined,
                onClick: () => open(v),
              },
              v === 'study' ? 'Study' : 'Research',
            ),
          ),
        ),
        h(
          'button',
          {
            className: 'savedLink',
            'aria-label': 'Reading list (' + saved.length + ')',
            'aria-pressed': reading,
            onClick: () => open('saved'),
          },
          icon('save', 18),
          h('span', null, 'Reading list'),
          h('b', null, saved.length),
        ),
      ),
    ),
    h(
      'main',
      null,
      (result || busy) &&
        !reading &&
        h(
          'button',
          { className: 'back', onClick: back },
          icon('back', 16),
          'Back',
        ),
      !reading &&
        h(
          React.Fragment,
          null,
          noResult &&
            h(
              'div',
              { className: 'hero' },
              h(
                'div',
                null,
                h(
                  'div',
                  { className: 'eyebrow' },
                  study ? 'Study room' : 'Paper library',
                ),
                h('h1', null, study ? 'Learn from papers' : 'Research papers'),
                h(
                  'p',
                  null,
                  study
                    ? 'Explore a concept from its foundations to the latest work.'
                    : 'Find a paper, examine its evidence and explore what to test next.',
                ),
              ),
              h(Figure, { variant: research }),
            ),
          h(
            'form',
            { onSubmit: submit },
            h(
              'div',
              { className: 'query' },
              icon('search', 23),
              h('input', {
                ref: input,
                'aria-label': 'Research question',
                type: 'search',
                value: query,
                required: true,
                maxLength: 600,
                onChange: (e) => setQuery(e.target.value),
                placeholder: study
                  ? 'Search a concept'
                  : 'Topic or paper title',
              }),
              h(
                'button',
                {
                  className: 'filterButton' + (selected ? ' selected' : ''),
                  type: 'button',
                  title: 'Filters',
                  'aria-label': 'Filters',
                  'aria-expanded': filters,
                  onClick: () => setFilters(!filters),
                },
                icon('tune'),
              ),
              h(
                'button',
                { className: 'primary', disabled: busy },
                study ? 'Study' : 'Search',
                icon('arrow', 17),
              ),
            ),
            (filters || selected) &&
              h(
                'div',
                { className: 'filters' },
                h(
                  'label',
                  null,
                  'Source',
                  h(
                    'select',
                    {
                      value: source,
                      onChange: (e) => setSource(e.target.value),
                    },
                    ...options([
                      ['all', 'All papers'],
                      ['research', 'Abstracts'],
                      ['pdf', 'Full-text PDFs'],
                    ]),
                  ),
                ),
                study
                  ? h(
                      'label',
                      null,
                      'Level',
                      h(
                        'select',
                        {
                          value: level,
                          onChange: (e) => setLevel(e.target.value),
                        },
                        ...options([
                          ['introductory', 'Introductory'],
                          ['advanced', 'Advanced'],
                        ]),
                      ),
                    )
                  : h(
                      'label',
                      null,
                      'Match',
                      h(
                        'select',
                        {
                          value: exact ? 'title' : 'topic',
                          onChange: (e) => setExact(e.target.value === 'title'),
                        },
                        ...options([
                          ['topic', 'Topic'],
                          ['title', 'Specific paper'],
                        ]),
                      ),
                    ),
                h(
                  'label',
                  null,
                  'From',
                  h('input', {
                    type: 'date',
                    value: start,
                    onChange: (e) => setStart(e.target.value),
                  }),
                ),
                h(
                  'label',
                  null,
                  'Through',
                  h('input', {
                    type: 'date',
                    value: end,
                    onChange: (e) => setEnd(e.target.value),
                  }),
                ),
                h(
                  'button',
                  {
                    type: 'button',
                    onClick: () => {
                      clearFilters();
                      setFilters(false);
                    },
                  },
                  'Reset',
                ),
              ),
          ),
        ),
      error && h('p', { role: 'alert' }, error),
      busy &&
        h(
          'p',
          { className: 'progress', role: 'status' },
          'Reading papers from the library…',
        ),
      noResult &&
        study &&
        h(
          'div',
          { className: 'home' },
          h(
            'section',
            null,
            h(
              'div',
              { className: 'sectionbar' },
              h('h2', null, 'Core concepts'),
              stats?.concepts?.length > 6 &&
                h(
                  'button',
                  { className: 'link', onClick: () => setMore(!more) },
                  more ? 'Show fewer' : 'View all ' + stats.concepts.length,
                  icon(more ? 'down' : 'arrow', 16),
                ),
            ),
            ...(stats?.concepts || [])
              .slice(0, more ? undefined : 6)
              .map((name, i) =>
                h(
                  'button',
                  {
                    className: 'concept',
                    key: name,
                    onClick: () => run('learn', name),
                  },
                  h(Sketch, { index: i }),
                  h(
                    'span',
                    null,
                    h('strong', null, name),
                    h('small', null, intros[i]),
                  ),
                  icon('arrow', 18),
                ),
              ),
            !stats &&
              h(
                'p',
                { className: 'progress' },
                trends ? 'Library not available' : 'Opening the library…',
              ),
          ),
          h(
            'aside',
            null,
            h(
              'div',
              { className: 'sectionbar' },
              h('h2', null, 'Trending this week'),
              icon('trend', 21),
            ),
            trends?.dates &&
              h(
                'small',
                null,
                formatDate(trends.dates[1]).slice(0, -5) +
                  ' – ' +
                  formatDate(trends.dates[2]),
              ),
            ...(trends?.topics || []).map((t) =>
              h(
                'button',
                { className: 'trend', key: t.name, onClick: () => trend(t) },
                h('strong', null, t.name),
                icon('up', 16),
                h('small', null, t.count + ' papers'),
                h('b', null, '+' + t.change.toFixed(1) + ' / 1k'),
              ),
            ),
            !trends
              ? h('p', { className: 'progress' }, 'Comparing recent papers…')
              : !trends.topics?.length
                ? h(
                    'p',
                    null,
                    'No recent increase detected in the available data.',
                  )
                : h(
                    'p',
                    { className: 'explain' },
                    'Change per 1,000 indexed papers compared with the previous week. Select a topic to read its latest papers.',
                  ),
            h(
              'div',
              { className: 'libraryNote' },
              icon('book', 20),
              h(
                'div',
                null,
                h('strong', null, stats?.papers.toLocaleString() + ' papers'),
                h(
                  'small',
                  null,
                  'Latest publication · ' + formatDate(stats?.latest),
                ),
              ),
            ),
          ),
        ),
      result &&
        !!list.length &&
        !isReport &&
        h(
          'div',
          { className: 'toolrow' },
          h(
            'button',
            { className: 'outline', onClick: () => run('survey', query) },
            'Write survey',
            icon('arrow', 16),
          ),
          h(
            'button',
            { className: 'outline', onClick: () => run('gaps', query) },
            'Explore research gaps',
            icon('arrow', 16),
          ),
          h(
            'button',
            { className: 'outline', onClick: () => run('learn', query) },
            'Study topic',
            icon('arrow', 16),
          ),
        ),
      isReport &&
        h(Synthesis, { key: result.analysis_id, result, run, working }),
      result?.analysis?.status === 'unavailable' &&
        !working &&
        h(
          'button',
          { className: 'outline', onClick: () => loadNotes(result) },
          'Retry explanation',
        ),
      result?.mode === 'survey' && !!list.length && h(Notes, { result }),
      reading && h('h1', { className: 'reading' }, 'Reading list'),
      ((research && !busy) || reading || result) &&
        h(
          'section',
          { className: 'results' },
          h(
            'div',
            { className: 'sectionbar' },
            h(
              'h2',
              null,
              reading
                ? 'Saved papers'
                : isReport
                  ? 'Sources'
                  : result?.status || 'Latest in the library',
            ),
            h(
              'small',
              null,
              result || reading
                ? list.length + ' papers'
                : stats
                  ? stats.papers.toLocaleString() + ' in the library'
                  : '',
            ),
          ),
          !list.length &&
            h(
              'p',
              null,
              reading
                ? 'Save papers using the bookmark beside each title.'
                : busy || !stats
                  ? 'Opening the library…'
                  : 'No matching papers. Try a broader term or clear the filters.',
            ),
          ...list.map((p, i) =>
            h(Paper, {
              paper: p,
              key: p.id + ':' + i,
              index: i,
              numbered: isReport,
              toggle,
              run,
              saved: saved.some((x) => x.id === p.id),
            }),
          ),
        ),
    ),
    h(
      'footer',
      null,
      h('span', null, 'PaperPulse'),
      h(
        'span',
        null,
        'Local library',
        stats ? '  /  ' + stats.passages + ' PDF passages' : '',
      ),
    ),
  );
}
ReactDOM.createRoot(document.getElementById('root')).render(h(App));
