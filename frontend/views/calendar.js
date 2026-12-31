// Streamlit's built-in calendar follows the browser locale. Keep the app in English.
// Use UTC throughout so the day sent to FastAPI never shifts with the time zone.
export default function ({ parentElement: root, data, setTriggerValue }) {
  root.innerHTML = `
    <style>
      * { box-sizing:border-box }
      .field, .panel { font:normal 14px/1.4 var(--st-font,sans-serif); color:#233955 }
      label { display:block; min-height:1.5rem; margin-bottom:.25rem }
      .entry, .head { display:flex; align-items:center; gap:3px }
      .entry { background:#ffffffdc; border:1px solid #d5dfe7; height:2.5rem; border-radius:12px; padding:0 4px 0 12px }
      .entry:focus-within { border-color:#4d63a3 }
      input,button,select { font:inherit; color:inherit; border:0; background:none; border-radius:8px }
      input { flex:1; min-width:0; font-size:1rem }
      button,select { cursor:pointer; padding:0; height:32px }
      button:hover:enabled,select:hover { background:#eef1fb }
      button:disabled { color:#a7afbb; cursor:default }
      button:focus-visible,select:focus-visible { outline:2px solid #4d63a3 }
      .nav { width:32px; flex-shrink:0; font-size:20px; line-height:1 }
      svg { vertical-align:middle }
      .panel { position:fixed; inset:auto; margin:0; padding:12px; width:min(308px,96vw); max-height:95vh; overflow:auto;
               border:1px solid #d5dfe7; border-radius:15px; box-shadow:0 10px 30px #15254828; background:white }
      .head { justify-content:space-between; font-weight:600; margin-bottom:8px }
      .grid { display:grid; grid-template-columns:repeat(7,1fr); gap:2px }
      .grid span { color:#62728d; text-align:center; font-size:12px; padding:4px 0 }
      .grid [aria-pressed=true]:enabled { background:#4d63a3; color:white }
      .error { color:#932336; font-size:13px }
    </style>
    <div class="field" lang="en">
      <label for="date"></label>
      <div class="entry">
        <input id="date" type="text" placeholder="YYYY/MM/DD" maxlength="10" autocomplete="off" aria-describedby="err">
        <button type="button" class="nav" aria-label="Choose date" popovertarget="cal">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6">
            <rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 3v5m10-5v5M3 11h18"/>
          </svg>
        </button>
      </div>
      <div class="error" id="err" role="alert"></div>
      <div popover id="cal" class="panel" role="dialog" aria-label="Choose release date">
        <div class="head">
          <button class="nav" aria-label="Previous month">‹</button>
          <select aria-label="Month"></select><select aria-label="Year"></select>
          <button class="nav" aria-label="Next month">›</button>
        </div>
        <div class="grid"></div>
      </div>
    </div>`;
  const $ = s => root.querySelector(s);
  const panel = $('#cal'), input = $('#date'), grid = $('.grid');
  const [prev, next] = root.querySelectorAll('.head button');
  const [month, year] = root.querySelectorAll('select');
  const months = 'January February March April May June July August September October November December'.split(' ');
  const iso = d => d.toISOString().slice(0,10);
  let value = data.value;
  const allowed = s => s >= data.min && s <= data.max;
  $('label').textContent = data.label;
  const reset = () => { input.value = value.replaceAll('-', '/'); $('#err').textContent = ''; };
  reset();
  function pick(s) {
    panel.hidePopover();
    const changed = value !== s;
    value = s;
    reset();
    if (changed) setTriggerValue('pick', s);
  }
  input.onchange = () => {
    const s = input.value.trim().replaceAll('/', '-');
    const d = new Date(s);
    if (!Number.isNaN(+d) && iso(d) === s && allowed(s)) pick(s);
    else {
      reset();
      $('#err').textContent = 'Date unchanged. Use YYYY/MM/DD between ' + data.min + ' and ' + data.max + '.';
    }
  };
  input.onkeydown = e => {
    if (e.key === 'Enter') input.blur();
    if (e.key === 'Escape') reset();
    if (e.key === 'ArrowDown') { e.preventDefault(); panel.showPopover(); }
  };
  months.forEach((m,i) => month.add(new Option(m,i)));
  for (let i=+data.min.slice(0,4); i<=+data.max.slice(0,4); i++) year.add(new Option(i,i));
  function position() {
    if (!panel.matches(':popover-open')) return;
    const r = $('.entry').getBoundingClientRect();
    panel.style.left = Math.max(4, Math.min(r.left, innerWidth-panel.offsetWidth-8))+'px';
    panel.style.top = Math.max(4, r.bottom+panel.offsetHeight+12 < innerHeight
      ? r.bottom+5 : r.top-panel.offsetHeight-5)+'px';
  }
  function draw(y,m) {
    const date = day => new Date(Date.UTC(y,m,day));
    const first = date(1);
    year.value = first.getUTCFullYear();
    month.value = first.getUTCMonth();
    prev.disabled = iso(first) <= data.min;
    next.disabled = iso(new Date(Date.UTC(y,m+1,1))) > data.max;
    prev.onclick = () => draw(y,m-1);
    next.onclick = () => draw(y,m+1);
    for (const o of month.options) {
      const firstOfMonth = iso(new Date(Date.UTC(+year.value,+o.value,1)));
      o.disabled = firstOfMonth.slice(0,7) < data.min.slice(0,7) || firstOfMonth > data.max;
    }
    grid.replaceChildren();
    for (const name of ['Sun','Mon','Tue','Wed','Thu','Fri','Sat']) {
      const cell = document.createElement('span'); cell.textContent = name; grid.append(cell);
    }
    for (let i=1; date(i).getUTCMonth() === first.getUTCMonth(); i++) {
      const s = iso(date(i)), btn = document.createElement('button');
      if (i === 1) btn.style.gridColumnStart = first.getUTCDay()+1;
      btn.textContent = i;
      btn.disabled = !allowed(s);
      btn.setAttribute('aria-label', months[+month.value]+' '+i+', '+year.value);
      btn.setAttribute('aria-pressed', String(s === value));
      btn.onclick = () => pick(s);
      grid.append(btn);
    }
    position();
  }
  month.onchange = year.onchange = () => {
    const min = new Date(data.min);
    draw(+year.value, Math.max(+month.value, +year.value === min.getUTCFullYear() ? min.getUTCMonth() : 0));
  };
  panel.ontoggle = () => {
    if (!panel.matches(':popover-open')) return;
    const d = new Date(value);
    draw(d.getUTCFullYear(),d.getUTCMonth());
    grid.querySelector('[aria-pressed=true]')?.focus({preventScroll:true});
  };
  window.addEventListener('scroll',position,true);
  window.addEventListener('resize',position);
  return () => {
    window.removeEventListener('scroll',position,true);
    window.removeEventListener('resize',position);
  };
}
