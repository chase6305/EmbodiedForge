// Each cell represents the half-open interval starting at one native sample.
// A null loaded ray means the tip was below the solver reporting threshold.
(() => {
  if (!info.distance) return () => {};
  const panel = $("tipMap"), map = $("tipHistory"), ctx = map.getContext("2d");
  const chips = [...$("tipColors").children];
  const colors = ["#395569", "#70edc5", "#ffb56d", "#ff8185"];
  const names = [...$("digit").options].map(o => o.text);
  const cache = new WeakMap();
  const rowHeight = 27, top = 28, left = 77;
  let origin = 0, zoom = false, bounds;
  panel.hidden = false;
  chips.forEach((v, i) => v.style.setProperty("--chip", colors[i]));

  function state(row, j) {
    const gap = row[41 + 2*j];
    if (row[21 + 2*j] === null) return gap < 0 ? 2 : 0;
    return gap > 0 ? 3 : 1;
  }

  // Run lengths keep dragging and playback independent of the number of steps.
  function spans(rows) {
    if (!cache.has(rows)) {
      cache.set(rows, names.map((_, j) => {
        const ranges = [];
        let last = -1;
        rows.forEach((v, i) => {
          const s = state(v, j);
          if (s !== last) ranges.push({start: i, state: s});
          ranges.at(-1).stop = i + 1;
          last = s;
        });
        return ranges;
      }));
    }
    return cache.get(rows);
  }

  function center() {
    origin = Math.max(0, Math.min(samples.length - 64, tIndex - 32));
  }

  function setZoom(active) {
    zoom = active;
    $("tipZoom").setAttribute("aria-pressed", String(active));
    if (active) center();
  }

  function describe(row, j) {
    const val = row[tipColumns[j]];
    const force = val < 0.001 ? "小于 0.001 N" : n(val) + " N";
    return chips[state(row,j)].textContent + (row[21 + 2*j] === null ? "" : " " + force)
        + "，手模间距 " + n(row[41 + 2*j], 4) + " mm";
  }

  function refresh() {
    const row = samples[tIndex], old = originalTrace(), time = n(tIndex*.5, 1) + " ms";
    const active = names.filter((_, j) => row[21 + 2*j] !== null).length;
    const overlap = names.filter((_, j) => state(row,j) === 2).length;
    $("tipMapCount").textContent = time + "　" + active + " 指受力，" + overlap + " 指重叠但未受力";
    if (!panel.open || !map.clientWidth) return;
    const prev = old ? "原版 " + describe(old[tIndex],finger) + " → 新版 " : "";
    const read = names[finger] + "　" + time + "　" + prev + describe(row,finger);
    map.setAttribute("aria-valuenow", String(tIndex*.5));
    map.setAttribute("aria-valuetext", read);
    $("tipCurrent").textContent = read;
    $("tipRule").textContent = (old ? "每指上条为原版，下条为新版。上方指尖计数取新版。" : "") +
        "点选一行可同步最近距离和指尖剖面。左右键移动 0.5 ms，上下键换指。受力按法向力超过 0.000001 N 统计。";
    const last = samples.findLastIndex(v => v[21 + 2*finger] !== null);
    $("tipRelease").disabled = last < 0 || last + 1 >= samples.length;
    if (zoom && (tIndex < origin || tIndex >= origin + 64)) center();
    const w = map.clientWidth, h = map.clientHeight, d = Math.min(devicePixelRatio || 1, 2);
    if (map.width !== Math.round(w*d) || map.height !== Math.round(h*d)) {
      map.width = Math.round(w*d);
      map.height = Math.round(h*d);
    }
    ctx.setTransform(d,0,0,d,0,0);
    ctx.clearRect(0,0,w,h);
    const showValues = w >= 480;
    const width = w - left - (showValues ? 93 : 18);
    const first = zoom ? origin : 0, size = zoom ? 64 : samples.length;
    const x = i => left + (i-first) * width / size;
    bounds = {width, first, size};
    const ticks = width >= 660 ? 8 : width >= 310 ? 4 : 2;
    ctx.font = "12px ui-monospace, monospace";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#a0b5c0";
    ctx.fillText("毫秒", 4, 12);
    for (let i = 0; i <= ticks; i++) {
      const tick = first + size*i/ticks;
      const label = String(tick*.5);
      ctx.fillText(label, Math.min(w-ctx.measureText(label).width, x(tick)-ctx.measureText(label).width/2), 12);
    }

    function band(ranges, y, height) {
      ctx.fillStyle = colors[0];
      ctx.fillRect(left, y, width, height);
      for (const {start, stop, state} of ranges) {
        if (!state || stop <= first || start >= first + size) continue;
        const a = x(Math.max(start, first)), b = x(Math.min(stop, first + size));
        ctx.fillStyle = colors[state];
        ctx.fillRect(a, y, b-a, height);
      }
    }
    const current = spans(samples), baseline = old && spans(old);
    names.forEach((label, j) => {
      const y = top + rowHeight*j;
      if (j === finger) {
        ctx.fillStyle = "#23414c";
        ctx.fillRect(0, y, w, rowHeight);
      }
      ctx.fillStyle = j === finger ? "#ffffff" : "#b4c8d2";
      ctx.font = "13px system-ui, sans-serif";
      ctx.fillText(label, 4, y+13, left-8);
      if (showValues) {
        ctx.font = "12px ui-monospace, monospace";
        const load = row[tipColumns[j]];
        const value = row[21+2*j] === null ? "未受力" : (load < .001 ? "<0.001" : n(load)) + " N";
        ctx.fillText(value, w-5-ctx.measureText(value).width, y+13);
      }
      if (baseline) band(baseline[j], y+3, 9);
      band(current[j], baseline ? y+14 : y+5, baseline ? 9 : 16);
    });
    const pos = x(tIndex + .5);
    ctx.fillStyle = "#05141ecc";
    ctx.fillRect(pos-1.7, top-4, 3.4, rowHeight*10+4);
    ctx.fillStyle = "#fff";
    ctx.fillRect(pos-.7, top-4, 1.4, rowHeight*10+4);
    ctx.beginPath();
    ctx.moveTo(pos-4, top-6);
    ctx.lineTo(pos+4, top-6);
    ctx.lineTo(pos, top);
    ctx.fill();
  }

  function selectTip(j, tick) {
    video.pause();
    finger = Math.max(0, Math.min(9, j));
    $("digit").value = finger;
    tIndex = Math.max(0, Math.min(samples.length-1, tick));
    if (mode !== "near") $("nearMode").click();
    else setTime(tIndex);
  }
  function locate(event) {
    if (!bounds) return;
    const rect = map.getBoundingClientRect();
    const j = Math.floor((event.clientY - rect.top - top) / rowHeight);
    if (j < 0 || j >= 10) return;
    const offset = event.clientX - rect.left - left;
    const {width, first, size} = bounds;
    const tick = offset < 0 || offset >= width ? tIndex : first + Math.floor(offset*size/width);
    selectTip(j, tick);
  }
  map.onpointerdown = e => {
    map.setPointerCapture(e.pointerId);
    locate(e);
  };
  map.onpointermove = e => { if (map.hasPointerCapture(e.pointerId)) locate(e) };
  map.onkeydown = e => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const key = {ArrowRight:[0,1], ArrowLeft:[0,-1], ArrowUp:[-1,0], ArrowDown:[1,0]}[e.key];
    if (!key) return;
    e.preventDefault();
    e.stopPropagation();
    selectTip(finger + key[0], tIndex + key[1]);
  };
  $("tipZoom").onclick = () => { setZoom(!zoom); refresh() };
  $("tipRelease").onclick = () => {
    const last = samples.findLastIndex(v => v[21+2*finger] !== null);
    if (last < 0 || last+1 >= samples.length) return;
    tIndex = last+1;
    setZoom(true);
    selectTip(finger, tIndex);
  };
  panel.ontoggle = refresh;
  new ResizeObserver(refresh).observe(map);
  return refresh;
})()
