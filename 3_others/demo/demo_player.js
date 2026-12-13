// Transcript masking demo player, used by demo.html.
// DemoPlayer.mount(host, data, opts) draws the player inside host (in a shadow root, so its styles
// do not touch the page) and returns { play, pause, toggle, replay, reset, seekEnd, layout, state, ... }.
//   opts.audioBase   prefix for the audio paths in data (default "")
//   opts.onState     called with "ready" | "playing" | "paused" | "ended"
//   opts.onAudio     called with (utterance number, "playing" | "blocked: <reason>")
// Fonts come from the page: it must declare the "Pretendard" font family.
(function () {
  var CSS = [
    ":host { display: block; --ink: #1E2740; --navy: #1D315D; --line: #CBD3E6; --bar: #EEF2FB; --tag: #7F8DB3; --leak: #D8431F; }",
    "* { box-sizing: border-box; margin: 0; padding: 0; }",
    ".app { position: relative; width: 100%; height: 100%; display: flex; flex-direction: column; overflow: hidden; background: #fff; color: var(--ink);",
    "  font-family: 'Pretendard', 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif; }",
    ".player { flex: 0 0 64px; display: flex; align-items: center; gap: 20px; padding: 0 32px; background: var(--bar); }",
    ".player button { width: 104px; height: 40px; border: 0; border-radius: 6px; background: var(--navy); color: #fff; font: 600 18px/1 inherit; font-family: inherit; cursor: pointer; }",
    ".track { flex: 1; height: 8px; border-radius: 4px; background: var(--line); cursor: pointer; position: relative; }",
    ".fill { position: absolute; left: 0; top: 0; bottom: 0; width: 0; border-radius: 4px; background: var(--navy); }",
    ".time { font: 600 18px/1 inherit; font-family: inherit; color: var(--navy); font-variant-numeric: tabular-nums; min-width: 120px; text-align: right; }",
    ".panels { flex: 1; display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); min-height: 0; }",
    ".panel { display: flex; flex-direction: column; min-height: 0; padding: 18px 32px 16px; }",
    ".panel + .panel { border-left: 1px solid var(--line); }",
    ".head { flex: 0 0 auto; display: flex; align-items: baseline; justify-content: space-between; padding-bottom: 10px; margin-bottom: 14px; border-bottom: 1px solid var(--line); }",
    ".head h2 { font-size: 26px; font-weight: 700; color: var(--navy); }",
    ".count { font-size: 20px; font-weight: 600; color: var(--navy); }",
    ".count b { display: inline-block; min-width: 1.4em; text-align: right; font-size: 30px; font-weight: 700; color: var(--leak); font-variant-numeric: tabular-nums; }",
    ".count b.zero { color: var(--navy); }",
    ".text { --gap: 0.6em; flex: 1; min-height: 0; overflow: hidden; font-size: 40px; line-height: 1.5; word-break: keep-all; overflow-wrap: anywhere; }",
    ".utt { min-height: 1.5em; margin-bottom: var(--gap); }",
    ".spk { display: inline-block; width: 6.6em; font-size: 0.5em; font-weight: 600; color: var(--tag); vertical-align: 0.35em; letter-spacing: 0.02em; text-indent: 0; }",
    ".utt.has-spk { padding-left: 3.3em; text-indent: -3.3em; }",
    ".m { background: var(--navy); color: transparent; padding-right: 1px; margin-right: -1px; }",
    ".glue { white-space: nowrap; }",
    ".text.loose .glue { white-space: normal; }",
    ".leak { color: var(--leak); font-weight: 700; }",
    ".tag { display: inline-block; margin: 0 0.4em; padding: 0 0.5em; border: 1px solid var(--tag); border-radius: 0.55em; font-size: 0.5em; line-height: 1.45; font-weight: 600; color: var(--navy); vertical-align: 0.3em; text-indent: 0; white-space: nowrap; }",
    ".note { position: absolute; right: 12px; bottom: 6px; font-size: 12px; color: var(--tag); }"
  ].join("\n");

  var MARKUP =
    '<div class="app">' +
    '<div class="player"><button class="play" type="button">Play</button>' +
    '<div class="track"><div class="fill"></div></div><div class="time">0:00 / 0:00</div></div>' +
    '<div class="panels">' +
    '<section class="panel" data-side="baseline"><div class="head"><h2>Baseline rule</h2><div class="count">Still readable <b class="zero">0</b></div></div><div class="text"></div></section>' +
    '<section class="panel" data-side="filter"><div class="head"><h2>Our filter</h2><div class="count">Still readable <b class="zero">0</b></div></div><div class="text"></div></section>' +
    '</div><div class="note"></div></div>';

  function mount(host, data, opts) {
    opts = opts || {};
    var root = host.shadowRoot || host.attachShadow({ mode: "open" });
    root.innerHTML = "<style>" + CSS + "</style>" + MARKUP;
    var $ = function (sel) { return root.querySelector(sel); };
    var onState = opts.onState || function () {}, onAudio = opts.onAudio || function () {};

    var CHAR_SEC = data.charSeconds || 0.11;     // used only when an utterance has no audio length
    var utts = data.utterances.map(function (u) {
      var dur = u.duration || Math.max(1, u.text.length * CHAR_SEC);
      return Object.assign({}, u, { dur: dur });
    });
    var starts = [], total = 0;
    utts.forEach(function (u) { starts.push(total); total += u.dur; });

    var sides = ["baseline", "filter"];
    var panels = {};
    sides.forEach(function (side) {
      var el = $('.panel[data-side="' + side + '"]');
      panels[side] = { text: el.querySelector(".text"), count: el.querySelector(".count b"), lines: [] };
    });

    // Build each line as spans of characters; reveal by toggling visibility.
    // Leak = gold PII span that the side left readable (precomputed in the data file).
    utts.forEach(function (u) {
      sides.forEach(function (side) {
        var p = panels[side], res = u[side] || { masks: [], leaks: [] };
        var line = document.createElement("div");
        line.className = "utt";
        if (u.speaker) {
          line.classList.add("has-spk");
          var sp = document.createElement("span"); sp.className = "spk"; sp.textContent = u.speaker;
          sp.style.visibility = "hidden"; line.appendChild(sp); line.spk = sp;
        }
        var maskAt = {}, maskEnd = {}, leakAt = {}, leakEnd = {};
        (res.masks || []).forEach(function (m) { for (var k = m.s; k < m.e; k++) maskAt[k] = m; maskEnd[m.e - 1] = m; });
        (res.leaks || []).forEach(function (l) { for (var k = l.s; k < l.e; k++) leakAt[k] = l; leakEnd[l.e - 1] = l; });
        var chars = [], glue = null;
        for (var k = 0; k < u.text.length; k++) {
          var c = document.createElement("span");
          c.textContent = u.text[k];
          if (maskAt[k]) c.className = "m"; else if (leakAt[k]) c.className = "leak";
          c.style.visibility = "hidden";
          // A masked span and its tag sit in one unbreakable group, so the bar and its tag stay on one line.
          if (maskAt[k] && (!glue || maskAt[k - 1] !== maskAt[k])) {
            glue = document.createElement("span"); glue.className = "glue"; line.appendChild(glue);
          }
          (maskAt[k] ? glue : line).appendChild(c);
          var item = { el: c, leakDone: !!leakEnd[k] && !maskAt[k] };
          if (maskEnd[k] && maskEnd[k].tag) {
            var t = document.createElement("span"); t.className = "tag"; t.textContent = maskEnd[k].tag;
            t.style.visibility = "hidden"; item.tag = t; glue.appendChild(t);
          }
          if (!maskAt[k]) glue = null;
          chars.push(item);
        }
        p.text.appendChild(line);
        p.lines.push({ line: line, chars: chars });
      });
    });

    // Fill the panels: largest text size (42 -> 36 px) and line gap that keep the full transcript on screen in both panels.
    // Layout does not depend on visibility, so hidden characters still take their final space.
    // Needs the player to be displayed; call layout() again when a hidden player is shown.
    function layout() {
      var texts = sides.map(function (side) { return panels[side].text; });
      if (!texts[0].clientHeight) return false;
      function apply(size, gap) { texts.forEach(function (t) { t.style.fontSize = size + "px"; t.style.setProperty("--gap", gap + "em"); }); }
      function fits() { return texts.every(function (t) { return t.scrollHeight <= t.clientHeight && t.scrollWidth <= t.clientWidth; }); }
      texts.forEach(function (t) { t.classList.remove("loose"); });
      for (var pass = 0; pass < 2; pass++) {
        // Second pass: a bar too long for one line may break.
        if (pass) texts.forEach(function (t) { t.classList.add("loose"); });
        for (var size = 42; size >= 36; size--) {
          for (var gap = 0.9; gap >= 0.05; gap -= 0.1) { apply(size, gap); if (fits()) return true; }
        }
      }
      apply(36, 0);
      return true;
    }

    function render(t) {
      sides.forEach(function (side) {
        var p = panels[side], leaks = 0;
        p.lines.forEach(function (ln, i) {
          var u = utts[i], local = t - starts[i];
          if (ln.line.spk) ln.line.spk.style.visibility = local > 0 || (i === 0 && t > 0) ? "visible" : "hidden";
          var shown = local <= 0 ? 0 : local >= u.dur ? ln.chars.length : Math.floor(ln.chars.length * local / u.dur);
          ln.chars.forEach(function (c, k) {
            var on = k < shown;
            c.el.style.visibility = on ? "visible" : "hidden";
            if (c.tag) c.tag.style.visibility = on ? "visible" : "hidden";
            if (on && c.leakDone) leaks++;
          });
        });
        p.count.textContent = leaks;
        p.count.classList.toggle("zero", leaks === 0);
      });
      $(".fill").style.width = (100 * Math.min(t, total) / total) + "%";
      $(".time").textContent = fmt(Math.min(t, total)) + " / " + fmt(total);
    }
    function fmt(s) { s = Math.floor(s + 1e-6); return Math.floor(s / 60) + ":" + ("0" + (s % 60)).slice(-2); }

    // Clock: audio.currentTime while an utterance with audio plays, wall clock otherwise.
    var base = opts.audioBase || "";
    var audios = utts.map(function (u) { if (!u.audio) return null; var a = new Audio(base + u.audio); a.preload = "auto"; return a; });
    var playing = false, state = "ready", pos = 0, cur = -1, wallStart = 0, raf = 0;
    var btn = $(".play");
    function setState(s) { state = s; onState(s); }

    function indexAt(t) { for (var i = utts.length - 1; i >= 0; i--) if (t >= starts[i]) return i; return 0; }
    function stopAudio() { audios.forEach(function (a) { if (a) a.pause(); }); }
    function enter(i, offset) {
      cur = i; stopAudio();
      wallStart = performance.now() / 1000 - (starts[i] + offset);
      var a = audios[i];
      if (a) {
        try { a.currentTime = offset; } catch (e) {}
        a.play().then(function () { onAudio(i + 1, "playing"); }, function (e) { onAudio(i + 1, "blocked: " + e.name); });
      }
    }
    function tick() {
      if (!playing) return;
      var a = audios[cur];
      if (a && !a.paused && !a.ended) pos = starts[cur] + Math.min(a.currentTime, utts[cur].dur);
      else pos = performance.now() / 1000 - wallStart;
      if (cur < utts.length - 1 && pos >= starts[cur + 1]) enter(cur + 1, 0);
      if (pos >= total) { pos = total; render(pos); stop(); btn.textContent = "Replay"; setState("ended"); return; }
      render(pos);
      raf = requestAnimationFrame(tick);
    }
    function stop() { playing = false; cancelAnimationFrame(raf); stopAudio(); }
    function play() {
      if (playing) return;
      if (pos >= total) pos = 0;
      playing = true; btn.textContent = "Pause"; setState("playing");
      var i = indexAt(pos); enter(i, pos - starts[i]);
      raf = requestAnimationFrame(tick);
    }
    function pause() { if (!playing) return; stop(); btn.textContent = "Play"; setState("paused"); }
    function toggle() { playing ? pause() : play(); }
    function reset() { stop(); pos = 0; btn.textContent = "Play"; render(0); setState("ready"); }
    function replay() { stop(); pos = 0; play(); }
    function seekEnd() { stop(); pos = total; btn.textContent = "Replay"; render(total); setState("ended"); }
    btn.addEventListener("click", function () { toggle(); btn.blur(); });
    $(".track").addEventListener("click", function (ev) {
      var r = this.getBoundingClientRect();
      pos = total * Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width));
      if (playing) { var i = indexAt(pos); enter(i, pos - starts[i]); }
      render(pos);
    });

    layout();
    render(0);
    return { play: play, pause: pause, toggle: toggle, replay: replay, reset: reset, seekEnd: seekEnd, layout: layout,
             state: function () { return state; }, total: total, durations: utts.map(function (u) { return u.dur; }), source: data.source };
  }

  window.DemoPlayer = { mount: mount };
})();
