"use strict";
const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const { clips, stages, development, reuse } = window.REPORT;
const art = (name) => '<svg aria-hidden="true"><use href="#' + name + '"/></svg>';
const mainClips = ["arch", "i11", "winch", "rain", "turbine"];
const devClips = ["stairs", "robot"];
const scenes = {
  arch: ["Courtyard", "Both clips pass under the arch and reveal the olive tree."],
  i11: ["Paint roller", "The blue stripe is clearer in the optimized clip."],
  rain: ["Raindrops", "The prompt asks for two raindrops to merge. The baseline shows only one."],
  turbine: ["Wind turbines", "The blades on the right split and leave ghost images."],
  winch: ["Winch", "Both clips show yellow rope winding around a metal drum."],
  robot: [
    "Gripper",
    "The faster model invents a second red object. The gripper lifts it while the target cube stays on the table.",
  ],
  stairs: [
    "Staircase",
    "I preferred the baseline in 23 of 24 pairs. Here the wall changes abruptly halfway through the shot.",
  ],
};
const trials = {
  stairs: {
    label: "Local attention",
    sample: "3.155× across 24 pairs",
    cue: "Watch the wall and stairs on the right at <b>2.5 s</b>.",
  },
  robot: {
    label: "12 steps",
    sample: "4.22× on this input",
    cue: "The prompt asks the gripper to lift the red cube on the left. Watch which object leaves the table in the <b>12-step video</b>.",
  },
};
const verdicts = {
  Tie: ["Tie", "equal"],
  Better: ["Optimized better", "up"],
  Worse: ["Optimized worse", "warning"],
};
function makeViewer(parent, keys, dev) {
  parent.innerHTML = `
  <div class="film">
    <video playsinline muted loop preload="none" aria-label="Synchronized comparison"></video>
    <div class="side left"><i></i><b>Baseline<small> · 35 steps</small></b><span></span></div>
    <div class="side right"><i></i><b></b> <span></span></div>
    <div class="controls">
      <button class="toggle" aria-label="Play">${art("play")}</button>
      <span class="clock">0.0 / 5 s</span>
      <input type="range" min="0" max="4.999" step="0.001" value="0" aria-label="Video position in seconds">
      <button class="rate" title="Change playback speed" aria-label="Change playback speed">1×</button>
      <button class="expand" title="Full screen" aria-label="Toggle full screen">${art("full")}</button>
    </div>
    <a class="error" hidden>Open MP4</a>
  </div>
  <div class="choices" role="group" aria-label="Choose a comparison">
    ${keys.map((k) => `<button type="button" data-clip="${k}"><img alt="" width="42" height="27" src="media/${k}-thumb.jpg">${scenes[k][0]}</button>`).join("")}
  </div>
  <div class="caption" aria-live="polite"><div class="assessment"><b></b><span></span></div>
    <details class="prompt"><summary>Same prompt &amp; noise</summary><div></div></details>
  </div>`;
  const find = (s) => $(s, parent);
  if (!dev) {
    const caption = find(".caption");
    parent.prepend(caption);
    find(".assessment").innerHTML = `
      <b class="verdict"></b>
      <div class="observation"><strong></strong><span></span></div>`;
    caption.setAttribute("aria-label", "Blind rating for this pair");
  }
  const v = find("video"),
    range = find("input"),
    film = find(".film"),
    toggle = find(".toggle");
  let speed = 1,
    wanted = !dev && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  let showing = false,
    dragged = false;
  const play = () => {
    if (v.paused && wanted && showing && !document.hidden) v.play().catch(() => {});
  };
  const update = () => {
    const t = v.currentTime || 0;
    range.value = t;
    range.style.setProperty("--pct", Math.min(100, t * 20) + "%");
    find(".clock").textContent = t.toFixed(1) + " / 5 s";
  };
  const renderPlay = () => {
    toggle.innerHTML = art(v.paused ? "play" : "pause");
    toggle.setAttribute("aria-label", v.paused ? "Play" : "Pause");
    film.classList.toggle("paused", v.paused);
  };
  const choose = (k, user = false) => {
    const c = clips[k];
    if (dev) $("#trade-intro").innerHTML = trials[k].cue;
    for (const b of $$(".choices button", parent)) b.setAttribute("aria-pressed", b.dataset.clip === k);
    v.pause();
    find(".prompt").open = false;
    find(".error").hidden = true;
    v.poster = "media/" + k + ".jpg";
    v.src = "media/" + k + ".mp4";
    v.setAttribute(
      "aria-label",
      scenes[k][0] + ". Baseline on the left, candidate on the right. " + scenes[k][1],
    );
    v.muted = true;
    v.load();
    v.defaultPlaybackRate = v.playbackRate = speed;
    find(".left span").textContent = c.seconds[0].toFixed(2) + " s";
    find(".right b").innerHTML = dev ? trials[k].label : "Optimized<small> · 24 steps</small>";
    find(".right span").textContent = c.seconds[1].toFixed(2) + " s";
    if (dev) {
      find(".assessment b").textContent = trials[k].sample;
      find(".assessment b").className = "Worse";
    } else {
      const [label, icon] = verdicts[c.verdict];
      const badge = find(".verdict");
      badge.className = "verdict " + c.verdict;
      badge.innerHTML = art(icon) + label;
      film.dataset.verdict = label;
      film.dataset.rating = c.verdict;
      find(".observation strong").textContent = scenes[k][0];
      v.setAttribute(
        "aria-label",
        scenes[k][0] + ". " + label + ". Baseline on the left, optimized on the right. " + scenes[k][1],
      );
    }
    find(".assessment span").textContent = scenes[k][1];
    find(".prompt div").innerHTML = "<p></p><b></b><code></code><a download>Download paired MP4 ↓</a>";
    find(".prompt p").textContent = c.prompt;
    find(".prompt b").textContent = c.id + "  ·  Seed " + c.seed + "  ·  Same initial noise";
    find(".prompt code").textContent = "Noise SHA-256  " + c.noise;
    find(".prompt a").href = v.src;
    if (user) wanted = true;
    renderPlay();
    update();
    play();
  };
  v.addEventListener("error", () => {
    if (!v.error) return;
    find(".error").hidden = false;
    find(".error").href = v.src;
  });
  for (const b of $$(".choices button", parent)) {
    b.onclick = () => {
      choose(b.dataset.clip, true);
      // Keep the verdict in view when switching examples in a short browser window.
      if (!dev && parent.getBoundingClientRect().top < $("header").getBoundingClientRect().bottom) {
        parent.scrollIntoView({ block: "start" });
      }
    };
  }
  v.addEventListener("timeupdate", update);
  for (const e of ["pause", "play", "loadedmetadata"]) v.addEventListener(e, renderPlay);
  toggle.onclick = v.onclick = () => {
    wanted = v.paused;
    if (wanted) play();
    else v.pause();
  };
  range.onpointerdown = () => {
    dragged = !v.paused;
    v.pause();
  };
  range.oninput = () => {
    if (!v.readyState) {
      v.addEventListener(
        "loadedmetadata",
        () => {
          v.currentTime = Number(range.value);
        },
        { once: true },
      );
      v.load();
    } else v.currentTime = Number(range.value);
  };
  range.onchange =
    range.onpointerup =
    range.onpointercancel =
      () => {
        if (dragged) play();
        dragged = false;
      };
  find(".rate").onclick = (e) => {
    speed = speed === 1 ? 0.5 : speed === 0.5 ? 0.25 : 1;
    v.defaultPlaybackRate = v.playbackRate = speed;
    e.currentTarget.textContent = speed + "×";
  };
  find(".expand").onclick = async () => {
    if (document.fullscreenElement) await document.exitFullscreen();
    else if (film.requestFullscreen) {
      try {
        await film.requestFullscreen();
      } catch {
        film.classList.toggle("large");
      }
    } else if (v.webkitEnterFullscreen) v.webkitEnterFullscreen();
    else film.classList.toggle("large");
  };
  document.addEventListener("click", (e) => {
    if (!find(".prompt").contains(e.target)) find(".prompt").open = false;
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      find(".prompt").open = false;
      film.classList.remove("large");
    }
  });
  choose(keys[0]);
  if (!dev)
    window.addEventListener("pageshow", (event) => {
      if (event.persisted && !location.hash && scrollY < 5) choose(keys[0]);
    });
  new IntersectionObserver(
    ([entry]) => {
      showing = entry.isIntersecting && entry.intersectionRatio > 0.12;
      if (showing) play();
      else v.pause();
    },
    { threshold: [0, 0.13, 0.5] },
  ).observe(film);
  document.addEventListener("visibilitychange", () => (document.hidden ? v.pause() : play()));
  return choose;
}
const showMain = makeViewer($("#main-viewer"), mainClips, false);
makeViewer($("#dev-viewer"), devClips, true);
for (const b of $$("[data-show]"))
  b.onclick = () => {
    showMain(b.dataset.show, true);
    $("#main-viewer").scrollIntoView({ block: "start" });
    $(`[data-clip="${b.dataset.show}"]`).focus({ preventScroll: true });
  };
const tags = ["B35", "AK35fa", "Full24E2"];
const labels = ["BF16 baseline · 35 steps", "Optimized · 35 steps", "Optimized · 24 steps"];
const boosts = ["1.00×", "1.62×", "3.01×"];
const scale = stages.e2e_s.B35[0];
const width = (x) => 'style="width:' + (x / scale) * 100 + '%"';
$("#bars").innerHTML = tags
  .map((t, i) => {
    const total = stages.e2e_s[t][0],
      den = stages.denoise_s[t][0],
      dec = stages.decode_s[t][0];
    return `<div class="bar-line"><div class="bar-caption"><b>${labels[i]}</b><span>${total.toFixed(2)} s &nbsp; <strong>${boosts[i]}</strong></span></div>
  <div class="bar"><span class="lime" ${width(den)}>${den.toFixed(3)}</span><span class="sky" ${width(dec)} title="Decode ${dec.toFixed(3)} s"></span><span class="stone" ${width(total - den - dec)} title="Other ${(total - den - dec).toFixed(3)} s"></span></div></div>`;
  })
  .join("");
const names = {
  text_s: "Input and text",
  latent_s: "Latent setup",
  denoise_s: "Denoising",
  decode_s: "VAE decode",
  post_s: "Post-processing",
  export_s: "MP4 export",
  other_s: "Remainder",
  e2e_s: "End to end",
};
const fmt = (x) => x.toFixed(x < 0.001 ? 6 : 4);
$("#breakdown tbody").innerHTML = Object.entries(names)
  .map(
    ([k, n]) =>
      "<tr><th>" +
      n +
      "</th>" +
      tags.map((t) => "<td>" + stages[k][t].map(fmt).join(" ± ") + "</td>").join("") +
      "</tr>",
  )
  .join("");
const recipes = [
  "BF16 baseline",
  "35 steps · compiled FP8, FlashAttention-3, text cache and faster video output",
  "35 steps · switch to SageAttention",
  "24 steps · SageAttention",
  "BF16 baseline, repeated",
  "24 steps · SageAttention with residual reuse",
];
// Keep the repeated development baseline in its own batch.
const devRuns = development.slice(0, recipes.length).map(([tag, seconds, speedup], i) => ({
  batch: i < 4 ? "I" : "II", tag, seconds, speedup, label: recipes[i],
}));
$("#devtable").innerHTML = devRuns
  .map(
    ({batch, label, seconds, speedup}) =>
      `<tr><td>${batch}</td><th>${label}</th><td>${seconds.toFixed(2)} s</td><td>${speedup.toFixed(3)}×</td></tr>`,
  )
  .join("");
// Use Fig. 1 for the three final configurations and the measured development runs for the two intermediate ones.
for (const item of $$("#path-steps li")) {
  const { recipe: tag, batch } = item.dataset;
  const seconds = batch === "final"
    ? stages.e2e_s[tag][0]
    : devRuns.find(run => run.batch === batch && run.tag === tag).seconds;
  $("strong", item).textContent = seconds.toFixed(2) + " s";
}
const grid = $("#matrix");
for (let i = 0; i < 24; i++) {
  const b = document.createElement("button");
  const partial = reuse.includes(i),
    high = i < 3 || i > 20;
  const mode = high ? "W8A16" : "W8A8";
  b.innerHTML =
    Array.from(
      { length: 36 },
      (_, j) => '<i class="' + (partial && j >= 2 && j < 34 ? "pale" : high ? "sky" : "lime") + '"></i>',
    ).join("") +
    "<span>" +
    (i === 0 || i === 6 || (i + 1) % 4 === 0 ? i + 1 : "") +
    "</span>";
  const description = `Step ${i + 1} · ${mode} · ${partial ? "4 layers run, 32 reused" : "36 layers run"} per branch`;
  b.setAttribute("aria-label", description);
  const inspect = () => {
    for (const n of grid.children) n.setAttribute("aria-pressed", n === b);
    $("#step-info").textContent = description;
    $(".grid-note").textContent = partial
      ? `After layer 2, each branch adds the update saved at step ${i} and resumes at layer 35.`
      : reuse.includes(i + 1)
        ? `Each branch saves the change made by layers 3–34 for step ${i + 2}.`
        : high
          ? "The first and last three steps use BF16 activations and weights dequantized once from FP8."
          : "All 36 layers run with FP8 weights and activations in the video projections.";
  };
  b.onclick = b.onfocus = inspect;
  b.onpointerenter = (e) => {
    if (e.pointerType === "mouse") inspect();
  };
  b.onkeydown = (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      grid.children[(i + (e.key === "ArrowLeft" ? 23 : 1)) % 24].focus();
    }
  };
  grid.append(b);
}
for (const link of $$("[data-step]")) {
  link.onclick = () => grid.children[Number(link.dataset.step) - 1].click();
}
grid.children[7].click();
$("#votes").innerHTML = tags
  .slice(1)
  .reverse()
  .map((t, i) => {
    const count = ["Better", "Tie", "Worse", "Unsure"].map((k) => window.REPORT.votes[t][k]);
    const colors = ["lime", "sky", "coral", "stone"];
    const outcomes = ["better", "tied", "worse", "inconclusive"];
    const labels = count
      .map((n, j) => `<span><i class="${colors[j]}"></i>${n} ${outcomes[j]}</span>`)
      .join("");
    const marks = count.map((n, j) => `<i class="${colors[j]}"></i>`.repeat(n)).join("");
    return `<div class="vote-row"><b>Optimized · ${i ? 35 : 24} steps</b>
      <div class="legend votes">${labels}</div>
      <div class="vote-marks" aria-hidden="true">${marks}</div></div>`;
  })
  .join("");
const links = $$("nav a"),
  targets = links.map((l) => $(l.hash));
function active() {
  let i = targets.reduce(
    (cur, x, j) => (x.getBoundingClientRect().top < innerHeight * 0.32 ? j : cur),
    0,
  );
  if (scrollY + innerHeight >= document.documentElement.scrollHeight - 3) i = links.length - 1;
  links.forEach((a, j) =>
    j === i ? a.setAttribute("aria-current", "location") : a.removeAttribute("aria-current"),
  );
}
window.addEventListener("scroll", active, { passive: true });
active();
