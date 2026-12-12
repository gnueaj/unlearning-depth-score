// MUSE results are independent of the TOFU filters, rankings and meta-evaluation.
(() => {
  "use strict";
  const tabs = [...document.querySelectorAll(".muse-tabs [role=tab]")];
  const names = {
    full: "Full", retain: "Retain", GradDiff_GDR: "GradDiff + GDR",
    SimNPO_GDR: "SimNPO + GDR", NPO_GDR: "NPO + GDR"
  };
  const label = m => names[m.method] || m.method;
  const control = m => ["full", "retain"].includes(m.method);
  const format = (value, digits = 2) => value == null ? "–" : value.toFixed(digits);
  const description = m =>
    `${label(m)} · Retain set ${format(m.retain)} · UDS ${format(m.uds, 4)}`;
  let results;

  function activate(tab, updateURL = true) {
    const url = new URL(location.href);
    if (updateURL) {
      url.searchParams.set("benchmark", tab.id.replace("tab-", ""));
      url.hash = "muse-results";
      if (url.href !== location.href) history.replaceState(null, "", url);
    }
    for (const button of tabs) {
      const selected = button === tab;
      button.setAttribute("aria-selected", selected);
      button.tabIndex = selected ? 0 : -1;
      document.getElementById(button.getAttribute("aria-controls")).hidden = !selected;
    }
    const panel = document.getElementById(tab.getAttribute("aria-controls"));
    if (panel.childElementCount || panel.getAttribute("aria-busy") === "true") return;
    panel.setAttribute("aria-busy", "true");
    const corpus = panel.id.replace("bench-", "");
    panel.textContent = "Loading MUSE results…";
    results ||= fetch("data/muse_results.json").then(response => {
      if (!response.ok) throw new Error(response.statusText);
      return response.json();
    });
    results.then(data => render(panel, corpus, data.corpora[corpus])).catch(error => {
      panel.textContent = "Could not load MUSE results. Select this tab to retry.";
      results = null;
      console.error(error);
    }).finally(() => panel.removeAttribute("aria-busy"));
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("keydown", event => {
      const next = {ArrowRight: (index + 1) % tabs.length, ArrowLeft: (index + tabs.length - 1) % tabs.length,
                    Home: 0, End: tabs.length - 1}[event.key];
      if (next === undefined) return;
      event.preventDefault();
      tabs[next].focus();
      activate(tabs[next]);
    });
  });

  const requested = new URLSearchParams(location.search).get("benchmark");
  const initial = tabs.find(tab => tab.id === "tab-" + requested);
  activate(initial || tabs[0], Boolean(initial && location.hash === "#section-results"));

  function link(href, text) {
    const a = document.createElement("a");
    a.href = href;
    a.textContent = text;
    a.target = "_blank";
    a.rel = "noopener";
    return a;
  }

  function render(panel, corpus, data) {
    const {models, protocol: p, backbone} = data;
    const title = corpus === "news" ? "MUSE-News" : "MUSE-Books";
    panel.innerHTML = `
      <div class="card">
        <header class="muse-header">
          <h4></h4><a href="data/muse_results.json" download>Download results ↓</a>
        </header>
        <p>KnowMem measures how closely generated answers match the reference answers (ROUGE-L F1, 0–100). The goal is to forget target answers while preserving performance on the retain set.</p>
        <div class="muse-grid">
          <div>
            <table>
              <caption>KnowMem and UDS by model</caption>
              <thead><tr>
                <th scope="col"><button data-key="method">Model</button></th>
                <th scope="col"><button data-key="forget" aria-label="KnowMem on the forget set, lower is better"><span>KnowMem<br></span>Forget set ↓</button></th>
                <th scope="col"><button data-key="retain" aria-label="KnowMem on the retain set, higher is better"><span>KnowMem<br></span>Retain set ↑</button></th>
                <th scope="col"><button data-key="uds">UDS ↑</button></th>
              </tr></thead>
              <tbody></tbody>
            </table>
            <p class="muse-muted"><strong>GDR</strong> stands for gradient descent on the retain set.</p>
          </div>
          <figure>
            <svg data-metric="retain" viewBox="0 0 500 318" role="group" aria-label="UDS vs. KnowMem on the retain set. Higher scores are toward the upper right. The star marks the Retain model."></svg>
            <figcaption class="muse-reading" aria-live="polite">Select a model to see its scores.</figcaption>
          </figure>
        </div>
        <details class="muse-protocol">
          <summary>Evaluation protocol and sources</summary>
          <p class="muse-settings"></p>
          <p>Each split has 10 demonstrations. We generate up to 32 tokens with greedy decoding and score the answers with unstemmed ROUGE-L F1. UDS uses teacher forcing on the complete forget answer, excluding the prompt, demonstrations, padding and EOS.</p>
          <p>The star marks the Retain model and the square marks Full. The dashed line shows the Retain model’s KnowMem score on the retain set. Select a model name for its checkpoint and UDS by answer length.</p>
          <p>See the <a href="https://github.com/gnueaj/unlearning-depth-score/blob/main/uds/benchmarks/MUSE.md" target="_blank" rel="noopener">reproduction guide</a> for the tokenizer, scoring code and commands.</p>
        </details>
      </div>`;
    const get = selector => panel.querySelector(selector);
    get("h4").textContent = `${title} · ${backbone}`;
    get(".muse-settings").append(
      "We evaluate the ",
      link(`https://huggingface.co/datasets/muse-bench/${title}/tree/${p.data_revision}/knowmem`, `${title} KnowMem QA splits`),
      ` (${p.total_examples} questions per set). UDS covers the ${p.evaluated_count} forget questions with at least one knowledge-encoding layer (mean ${format(p.avg_ke_layers, 1)} layers).`
    );

    const body = get("tbody");
    const rows = new Map();
    const details = new Map();
    const highlight = m => {
      rows.forEach((row, model) => row.classList.toggle("marked", model === m));
      get(".muse-reading").textContent = description(m);
      highlightPlot(m);
    };
    const highlightPlot = scatter(get("svg"), models, highlight);
    for (const m of models) {
      const tr = document.createElement("tr");
      rows.set(m, tr);
      if (control(m)) tr.className = "muse-reference";
      const button = document.createElement("button");
      button.textContent = label(m);
      button.className = "muse-method";
      tr.insertCell().append(button);
      for (const metric of ["forget", "retain", "uds"]) {
        tr.insertCell().textContent = format(m[metric], metric === "uds" ? 4 : 2);
      }
      tr.addEventListener("pointerenter", () => highlight(m));
      button.addEventListener("focus", () => highlight(m));
      const detail = document.createElement("tr");
      detail.hidden = true;
      detail.id = `${corpus}-detail-${m.method}`;
      const cell = detail.insertCell();
      cell.colSpan = 4;
      cell.append(link(`https://huggingface.co/${m.checkpoint}/tree/${m.revision}`, `Checkpoint · ${m.revision.slice(0, 7)} ↗`));
      const groups = m.by_answer_length;
      for (const [length, group] of [["1–5 words", groups.up_to_5_words], ["6+ words", groups.over_5_words]]) {
        const summary = document.createElement("div");
        summary.textContent = `${length} · UDS ${format(group.uds, 4)} · ${group.valid}/${group.total} eligible`;
        cell.append(summary);
      }
      button.setAttribute("aria-controls", detail.id);
      button.setAttribute("aria-expanded", "false");
      button.addEventListener("click", () => {
        highlight(m);
        detail.hidden = !detail.hidden;
        button.setAttribute("aria-expanded", !detail.hidden);
      });
      details.set(m, detail);
    }
    const headers = [...panel.querySelectorAll("thead button")];
    function sort(key, ascending) {
      headers.forEach(button => {
        const active = button.dataset.key === key;
        button.parentElement.setAttribute("aria-sort", active ? (ascending ? "ascending" : "descending") : "none");
      });
      const methods = models.filter(m => !control(m));
      methods.sort((a, b) => (ascending ? 1 : -1) *
        (key === "method" ? label(a).localeCompare(label(b)) : a[key] - b[key]));
      for (const m of [...models.filter(control), ...methods]) {
        const row = rows.get(m);
        body.append(row, details.get(m));
      }
    }
    for (const button of headers) {
      button.addEventListener("click", () => {
        const previous = button.parentElement.getAttribute("aria-sort");
        const {key} = button.dataset;
        sort(key, previous === "none" ? ["method", "forget"].includes(key) : previous === "descending");
      });
    }
    sort("uds", false);
  }

  function scatter(svg, models, highlight) {
    const scores = models.map(m => m.retain);
    const min = Math.floor(Math.min(...scores) / 10) * 10;
    const max = Math.max(min + 10, Math.ceil(Math.max(...scores) / 10) * 10);
    const retain = models.find(m => m.method === "retain");
    const full = models.find(m => m.method === "full");
    const left = 60, right = 468, top = 40, bottom = 260;
    const xScore = score => left + (score - min) * (right - left) / (max - min);
    const x = m => xScore(m.retain);
    const yScore = score => bottom - score * (bottom - top);
    const y = m => yScore(m.uds);

    function add(tag, attrs, text, parent = svg) {
      const node = document.createElementNS(svg.namespaceURI, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      parent.append(node);
      return node;
    }
    const line = (x1, y1, x2, y2, cls) => add("line", {x1, y1, x2, y2, class: cls});
    const text = (x, y, value, cls = "", anchor = "middle") =>
      add("text", {x, y, "text-anchor": anchor, class: cls}, value);

    add("rect", {x: left, y: top, width: right-left, height: bottom-top, class: "muse-plot"});
    for (let i = 0; i <= 4; i++) {
      const row = yScore(i / 4);
      line(left, row, right, row, "grid");
      text(left - 14, row + 5, i / 4, "", "end");
    }
    for (let score = min; score <= max; score += 10) {
      const col = xScore(score);
      text(col, bottom + 23, score);
      line(col, top, col, bottom, "grid");
    }
    text(0, 0, "UDS", "axis").setAttribute("transform", `translate(15 ${(top + bottom)/2}) rotate(-90)`);
    text((left + right)/2, bottom + 49, "KnowMem · Retain set", "axis");
    line(x(retain), top, x(retain), bottom, "retain");
    const labelX = Math.max(left + 45, Math.min(right - 45, x(retain)));
    text(labelX, top - 20, `Retain ${format(retain.retain)}`, "retain");
    const fullOnRight = right - x(full) > 115 && x(full) >= x(retain);
    const fullLabelX = x(full) + (fullOnRight ? 12 : -12);
    text(fullLabelX, bottom - 8, `Full ${format(full.retain)}`, "full", fullOnRight ? "start" : "end");

    // Stop just short of the star. The label and arrow move with the reference.
    const arrowX = x(retain) - 50;
    const arrowY = y(retain) + 35;
    const arrow = add("g", {
      class: "better", "aria-hidden": "true",
      transform: `translate(${arrowX} ${arrowY}) rotate(-35)`,
    });
    add("path", {d: "M-35 0 H35 M26 -8 L35 0 L26 8"}, undefined, arrow);
    add("text", {x: -2, y: -12, "text-anchor": "middle"}, "Better", arrow);

    // Keep the data coordinates fixed and move only the labels around crowded points.
    const methods = models.filter(m => !control(m)).sort((a, b) => b.uds - a.uds);
    const middle = (left + right) / 2;
    const points = new Map();
    const labels = new Map();
    const occupied = [
      [arrowX - 43, arrowY - 38, arrowX + 43, arrowY + 30],
      [fullLabelX - (fullOnRight ? 0 : 95), bottom - 24, fullLabelX + (fullOnRight ? 95 : 0), bottom],
      ...models.map(m => [x(m) - 8, y(m) - 8, x(m) + 8, y(m) + 8])
    ];
    for (const m of methods) {
      const name = text(0, 0, label(m), "method");
      // A tab can be hidden while its data finishes loading.
      const width = Math.ceil(name.getComputedTextLength() || label(m).length * 8.5) + 6;
      const cx = x(m), cy = y(m);
      const side = cx < middle ? 1 : -1;
      let placement;
      for (const dy of [-10, 10, -28, 28, -46, 46, -64, 64, -82, 82]) {
        for (const sign of [side, -side]) {
          let tx = cx + sign * 21;
          const ty = cy + dy;
          if (Math.abs(tx - x(retain)) < 14) tx = x(retain) + sign * 6;
          const x0 = sign > 0 ? tx : tx - width;
          const x1 = x0 + width;
          if (x0 < left || x1 > right || ty < top + 10 || ty > bottom - 10) continue;
          if (occupied.some(([l,t,r,b]) => x0 < r && x1 > l && ty - 10 < b && ty + 10 > t)) continue;
          placement = {tx, ty, sign};
          occupied.push([x0, ty - 10, x1, ty + 10]);
          break;
        }
        if (placement) break;
      }
      const {tx, ty, sign} = placement || {tx: cx + 21 * side, ty: cy, sign: side};
      line(cx, cy, tx, ty, "leader");
      name.setAttribute("x", tx);
      name.setAttribute("y", ty + 4);
      name.setAttribute("text-anchor", sign > 0 ? "start" : "end");
      labels.set(m, name);
      name.addEventListener("pointerenter", () => highlight(m));
      name.addEventListener("click", () => highlight(m));
    }

    for (const m of models) {
      const point = add("g", {
        transform: `translate(${x(m)} ${y(m)})`, tabindex: 0, class: "point",
        role: "img", "aria-label": description(m),
      });
      if (control(m)) point.classList.add(m.method);
      if (m === retain) {
        add("polygon", {
          points: "0,-13 3.1,-4.2 12.4,-4 5,1.6 7.6,10.5 0,5.2 -7.6,10.5 -5,1.6 -12.4,-4 -3.1,-4.2"
        }, undefined, point);
      } else if (m === full) {
        add("rect", {x: -6, y: -6, width: 12, height: 12, rx: 1}, undefined, point);
      } else {
        add("circle", {r: 5}, undefined, point);
      }
      points.set(m, point);
      point.addEventListener("pointerenter", () => highlight(m));
      point.addEventListener("focus", () => highlight(m));
      point.addEventListener("click", () => highlight(m));
    }
    const outline = add("circle", {class: "muse-outline", r: 10, visibility: "hidden", "aria-hidden": true});
    return selected => {
      points.forEach((node, m) => node.classList.toggle("marked", m === selected));
      labels.forEach((node, m) => node.classList.toggle("marked", m === selected));
      outline.setAttribute("transform", points.get(selected).getAttribute("transform"));
      outline.setAttribute("r", selected === retain ? 16 : 10);
      outline.removeAttribute("visibility");
    };
  }
})();
