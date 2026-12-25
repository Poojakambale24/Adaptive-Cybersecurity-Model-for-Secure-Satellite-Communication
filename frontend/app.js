"use strict";
const paths = {
  overview:'<rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="8" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/><rect x="13" y="13" width="8" height="8" rx="2"/>',
  replay:'<circle cx="12" cy="12" r="9"/><path d="m10 8 6 4-6 4z"/>',
  alerts:'<path d="M18 10a6 6 0 0 0-12 0c0 6-3 6-3 8h18c0-2-3-2-3-8M10 21h4"/>',
  models:'<rect x="9" y="2" width="6" height="6" rx="1"/><rect x="2" y="16" width="6" height="6" rx="1"/><rect x="16" y="16" width="6" height="6" rx="1"/><path d="M12 8v4H5v4m7-4h7v4"/>',
  clock:'<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 3"/>',
  satellite:'<path d="m9 9-4-4-3 3 4 4m6 6 4 4 3-3-4-4M8 16l8-8m-6 2 4 4m1-9 4-2 2 2-2 4M3 15l3 3m-1-6 4 4"/><circle cx="12" cy="12" r="3"/>',
  signal:'<path d="M2 13h4l3-8 4 15 3-10 3 3h3"/>',
  chart:'<path d="M3 3v18h18M7 16l4-5 4 3 6-8"/>',
  layers:'<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5m-18 5 9 5 9-5"/>',
  shield:'<path d="M12 2 3 6v6c0 5 4 8 9 10 5-2 9-5 9-10V6l-9-4Z"/><path d="m8 12 3 3 5-6"/>',
  cpu:'<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/>',
  arrow:'<path d="M3 12h17m-6-6 6 6-6 6"/>',
  pause:'<path d="M8 5v14m8-14v14"/>',
  play:'<path d="m8 5 11 7-11 7z"/>'
};
function icon(name, cls="") { return `<svg class="icon ${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name]||paths.chart}</svg>`; }
const tabs = [["overview","Overview","overview"],["replay","Telemetry Replay","replay"],["alerts","Alerts","alerts"],["models","Model Comparison","models"],["latency","Latency & Compute","clock"]];
const fmt = n => n.toLocaleString("en-US");
const pct = n => n.toFixed(2)+"%";
const source = text => `<p class="source">${text}</p>`;
const panel = (title, body, cls="", id="") => `<section class="panel ${cls}" ${id ? `id="${id}"` : ""}><h2 class="panel-title">${title}</h2>${body}</section>`;
const metric = (value,label) => `<div class="metric"><strong>${value}</strong><span>${label}</span></div>`;
const go = (page,label) => `<a class="text-link" href="#${page}">${label} ${icon("arrow")}</a>`;
function heading(kicker,title,description) {
  return `<div class="page-heading"><div><div class="eyebrow">${kicker}</div><h1>${title}</h1><p>${description}</p></div></div>`;
}
function missionPanel() {
  return `<section class="panel overview-mission" aria-labelledby="mission-title">
    <img class="mission-image" src="./assets/earth-network.webp" alt="Blue Earth surrounded by a satellite communication network">
    <div class="mission-overlay">
      <h2 id="mission-title">Protecting satellite telemetry</h2>
      <p>Reviews satellite telemetry for unusual patterns linked to data manipulation and replay attacks.</p>
      <div class="mission-tags" aria-label="Topics">
        <span>Telemetry channels</span><span>Manipulation</span><span>Replay</span>
      </div>
    </div>
  </section>`;
}
function decisionDiagram() {
  return `<svg class="decision-diagram" viewBox="0 0 430 270" role="img" aria-labelledby="decision-title decision-description">
    <title id="decision-title">Adaptive detection and security decision flow</title>
    <desc id="decision-description">Telemetry is scored by the selected detector and compared with its policy threshold. Flagged windows go to XGBoost for pattern classification or low-confidence review.</desc>
    <defs><marker id="flow-arrowhead" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3 0 6Z" fill="#7898ad"/></marker></defs>
    <g class="diagram-lines" marker-end="url(#flow-arrowhead)">
      <path d="M215 24V34"/><path d="M215 56V65"/><path d="M215 96V106"/>
      <path d="M262 123H300"/><path d="M215 140V150"/><path d="M215 171V181"/>
      <path d="M215 211V220H54V231"/><path d="M215 211V220H161V231"/>
      <path d="M215 211V220H269V231"/><path d="M215 211V220H376V231"/>
    </g>
    <g class="diagram-box">
      <rect x="165" y="3" width="100" height="21" rx="4"/>
      <rect x="148" y="34" width="134" height="22" rx="4"/>
      <rect x="153" y="65" width="124" height="31" rx="4"/>
      <path class="decision-diamond" d="M215 106L262 123 215 140 168 123Z"/>
      <rect x="300" y="109" width="105" height="29" rx="4"/>
      <rect class="diagram-alert" x="183" y="150" width="64" height="21" rx="4"/>
      <rect x="156" y="181" width="118" height="30" rx="4"/>
      <rect x="8" y="231" width="92" height="34" rx="4"/>
      <rect x="115" y="231" width="92" height="34" rx="4"/>
      <rect x="223" y="231" width="92" height="34" rx="4"/>
      <rect x="330" y="231" width="92" height="34" rx="4"/>
    </g>
    <g class="diagram-text" text-anchor="middle">
      <text x="215" y="17">Telemetry input</text>
      <text x="215" y="49">Detector scores</text>
      <text x="215" y="78">Policy-specific</text><text x="215" y="90">threshold</text>
      <text x="215" y="127">Anomaly?</text><text class="diagram-label" x="280" y="117">No</text>
      <text x="352" y="121">No alert</text><text x="352" y="133">(log &amp; store)</text>
      <text class="diagram-label" x="229" y="148">Yes</text><text x="215" y="165">Flagged</text>
      <text x="215" y="193">XGBoost classifier</text><text x="215" y="205">Confidence ≥ 0.95</text>
      <text x="54" y="245">Operational</text><text x="54" y="257">anomaly</text>
      <text x="161" y="245">Telemetry</text><text x="161" y="257">manipulation</text>
      <text x="269" y="245">Replay</text><text x="269" y="257">attack</text>
      <text x="376" y="245">Low confidence</text><text x="376" y="257">review</text>
    </g>
  </svg>`;
}

const D=window.SPACEORYN_DATA;
const names={IF_primary_budget_reference:"Isolation Forest",DTAAD_adaptive_primary:"DTAAD adaptive",PatchAD_fixed_primary:"PatchAD hybrid",Statistical_fixed_reference:"Statistical shift"};
const kindNames={manipulation:"Telemetry manipulation",replay:"Replay attack",operational:"Operational anomaly"};
const channels=["channel_14","channel_21","channel_29"];
const graphNames={
 fpr:"01_independent_fpr.png",window:"02_independent_window_metrics.png",events:"03_independent_event_recall.png",
 shift:"04_validation_vs_test_fpr.png",chron:"05_chronological_fpr.png",follow:"06_retrospective_fpr.png",
 followEvents:"07_retrospective_event_recall.png",delay:"08_latency_and_coverage.png",pre:"09_replay_pre_onset_alerts.png",
 stress:"10_validation_stress.png",classifier:"11_classifier_accuracy_coverage.png",integrated:"12_integrated_macro_f1.png",
 falseTyped:"13_false_typed_normal_alerts.png",rawCM:"14_classifier_confusion_rolling.png",
 cm:"15_integrated_confusion_original.png",cmFollow:"15_integrated_confusion_retrospective.png"
};
function graph(key,caption) {
 const file=graphNames[key];
 return `<figure class="evidence-figure"><a href="./assets/results/${file}" target="_blank" rel="noopener" aria-label="Open full graph"><img src="./assets/results/${file}" alt="${caption}" loading="lazy"></a><figcaption>${caption} · Phase 18A</figcaption></figure>`;
}
function workflowPanel() {
 return panel("Telemetry detection workflow",`
 <p class="overview-subtitle">End-to-end satellite security pipeline</p>
 <div class="overview-flow-list">${[["Dataset","ESA-AD · Mission 1"],["Model evaluation","IF, DTAAD, PatchAD & statistical shift"],["Results","Independent test and follow-up"]].map(([a,b],i)=>`<div class="flow-line"><span>${i+1}</span><div><b>${a}</b><small>${b}</small></div></div>`).join("")}</div>`,"overview-workflow");
}
function baselinePanel() {
 const m=D.detectors.find(x=>x.config_id.startsWith("IF_"));
 return panel("Isolation Forest · baseline",`
 <div class="metric-grid triple">${metric(pct(m.normal_fpr*100),"Test FPR")}${metric(pct(m.window_f1*100),"Window F1")}${metric(m.operational_detected+"/"+m.operational_events,"Operations")}</div>
 <p class="baseline-caption">Phase 16B · frozen rolling test policy</p>${go("models","Compare detectors")}`,"overview-baseline");
}
function datasetPanel() {
 const tiles=[["satellite","1","Mission selected"],["signal","3","Selected channels"],["layers","58,162","Manifest records"],["alerts","45","Unique official events"]];
 const parts=[["Normal candidates",55077,"#49d6e9"],["Operational windows",1285,"#e9b55b"],["Manipulation",900,"#f27983"],["Replay",900,"#a99ae8"]];
 return panel("Stage 1 — Dataset used: ESA-AD",`
 <div class="dataset-tiles">${tiles.map(([i,n,l])=>`<div class="dataset-tile">${icon(i)}<div><b>${n}</b><small>${l}</small></div></div>`).join("")}</div>
 <div class="dataset-breakdown"><div class="breakdown-title"><b>Integrated manifest breakdown</b><small>Mission 1 · channels 14, 21, 29</small></div>
 <div class="distribution" role="img" aria-label="Manifest category proportions">${parts.map(([,v,c])=>`<i style="width:${100*v/58162}%;background:${c}"></i>`).join("")}</div>
 <div class="legend-list">${parts.map(([n,v,c])=>`<div><span><i style="background:${c}"></i>${n}</span><b>${fmt(v)}</b></div>`).join("")}</div></div>
 <details class="overview-source"><summary>Dataset source & splits</summary><p>Phase 9D · train 20,099, validation 18,856, test 19,207. Manipulation and replay are simulated. Normal candidates are not certified clean. These counts describe the manifest, before rolling evaluation.</p></details>
 <details class="overview-source"><summary>View original attack examples</summary><div class="dataset-examples">
 ${[1,2,3,4].map(i=>`<a href="./assets/dataset/attack_example_${i}.png" target="_blank" rel="noopener"><img loading="lazy" src="./assets/dataset/attack_example_${i}.png" alt="Phase 9B controlled attack example ${i}">Example ${i} · Phase 9B</a>`).join("")}</div></details>`,"overview-dataset");
}
function architecturePanel() {
 const nodes=[["Input","ESA-AD"],["Preprocess","90 s · 20 steps"],["Data prep","Normal + events"],["Models","IF · DTAAD · PatchAD · statistical"],["Threshold","Policy-specific"],["XGBoost","Pattern / abstain"],["Evaluation","FPR · F1 · recall"]];
 const node=(i,r,c)=>`<div class="mini-node" style="grid-row:${r};grid-column:${c}"><b>${i+1}. ${nodes[i][0]}</b><small>${nodes[i][1]}</small></div>`;
 const ar=(r,c)=>`<span class="mini-arrow" style="grid-row:${r};grid-column:${c}">→</span>`;
 return panel("Stage 2 — Model architecture",`<div class="architecture-snake">
 ${node(0,1,1)}${ar(1,2)}${node(1,1,3)}${ar(1,4)}${node(2,1,5)}${ar(1,6)}${node(3,1,7)}
 <svg class="snake-return" viewBox="0 0 100 14" preserveAspectRatio="none" aria-hidden="true"><path d="M85 0V7H15V12" fill="none" stroke="#69869a" vector-effect="non-scaling-stroke"/><path d="M13 10L15 14L17 10" fill="#69869a"/></svg>
 <span class="mobile-arch-arrow" aria-hidden="true">↓</span>
 ${node(4,3,3)}${ar(3,4)}${node(5,3,5)}${ar(3,6)}${node(6,3,7)}</div>${go("models","View model comparison")}`,"overview-architecture");
}
function latencySummary(){
 const a=D.detectors.find(x=>x.config_id==="PatchAD_fixed_primary");
 return panel("Stage 4 — Detection latency & coverage",`<div class="latency-inset"><b>Rolling window evaluation</b><small>20 readings · 90 s sampling interval</small>
 <div class="latency-highlight">PatchAD hybrid median operational delay <strong>${(a.operational_median_delay_seconds/60).toFixed(2)} min</strong><span>Detected events: ${a.operational_detected}/${a.operational_events}</span></div>
 <p class="muted">Median covers detected events only.</p></div>${go("latency","View latency details")}`,"overview-latency");
}
function overview(){
 return `<div class="overview-grid overview-board"><div class="column">${workflowPanel()}${missionPanel()}${baselinePanel()}</div>
 <div class="column">${datasetPanel()}${architecturePanel()}</div>
 <div class="column">${panel("Stage 3 — Adaptive detection & security layer",decisionDiagram()+go("alerts","View classification results"),"overview-adaptive")}${latencySummary()}</div></div>`;
}
function detectorTable(){
 return `<div class="table-wrap"><table><thead><tr><th>Detector</th><th>FPR</th><th>Window F1</th><th>Operations</th><th>Manipulation</th><th>Replay</th></tr></thead><tbody>
 ${D.detectors.map(m=>`<tr><th>${names[m.config_id]}</th><td>${pct(m.normal_fpr*100)}</td><td>${pct(m.window_f1*100)}</td><td>${m.operational_detected}/${m.operational_events}</td><td>${pct(m.manipulation_recall*100)}</td><td>${pct(m.replay_recall*100)}</td></tr>`).join("")}</tbody></table></div>`;
}
function comparison(){
 return `${heading("Phase 16B · 16D · 16F","Model Comparison","Compare frozen detectors on the same held-out Mission 1 rolling test.")}
 <div class="column">
 ${panel("Independent detector test",detectorTable()+`<p class="muted">48,854 rolling windows include 28,465 normal candidates, 13,181 post-onset anomaly windows and 7,208 pre-onset context windows. FPR and F1 are window-level. Attack recall is event-level.</p>`+source("Source · Phase 16B primary_test_metrics.csv"))}
 ${panel("Interactive detector comparison",`<div id="comparison-content">${comparisonChart()}</div>`+source("Phase 16B · frozen original test policies"))}
 <div class="two-col">${panel("False alarm rate",graph("fpr","Independent normal-candidate FPR"))}${panel("Event detection",graph("events","Independent event-level recall"))}</div>
 <div class="two-col">${panel("Window metrics",graph("window","Precision, recall and F1 on the constructed window mixture"))}${panel("Distribution shift diagnosis",graph("shift","Validation versus independent test FPR")+ `<p class="muted">Chronological level shifts were associated with increased false alarms. This does not establish causation.</p>`)}</div>
 ${panel("False alarms over time",graph("chron","Chronological FPR blocks with equal window counts"))}
 ${panel("Retrospective robustness · same held-out split",`<p class="muted">Rules were selected on validation and evaluated on the previously examined test split. A fresh independent test is still needed.</p>
 <div class="table-wrap"><table><thead><tr><th>Detector</th><th>Original FPR</th><th>Follow-up FPR</th><th>Operations</th><th>Median delay</th></tr></thead><tbody>
 ${D.followup.filter(x=>x.role==="primary").map(x=>`<tr><th>${x.family}</th><td>${pct(x.original_fpr*100)}</td><td>${pct(x.retrospective_fpr*100)}</td><td>${x.original_operational_detected} → ${x.retrospective_operational_detected} / 10</td><td>${(x.original_operational_median_delay_seconds/60).toFixed(2)} → ${(x.retrospective_operational_median_delay_seconds/60).toFixed(2)} min</td></tr>`).join("")}</tbody></table></div>
 <div class="two-col">${graph("follow","Original vs retrospective FPR")}${graph("followEvents","Event recall trade-offs")}</div>`)}
 ${panel("Isolation Forest · historical development graphs",`<p class="muted">These original repository figures explain earlier baseline development. Use Phase 16B for final independent test results.</p>
 <div class="gallery">${[["IF1_false_alarm_rate_by_stage.png","False alarm rate by stage"],["IF2_search_by_samples.png","Search by samples"],["IF3_flagged_windows_by_class.png","Flagged windows by class"],["IF4_roc_curves.png","ROC curves"],["IF5_score_distribution.png","Score distribution"],["IF6_confusion_matrix.png","Baseline confusion matrix"],["IF7_false_alarms_over_time.png","False alarms over time"],["IF8_serial_vs_parallel.png","Serial vs parallel"]].map(([f,t])=>`<details><summary>${t}</summary><a href="./assets/isolation-forest/${f}" target="_blank" rel="noopener"><img loading="lazy" src="./assets/isolation-forest/${f}" alt="${t}"></a><small>Original GitHub figure · historical</small></details>`).join("")}</div>`)}
 </div>`;
}

const matrices=window.SPACEORYN_MATRICES;
const matrixNames={
 IF_primary_budget_reference:"Isolation Forest",
 DTAAD_adaptive_primary:"DTAAD adaptive",
 PatchAD_fixed_primary:"PatchAD hybrid",
 Statistical_fixed_reference:"Statistical shift",
 IF_centered_q05:"Isolation Forest · centered q05",
 DTAAD_centered_q05:"DTAAD · centered q05",
 PatchAD_centered_q05:"PatchAD · centered q05",
 Statistical_shift_q01:"Statistical · shift q01"
};
let matrixConfig="PatchAD_fixed_primary", alertDetector="PatchAD_fixed_primary", comparisonMetric="fpr";
const metricOptions={
 fpr:{label:"False alarm rate",value:m=>m.normal_fpr*100,note:"Normal-candidate windows · lower is better"},
 f1:{label:"Window F1",value:m=>m.window_f1*100,note:"Constructed window mixture · higher is better"},
 manipulation:{label:"Manipulation",value:m=>m.manipulation_recall*100,note:"Event recall · 300 simulated scenarios"},
 replay:{label:"Replay",value:m=>m.replay_recall*100,note:"Event recall · 300 simulated scenarios"},
 operations:{label:"Operations",value:m=>100*m.operational_detected/m.operational_events,note:"Event recall · 10 inventory events, including uncovered events"}
};
const modelColors={"IF_primary_budget_reference":"#58b8ff","DTAAD_adaptive_primary":"#a99ae8","PatchAD_fixed_primary":"#49d6e9","Statistical_fixed_reference":"#e9b55b"};
function comparisonChart(){
 const opt=metricOptions[comparisonMetric];
 return `<div class="metric-filter" role="group" aria-label="Choose comparison metric">${Object.entries(metricOptions).map(([k,v])=>`<button data-compare-metric="${k}" aria-pressed="${k===comparisonMetric}" class="${k===comparisonMetric?"selected":""}">${v.label}</button>`).join("")}</div>
 <p class="muted">${opt.note}</p>
 <div class="comparison-bars" role="img" aria-label="${opt.label} by detector">
 ${D.configs.map(c=>{const m=D.detectors.find(x=>x.config_id===c),v=opt.value(m);return `<div class="comparison-bar-row"><span>${names[c]}</span><div class="comparison-track"><i style="width:${v}%;background:${modelColors[c]}"></i></div><b>${pct(v)}</b></div>`;}).join("")}
 <div class="comparison-scale"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div></div>`;
}
function matrixContent(){
 const rows=matrices[matrixConfig],actual=["Normal candidate","Operational","Manipulation","Replay"];
 const predicted=["No alert","Operational","Manipulation","Replay","Uncertain"];
 return `<div class="controls"><label>Detector <select data-matrix-select>
 <optgroup label="Original · independent test">${D.configs.map(c=>`<option value="${c}" ${c===matrixConfig?"selected":""}>${matrixNames[c]}</option>`).join("")}</optgroup>
 <optgroup label="Retrospective · same test split">${Object.keys(matrices).filter(c=>!D.configs.includes(c)).map(c=>`<option value="${c}" ${c===matrixConfig?"selected":""}>${matrixNames[c]}</option>`).join("")}</optgroup>
 </select></label></div>
 <p class="muted">${D.configs.includes(matrixConfig)?"Original independent test":"Retrospective follow-up on the previously examined test split"} · 41,646 evaluation windows. Each cell shows count and percentage of its actual-class row.</p>
 <div class="matrix-scroll" tabindex="0" role="region" aria-label="Scrollable confusion matrix"><table class="integrated-matrix">
 <caption>${matrixNames[matrixConfig]} · actual class by predicted output</caption>
 <thead><tr><th scope="col">Actual ↓ / Output →</th>${predicted.map(c=>`<th scope="col">${c}</th>`).join("")}</tr></thead>
 <tbody>${rows.map((r,i)=>{const total=r.reduce((a,b)=>a+b,0);return `<tr><th scope="row">${actual[i]}</th>${r.map((v,j)=>{const share=total?v/total:0;return `<td class="${i===j?"diagonal":j===4?"abstained":""}" style="--share:${share}"><b>${fmt(v)}</b><small>${pct(share*100)}</small></td>`;}).join("")}</tr>`;}).join("")}</tbody></table></div>
 <p class="muted">Uncertain means the detector flagged a window and the classifier abstained at the 0.95 cutoff. Pattern labels do not establish cyberattack attribution.</p>
 <p class="source"><a href="./data/source-csv/matrices/${matrixConfig}_integrated_confusion.csv" download>Source · Phase 16G matrix CSV</a></p>`;
}
function alertTable(){
 return `<div class="controls"><label>Detector <select data-alert-detector>${D.configs.map(c=>`<option value="${c}" ${c===alertDetector?"selected":""}>${names[c]}</option>`).join("")}</select></label></div>
 <p class="muted">One representative saved window per scenario. The first post-onset alert within the displayed trace is shown. If none exists, the first post-onset window is shown.</p>
 <div class="table-wrap"><table class="alert-table"><thead><tr><th>Event / scenario</th><th>Detector output</th><th>Pattern</th><th>Classifier score*</th><th>Time from onset</th><th>Review</th></tr></thead>
 <tbody>${D.traces.map(t=>{let i=t.points.findIndex(p=>p.seconds>=0&&p.scores[alertDetector][2]===1);if(i<0)i=t.points.findIndex(p=>p.seconds>=0);
 const p=t.points[i],s=p.scores[alertDetector];return `<tr><th>${/^\d+$/.test(t.event)?"Scenario "+t.event:t.event}<small>${kindNames[t.kind]}</small></th><td><span class="status-pill ${s[2]?"flagged":""}">${s[2]?"Flagged":"No alert"}</span></td>
 <td>${s[2]?decisionNames[s[3]]:"—"}</td><td>${s[2]?(p.confidence*100).toFixed(1)+"%":"—"}</td><td>+${p.seconds} s</td>
 <td><button class="small-action" data-inspect="${t.kind}" data-step="${i+1}">Inspect →</button></td></tr>`;}).join("")}</tbody></table></div>
 <p class="source">* Uncalibrated classifier score, not a probability of a cyberattack. Source · Phase 16B / 16G saved traces.</p>`;
}

let scenario="manipulation", channel=0, detector="PatchAD_fixed_primary", step=20, timer=null, speed=1;
const decisionNames=["No alert","Operational pattern","Telemetry manipulation pattern","Replay pattern","Unknown / abstained"];
function trace(){return D.traces.find(t=>t.kind===scenario);}
function stop(){if(timer!==null)clearInterval(timer);timer=null;}
function chart(values,opts={}) {
 const available=document.querySelector("[data-telemetry-display]")?.clientWidth || (innerWidth<=760?innerWidth-58:innerWidth*.65);
 const W=Math.max(280,Math.min(760,Math.round(available))),H=235,L=W<450?54:67,R=15,T=18,B=36,w=W-L-R,h=H-T-B;
 const all=values.concat(opts.threshold||[]);
 let lo=Math.min(...all),hi=Math.max(...all);
 if(hi===lo){lo-=1;hi+=1;} else {const pad=(hi-lo)*.12;lo-=pad;hi+=pad;}
 const x=i=>L+i*w/(values.length-1), y=v=>T+(hi-v)*h/(hi-lo);
 const pts=values.slice(0,step).map((v,i)=>`${x(i)},${y(v)}`).join(" ");
 const onset=trace().points.findIndex(p=>p.seconds>=0);
 const decimals=(hi-lo)<0.1?4:2;
 const ticks=Array.from({length:5},(_,i)=>{const v=lo+(hi-lo)*i/4, yy=y(v);return `<line x1="${L}" x2="${W-R}" y1="${yy}" y2="${yy}" stroke="#203653"/><text x="${L-8}" y="${yy+4}" text-anchor="end">${v.toFixed(decimals)}</text>`;}).join("");
 const labels=[0,4,9,14,19].map(i=>`<text x="${x(i)}" y="${H-13}" text-anchor="middle">${i+1}</text>`).join("");
 const threshold=opts.threshold?`<polyline points="${opts.threshold.map((v,i)=>`${x(i)},${y(v)}`).join(" ")}" stroke="#e9b55b" stroke-width="1.8" stroke-dasharray="5 4" fill="none"/>`:"";
 const idx=step-1;
 return `<svg class="trace-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${opts.label}. Horizontal axis is saved window step.">
 ${onset>=0?`<rect x="${x(onset)}" y="${T}" width="${W-R-x(onset)}" height="${h}" fill="#f27983" opacity=".10"/><line x1="${x(onset)}" x2="${x(onset)}" y1="${T}" y2="${T+h}" stroke="#f27983" stroke-dasharray="4 3"/>`:""}
 ${ticks}${labels}${threshold}
 <polyline points="${pts}" stroke="#49d6e9" stroke-width="2.6" stroke-linejoin="round" fill="none"/>
 <line x1="${x(idx)}" x2="${x(idx)}" y1="${T}" y2="${T+h}" stroke="#b9e9f3" opacity=".65"/>
 <circle cx="${x(idx)}" cy="${y(values[idx])}" r="4.5" fill="#8ce7f1" stroke="#0b1628" stroke-width="2"/>
 </svg>`;
}
function replay(){
 const t=trace(),p=t.points[step-1],s=p.scores[detector];
 return `${heading("Phase 16B / 16G · saved offline playback","Telemetry Replay","Inspect saved test windows and their recorded detector outputs.")}
 <div class="replay-grid">
 ${panel("Scenario selector",`<div class="scenario-list">${D.traces.map(a=>`<button class="scenario ${a.kind===scenario?"selected":""}" data-scenario="${a.kind}" aria-pressed="${a.kind===scenario}">${icon(a.kind==="replay"?"replay":"signal")}<span><b>${kindNames[a.kind]}</b><small>Event ${a.event} · ${a.kind==="operational"?"Annotated":"Simulated"}</small></span></button>`).join("")}</div>
 <div class="inset"><h3>Playback</h3><div class="play-controls"><button data-play aria-label="${timer===null?"Play":"Pause"}">${icon(timer===null?"play":"pause")}</button><b>Step ${step} / 20</b><button data-speed>${speed}×</button></div>
 <input id="step-range" type="range" min="1" max="20" value="${step}" aria-label="Saved window step"></div>
 <p class="muted">Each step advances one 90-second reading. The score uses the full 20-reading window.</p>`,"scenario-panel")}
 <div class="column">
 ${panel("Telemetry values",`<div class="controls"><label>Channel <select data-channel>${channels.map((c,i)=>`<option value="${i}" ${i===channel?"selected":""}>${c}</option>`).join("")}</select></label></div>
 <p class="muted">Last reading of each saved rolling window · standardized units</p>
 <div data-telemetry-display>${chart(t.points.map(p=>p.values[channel]),{label:"Standardized telemetry"})}</div>
 <p class="source">Pink region begins at the first window ending on or after the annotated onset.</p>`)}
 ${panel("Detector score and threshold",`<div class="controls"><label>Detector <select data-detector>${D.configs.map(c=>`<option value="${c}" ${c===detector?"selected":""}>${names[c]}</option>`).join("")}</select></label></div>
 <div data-score-display>${chart(t.points.map(p=>p.scores[detector][0]),{threshold:t.points.map(p=>p.scores[detector][1]),label:"Detector score and threshold"})}
 <div class="chart-key"><span><i style="background:#49d6e9"></i>Score</span><span><i style="background:#e9b55b"></i>Threshold</span></div>
 <div class="metric-grid">${metric(s[0].toFixed(4),"Saved score")}${metric(s[1].toFixed(4),"Saved threshold")}${metric(s[2]?"Flagged":"No alert","Detector output")}${metric(decisionNames[s[3]],"Integrated decision")}</div>
 <p class="muted">${p.seconds<0?"Pre-onset context · ":""}Time from onset: ${p.seconds} s. Pattern labels are not definitive cyberattack attribution.</p></div>`+source("Source · Phase 16B saved inputs and scores, Phase 16G integrated decisions"))}
 </div></div>`;
}
function alerts(){
 const original=D.integrated.filter(x=>x.evaluation_track==="original");
 return `${heading("Phase 16G · integrated evaluation","Alerts","Review detector alerts and the pattern classification layer.")}
 <div class="column">
 ${panel("Integrated four-class results",`<div class="stat-grid">${original.map(m=>metric(pct(m.macro_f1_4class*100),names[m.config_id]+" · macro F1")).join("")}</div>
 <p class="muted">Four classes include normal/no alert and three anomaly patterns. Missed and abstained anomalies affect integrated performance.</p>`+source("Source · Phase 16G primary_integrated_test_metrics.csv"))}
 ${panel("Saved alert examples",`<div id="alert-table-content">${alertTable()}</div>`)}
 ${panel("Integrated confusion matrix",`<div id="matrix-content">${matrixContent()}</div>
 <details class="original-figure"><summary>View original Phase 18A figure</summary>${graph("cm","Original detector tracks · integrated confusion matrices")}</details>`)}
 <div class="two-col">${panel("Classification coverage",graph("classifier","Standalone classifier accuracy and coverage")+`<p class="muted">97.57% is archived fixed validation accuracy. Fixed test accuracy is 96.83%. The frozen confidence cutoff is 0.95; confidence is uncalibrated.</p>`)}
 ${panel("False typed alerts",graph("falseTyped","Normal-candidate alerts assigned an anomaly pattern"))}</div>
 </div>`;
}
function latency(){
 return `${heading("Phase 16B / 16F · detection timing","Latency & Compute","Separate operational detection delay from computational scoring time.")}
 <div class="column">
 ${panel("Rolling window mechanism",`<div class="window-row"><h3>Window size · 20 readings</h3><p class="muted">90 seconds between readings. A 20-reading window spans 19 intervals, or 1,710 seconds.</p></div>
 <div class="window-row"><h3>Stride 5 vs stride 1</h3><div class="window-track"><i class="window-bar" style="left:0;width:45%;top:0">Window 1</i><i class="window-bar" style="left:12%;width:45%;top:22px">Window 2 · stride 5</i><i class="window-bar" style="left:3%;width:45%;top:44px">Stride 1 · schematic</i></div></div>
 <p class="muted">Stride 5 evaluates every 450 s; stride 1 every 90 s. Evaluation interval alone does not determine detection delay.</p>`)}
 ${panel("Operational delay and event coverage",graph("delay","Detection delay and coverage · original vs retrospective")+`<p class="muted">Median delay is calculated among detected events. Review coverage alongside delay. Follow-up uses the previously examined test split.</p>`)}
 ${panel("Computational efficiency",`<div class="insight"><b>Phase 17A · benchmark results pending</b><p>Matched CPU/GPU measurements will appear after a successful verified benchmark run.</p></div>
 <p class="muted">PARAM Rudra benchmarking is on hold. No cluster or MPI execution is claimed.</p>`)}
 </div>`;
}
const pages={overview,replay,alerts,models:comparison,latency};
function route(){const r=location.hash.slice(1);return Object.hasOwn(pages,r)?r:"overview";}
function render(){
 const r=route();
 document.querySelector("#navigation").innerHTML=tabs.map(([id,label])=>`<a href="#${id}" ${r===id?'aria-current="page" class="active"':""}>${label}</a>`).join("");
 document.querySelector("#main").innerHTML=pages[r]();
 document.title=tabs.find(t=>t[0]===r)[1]+" | SpaceOryn";
}
function replayRender(){
 const template=document.createElement("template");template.innerHTML=replay();
 for(const selector of ["[data-telemetry-display]","[data-score-display]"]){
   const live=document.querySelector(selector),next=template.content.querySelector(selector);
   if(live&&next)live.innerHTML=next.innerHTML;
 }
 document.querySelectorAll("[data-scenario]").forEach(b=>{
   const active=b.dataset.scenario===scenario;b.classList.toggle("selected",active);b.setAttribute("aria-pressed",String(active));
 });
 const ch=document.querySelector("[data-channel]"),det=document.querySelector("[data-detector]"),range=document.querySelector("#step-range");
 if(ch)ch.value=String(channel);if(det)det.value=detector;if(range)range.value=String(step);
 const label=document.querySelector(".play-controls b");if(label)label.textContent=`Step ${step} / 20`;
 const play=document.querySelector("[data-play]");if(play){play.innerHTML=icon(timer===null?"play":"pause");play.setAttribute("aria-label",timer===null?"Play":"Pause");}
 const speedButton=document.querySelector("[data-speed]");if(speedButton)speedButton.textContent=speed+"×";
}
function startTimer(){
 timer=setInterval(()=>{if(step<20)step++;if(step>=20)stop();replayRender();},500/speed);
}
document.addEventListener("click",e=>{
 const cm=e.target.closest("[data-compare-metric]");
 if(cm){comparisonMetric=cm.dataset.compareMetric;document.querySelector("#comparison-content").innerHTML=comparisonChart();document.querySelector(`[data-compare-metric="${comparisonMetric}"]`)?.focus();return;}
 const inspect=e.target.closest("[data-inspect]");
 if(inspect){stop();scenario=inspect.dataset.inspect;step=Number(inspect.dataset.step);detector=alertDetector;location.hash="replay";return;}
 const sc=e.target.closest("[data-scenario]");
 if(sc){stop();scenario=sc.dataset.scenario;step=20;replayRender();return;}
 if(e.target.closest("[data-play]")){
   if(timer!==null)stop();else{if(step>=20)step=1;startTimer();}
   replayRender();return;
 }
 if(e.target.closest("[data-speed]")){const playing=timer!==null;stop();speed=speed===1?2:1;if(playing)startTimer();replayRender();}
});
document.addEventListener("change",e=>{
 if(e.target.matches("[data-matrix-select]")){matrixConfig=e.target.value;document.querySelector("#matrix-content").innerHTML=matrixContent();document.querySelector("[data-matrix-select]")?.focus();}
 if(e.target.matches("[data-alert-detector]")){alertDetector=e.target.value;document.querySelector("#alert-table-content").innerHTML=alertTable();document.querySelector("[data-alert-detector]")?.focus();}
 if(e.target.matches("[data-channel]")){channel=Number(e.target.value);replayRender();}
 if(e.target.matches("[data-detector]")){detector=e.target.value;replayRender();}
 if(e.target.id==="step-range"){step=Number(e.target.value);replayRender();}
});
document.addEventListener("input",e=>{
 if(e.target.id==="step-range"){stop();step=Number(e.target.value);replayRender();}
});
let resizeTimer;
 window.addEventListener("resize",()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{if(route()==="replay")replayRender();},120);});
window.addEventListener("hashchange",()=>{stop();render();window.scrollTo(0,0);});
render();
