"""Offline design tokens and HTML5 SVG prototypes for the CT3-M2 workspace."""

CSS = """
:root {
  /* Primitive palette, type and spacing */
  --white: #fff; --slate-25: #f4f7fb; --slate-50: #eef2f8; --slate-200: #dce4ef;
  --slate-300: #c5cfdd; --slate-400: #77879f; --slate-600: #4b5c74; --slate-750: #243650;
  --slate-850: #162239; --navy-900: #0f172a; --midnight-950: #080d16; --midnight-900: #111827;
  --teal-100: #d6f8ef; --teal-300: #83e2cd; --teal-700: #006552; --teal-900: #10463f;
  --blue-100: #e7f0ff; --blue-300: #abcbff; --blue-700: #234e96; --blue-900: #162945;
  --red-100: #ffe8ed; --red-300: #ffaabc; --red-700: #9c1744; --red-900: #461b2c;
  --amber-100: #fff1d5; --amber-300: #ffda8a; --amber-800: #744307; --amber-900: #392b15;
  --focus-blue: #1459c4; --midnight-focus: #86b9ff; --backdrop: rgb(8 13 22 / 74%);
  --soft-shadow: 0 2px 9px rgb(15 23 42 / 6%);
  --s1: .25rem; --s2: .5rem; --s3: .75rem; --s4: 1rem; --s5: 1.25rem; --s6: 1.5rem;
  --r1: .5rem; --r2: .75rem; --r3: 1rem; --pill: 999px;
  --sans: "Segoe UI", system-ui, sans-serif; --mono: Consolas, ui-monospace, monospace;
  --xs: .75rem; --sm: .8125rem; --base: .875rem; --md: 1.0625rem; --lg: 1.4375rem;
}
.shell {
  /* Semantic roles */
  --canvas: var(--slate-25); --surface: var(--white); --subtle: var(--slate-50);
  --ink: var(--navy-900); --muted: var(--slate-600); --line: var(--slate-200);
  --control-edge: var(--slate-400); --focus: var(--focus-blue);
  --action: var(--teal-700); --on-action: var(--white); --selected: var(--teal-100);
  --integrity-fg: var(--teal-700); --integrity-bg: var(--teal-100);
  --danger-fg: var(--red-700); --danger-bg: var(--red-100);
  --warning-fg: var(--amber-800); --warning-bg: var(--amber-100);
  --neutral-fg: var(--slate-600); --neutral-bg: var(--slate-50);
  --info-fg: var(--blue-700); --info-bg: var(--blue-100);
  --rail-bg: var(--navy-900); --rail-fg: var(--white); --rail-muted: var(--blue-300);
  --rail-active: var(--slate-750); --hero-start: var(--slate-850); --hero-end: var(--teal-900);
  --hero-fg: var(--white); --hero-secondary: var(--teal-100);
  /* Component roles */
  --panel-bg: var(--surface); --panel-edge: var(--line); --panel-shadow: var(--soft-shadow);
  --button-bg: var(--surface); --button-edge: var(--control-edge); --badge-radius: var(--pill);
  --chart-track: var(--subtle); --human-zone-bg: var(--info-bg); --human-zone-edge: var(--info-fg);
  --table-row-hover: var(--subtle); --rail-width: 228px; --content-scale: 1;
  color-scheme: light; background: var(--canvas); color: var(--ink);
  min-height: 100vh; display: grid; grid-template-columns: var(--rail-width) minmax(0, 1fr);
  font: calc(var(--base) * var(--content-scale))/1.48 var(--sans);
}
.contrast-toggle:checked + .shell {
  --canvas: var(--midnight-950); --surface: var(--midnight-900); --subtle: var(--slate-850);
  --ink: var(--white); --muted: var(--blue-300); --line: var(--slate-750);
  --control-edge: var(--slate-400); --focus: var(--midnight-focus);
  --action: var(--teal-300); --on-action: var(--midnight-950); --selected: var(--teal-900);
  --integrity-fg: var(--teal-300); --integrity-bg: var(--teal-900);
  --danger-fg: var(--red-300); --danger-bg: var(--red-900);
  --warning-fg: var(--amber-300); --warning-bg: var(--amber-900);
  --neutral-fg: var(--slate-300); --neutral-bg: var(--slate-850);
  --info-fg: var(--blue-300); --info-bg: var(--blue-900); --rail-bg: var(--midnight-950);
  --panel-shadow: none; --content-scale: 1.06; color-scheme: dark;
}
*, *::before, *::after { box-sizing: border-box; }
[hidden] { display: none !important; }
body { margin: 0; }
body:has(dialog[open]) { overflow: hidden; }
h1, h2, h3, p { margin: 0; }
h1 { font-size: calc(var(--lg) * var(--content-scale)); line-height: 1.15; letter-spacing: -.02em; }
h2 { font-size: calc(var(--md) * var(--content-scale)); line-height: 1.3; }
h3 { font-size: 1em; line-height: 1.32; }
small, .muted { color: var(--muted); }
small { font-size: var(--sm); }
code, .numeric, .tech-code { font-family: var(--mono); font-variant-numeric: tabular-nums; }
code { font-size: var(--xs); overflow-wrap: anywhere; }
.count, .tab-count, .review-status { display: inline-flex; align-items: center; gap: var(--s1); }
.review-status .icon { width: .75rem; height: .75rem; color: var(--info-fg); }
.stream-rank { font-variant-numeric: tabular-nums; }
.icon { width: 1rem; height: 1rem; flex: none; fill: none; stroke: currentColor; stroke-width: 1.75;
  stroke-linecap: round; stroke-linejoin: round; }
.rail {
  background: var(--rail-bg); color: var(--rail-fg); height: 100dvh; position: sticky; top: 0;
  display: flex; flex-direction: column; gap: var(--s6); padding: var(--s5) var(--s3); min-width: 0;
  border-inline-end: 1px solid var(--rail-active); font-size: var(--base);
  --focus: var(--midnight-focus);
}
.brand { display: flex; align-items: center; gap: .375rem; }
#brand-icon { display: grid; place-items: center; width: 2.375rem; height: 2.375rem; flex: none;
  border-radius: var(--r2); background: var(--rail-active); color: var(--teal-300); }
#brand-icon .icon { width: 1.65rem; height: 1.65rem; }
.brand-text { display: grid; line-height: 1.23; }
.brand-text strong { font-size: 1.375rem; letter-spacing: -.035em; }
.brand-text small { color: var(--rail-muted); font-size: .65rem; }
#nav, .rail-tools { display: grid; gap: var(--s1); }
.rail-tools { margin-top: auto; }
.rail :is(.workspace-tab, .rail-tools button) {
  border-color: transparent; color: var(--rail-fg); background: transparent; white-space: nowrap;
  min-height: 2.5rem; padding-inline: var(--s2); gap: var(--s2);
}
.rail button:hover:not(:disabled), .rail button:is([aria-selected="true"], [aria-pressed="true"]) {
  background: var(--rail-active); border-color: var(--rail-active);
}
.rail button[aria-selected="true"] { box-shadow: inset 3px 0 var(--teal-300); font-weight: 700; }
.tab-count { margin-inline-start: auto; padding: .125rem .375rem; border-radius: var(--pill);
  background: var(--rail-active); color: var(--rail-fg); font-size: .6875rem;
  display: inline-flex; align-items: center; gap: var(--s1); white-space: nowrap; }
.tab-count .icon { width: .6875rem; height: .6875rem; color: var(--teal-300); }
.studio-canvas { min-width: 0; }
.topbar { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center;
  gap: var(--s2) var(--s4); padding: var(--s3) var(--s5); border-bottom: 1px solid var(--line);
  background: var(--panel-bg); }
.top-context { display: grid; gap: var(--s1); min-width: 0; }
.top-actions, .modes { display: flex; flex-wrap: wrap; gap: var(--s1); align-items: center; }
.top-actions { justify-content: end; }
@media (min-width: 1240px) {
  .topbar { padding-block: .625rem; }
  .top-context { grid-template-columns: max-content minmax(0, 1fr); align-items: center; }
  .top-context .modes { display: contents; }
  .top-context .mode-runtime { grid-column: 2; grid-row: 1; justify-self: start; }
  .top-context .mode-data { grid-column: 1 / -1; grid-row: 2; justify-self: start; }
  .top-actions { flex-wrap: nowrap; }
  .top-actions button { white-space: nowrap; }
}
@media (max-width: 1239px) {
  .top-actions { max-width: 31rem; }
}
.mode-pill { padding: .1rem var(--s2); border-radius: var(--r1); background: var(--subtle);
  color: var(--muted); font-size: .6875rem; font-weight: 650; }
.mode-data { background: var(--warning-bg); color: var(--warning-fg); }
.integrity-status { background: var(--integrity-bg); border-color: var(--integrity-fg); color: var(--integrity-fg); }
main { padding: var(--s4) var(--s5) var(--s6); }
.panel { min-width: 0; padding: var(--s3) var(--s4); border: 1px solid var(--panel-edge);
  border-radius: var(--r3); background: var(--panel-bg); box-shadow: var(--panel-shadow); }
.panel > h2 { margin-bottom: var(--s2); }
.stack, .layout, .overview-grid { display: grid; gap: var(--s3); min-width: 0; align-content: start; }
.stack > h2 { margin-bottom: 0; }
.controls { display: flex; align-items: center; flex-wrap: wrap; gap: var(--s1) var(--s2); min-width: 0; }
.between { justify-content: space-between; }
button, input, select { font: inherit; color: inherit; min-width: 0; max-width: 100%;
  border: 1px solid var(--button-edge); border-radius: var(--r1); background: var(--button-bg);
  min-height: 1.875rem; padding: .25rem var(--s2); }
button, select, summary { cursor: pointer; }
button { display: inline-flex; align-items: center; gap: var(--s1); font-size: .92em;
  transition: background-color 140ms ease; }
button:hover:not(:disabled) { background: var(--selected); }
button:active:not(:disabled) { box-shadow: inset 0 0 0 2px currentColor; }
button:disabled { color: var(--muted); background: var(--subtle); cursor: default; }
.primary { background: var(--action); color: var(--on-action); border-color: var(--action); font-weight: 700; }
.primary:hover:not(:disabled) { background: var(--action); text-decoration: underline; }
.chip[aria-pressed="true"], .view-toggle[aria-pressed="true"] { background: var(--selected);
  border-color: var(--action); font-weight: 700; }
:focus-visible { outline: 2.5px solid var(--focus); outline-offset: 2px; }
.tag, .badge, .peer { display: inline-flex; align-items: center; gap: .25rem; white-space: nowrap;
  border-radius: var(--badge-radius); padding: 0 .4rem; color: var(--info-fg); background: var(--info-bg);
  font-size: var(--xs); line-height: 1.6; }
.tag.verified { color: var(--integrity-fg); background: var(--integrity-bg); }
.tag.unavailable { color: var(--neutral-fg); background: var(--neutral-bg); }
.tag.conflict, .screening.danger { color: var(--danger-fg); background: var(--danger-bg); }
.screening.warning { color: var(--warning-fg); background: var(--warning-bg); }
.screening.neutral, .screening.unqueried { color: var(--neutral-fg); background: var(--neutral-bg); }
.screening.unqueried { outline: 1px dashed var(--control-edge); outline-offset: -1px; }
.tech-code { display: none; color: var(--muted); font-size: var(--xs); overflow-wrap: anywhere; }
.show-tech .tech-code { display: inline; }
.screening .tech-code { color: inherit; }
.studio-hero { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center;
  background: linear-gradient(115deg, var(--hero-start), var(--hero-end)); color: var(--hero-fg);
  padding: var(--s5); border-radius: var(--r3); gap: var(--s4); --focus: var(--midnight-focus); }
.hero-copy { display: grid; gap: var(--s2); }
.hero-copy h2 { font-size: calc(1.875rem * var(--content-scale)); max-width: 29ch;
  line-height: 1.15; letter-spacing: -.03em; }
.hero-copy p { max-width: 70ch; color: var(--hero-secondary); }
.hero-actions { display: grid; justify-items: stretch; gap: var(--s1); }
.hero-actions button { justify-content: center; }
.hero-actions .primary, .hero-actions .primary:hover { background: var(--teal-300);
  color: var(--midnight-950); border-color: var(--teal-300); }
.hero-secondary, .hero-link { background: transparent; color: var(--hero-fg); border-color: var(--control-edge); }
.hero-link { border-color: transparent; text-decoration: underline; }
.hero-actions :is(.hero-secondary, .hero-link):hover { background: var(--rail-active); }
.studio-flow { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); list-style: none; margin: 0;
  padding: var(--s2) var(--s3); gap: var(--s3); border: 1px solid var(--panel-edge);
  border-radius: var(--r3); background: var(--panel-bg); box-shadow: var(--panel-shadow); }
.studio-flow li { display: flex; align-items: center; gap: var(--s2); min-width: 0; }
.studio-flow li + li { border-inline-start: 1px solid var(--line); padding-inline-start: var(--s3); }
.studio-flow li > div { display: grid; }
.studio-flow h3 { color: var(--muted); font-size: var(--sm); }
.studio-flow h3 .tech-code { margin-inline-start: .4rem; }
.studio-flow strong { font-size: 1.12em; }
.studio-flow svg { width: 3.15rem; min-width: 2.4rem; flex: none; margin-inline-start: auto; }
.step-number { width: 1.625rem; height: 1.625rem; display: grid; place-items: center; flex: none;
  font-weight: 700; color: var(--action); background: var(--selected); border-radius: var(--pill); }
.priority-grid { grid-template-columns: minmax(16rem, .78fr) minmax(0, 1.62fr); }
.analysis-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.donut-box { display: grid; grid-template-columns: minmax(4.5rem, .72fr) minmax(0, 1.28fr);
  align-items: center; gap: var(--s2); }
.priority-donut { width: 100%; max-width: 9rem; justify-self: center; }
.ring-track { stroke: var(--chart-track); }
.ring-segment.danger { stroke: var(--danger-fg); }
.ring-segment.warning { stroke: var(--warning-fg); }
.ring-segment.neutral { stroke: var(--neutral-fg); }
.ring-segment.progress { stroke: var(--action); }
.ring-value, .graph-label { fill: var(--ink); font-weight: 720; }
.ring-value { font-size: 30px; }
.ring-caption { fill: var(--muted); font-size: 12px; }
.donut-legend { display: grid; gap: var(--s1); }
.donut-filter { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: var(--s1);
  text-align: start; border-color: transparent; background: var(--subtle); padding: .25rem;
  line-height: 1.24; width: 100%; font-size: var(--xs); }
.donut-filter .count { white-space: nowrap; }
.donut-filter .badge { padding-inline: .25rem; }
.matrix-footer { margin-top: var(--s2); }
.text-action, .case-link { color: var(--info-fg); background: transparent; font-weight: 650; border-color: transparent; }
.case-link { white-space: nowrap; padding-inline: var(--s1); }
#consensus-matrix th:last-child { white-space: normal; }
#consensus-matrix tbody tr { cursor: pointer; }
#consensus-matrix :is(th, td) { padding: .25rem; }
#consensus-matrix .badge { padding-inline: .25rem; }
.show-tech #consensus-matrix .tech-code { display: none; }
.chart { display: block; width: 100%; height: .65rem; }
.chart .track { fill: var(--chart-track); }
.fill { fill: var(--series); }
.chart pattern path { stroke: var(--surface); stroke-width: 2; fill: none; }
.series-0 { --series: var(--action); }
.series-1 { --series: var(--info-fg); }
.series-2 { --series: var(--warning-fg); }
.series-3 { --series: var(--control-edge); }
.series-overload { --series: var(--danger-fg); }
.swatch { flex: none; vertical-align: middle; fill: currentColor; }
.legend .swatch { color: var(--series); }
.swatch .hollow { fill: none; stroke: currentColor; stroke-width: 1.5; }
.legend { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--s1) var(--s2);
  font-size: var(--xs); list-style: none; padding: 0; margin: 0; }
.reason-columns, .capacity-gauge { display: block; width: 100%; }
.capacity-gauge .gauge-bar { width: 452px; height: 20px; }
.graph-label { font-size: 15px; }
.column-hit { fill: transparent; cursor: pointer; }
.graph-grid { stroke: var(--line); }
.threshold { stroke: var(--ink); stroke-width: 1.5; stroke-dasharray: 3 2; }
.reason-buttons { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: var(--s1); }
.reason-filter { justify-content: center; font-size: var(--xs); padding: .25rem; }
.capture-note { display: block; margin-top: var(--s2); }
.table-scroll { overflow-x: auto; max-width: 100%; }
table { width: 100%; border-collapse: separate; border-spacing: 0; text-align: left; font-size: var(--sm); }
th, td { padding: var(--s2); border-bottom: 1px solid var(--line); vertical-align: middle; }
th { background: var(--subtle); color: var(--muted); white-space: nowrap; }
th:first-child { border-radius: var(--r1) 0 0 0; }
th:last-child { border-radius: 0 var(--r1) 0 0; }
th button { min-height: 1.625rem; border-color: transparent; background: transparent; }
.queue-table table { min-width: 50rem; }
.queue-table :is(th, td) { padding-inline: var(--s1); }
.queue-table .screening { padding-inline: .25rem; }
.queue-table tbody tr { cursor: pointer; }
.queue-table tr[aria-selected="true"] { background: var(--selected); }
tbody tr:hover { background: var(--table-row-hover); }
.events-table table { table-layout: fixed; min-width: 48rem; }
.events-table th:first-child { width: 6%; }
.events-table th:nth-child(2) { width: 14%; }
.events-table th:nth-child(3) { width: 24%; }
.events-table th:nth-child(4) { width: 18%; }
.events-table th:nth-child(5) { width: 18%; }
.events-table th { white-space: normal; }
.events-table :is(th, td) { padding-inline: var(--s2); }
.events-table td { vertical-align: top; overflow-wrap: anywhere; }
.event-case { display: grid; gap: var(--s1); }
.event-case summary { font-family: var(--mono); font-size: var(--xs); }
.event-links { grid-template-columns: minmax(0, 1fr); }
.event-links dt { color: var(--muted); font-size: var(--xs); }
.search { flex: 1 1 14rem; }
input::placeholder { color: var(--muted); opacity: 1; }
.filters { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 9rem), 1fr)); gap: var(--s2); }
label { display: grid; gap: var(--s1); font-weight: 600; }
.queue-tools { gap: var(--s2); }
.filter-indicator { color: var(--info-fg); background: var(--info-bg); border-radius: var(--r1); padding: 0 var(--s1); }
.layout { grid-template-columns: minmax(18rem, 22rem) minmax(0, 1fr); align-items: start; }
.layout.full-table { grid-template-columns: minmax(0, 1fr); }
.queue-area, .drawer { min-width: 0; }
.queue-pager { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s1); }
.queue-pager select { max-width: 4rem; padding-inline: .15rem; }
.queue-pager span { font-size: var(--xs); font-variant-numeric: tabular-nums; margin-inline-end: auto; }
.queue-pager button { padding-inline: .35rem; white-space: nowrap; }
.case-stream { display: grid; gap: var(--s2); }
.stream-card { display: grid; width: 100%; gap: var(--s1); justify-items: start; text-align: start;
  border-color: var(--panel-edge); padding: var(--s2); }
.stream-card[aria-pressed="true"] { border-color: var(--action); box-shadow: inset 3px 0 var(--action); background: var(--selected); }
.stream-head { display: flex; align-items: center; gap: var(--s2); width: 100%; }
.stream-head small { margin-inline-start: auto; white-space: nowrap; font-size: var(--xs); }
.review-status { display: inline-flex; align-items: center; gap: var(--s1); }
.review-status .icon { width: .75rem; height: .75rem; color: var(--info-fg); }
.stream-rank { color: var(--muted); font-weight: 650; }
.stream-models { display: flex; flex-wrap: wrap; gap: var(--s1); }
.model-mini { display: inline-flex; align-items: center; gap: var(--s1); padding: 0 .3rem; border-radius: var(--pill); font-size: var(--xs); white-space: nowrap;
  background: var(--neutral-bg); color: var(--neutral-fg); }
.model-mini[data-hue="danger"] { background: var(--danger-bg); color: var(--danger-fg); }
.model-mini[data-hue="warning"] { background: var(--warning-bg); color: var(--warning-fg); }
.model-mini[data-hue="unqueried"] { outline: 1px dashed var(--control-edge); outline-offset: -1px; }
.drawer { gap: var(--s2); }
.drawer-head { gap: var(--s1); }
.banner { padding: var(--s2) var(--s3); border-radius: var(--r2); color: var(--info-fg); background: var(--info-bg); }
.case-explanation p { color: var(--ink); }
.banner.warning, .halt { background: var(--danger-bg); color: var(--danger-fg); }
.matrix { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--s1); }
.model-card { min-width: 0; display: grid; justify-items: start; align-content: start;
  gap: .15rem; border-radius: var(--r2); border: 1px solid var(--panel-edge); padding: var(--s2);
  background: var(--neutral-bg); }
.model-card.danger { border-color: var(--danger-fg); }
.model-card.warning { border-color: var(--warning-fg); }
.model-card.unqueried { border-color: var(--control-edge); border-style: dashed; }
.model-card small { font-size: var(--xs); }
.ai-zone, .human-zone, .tier { gap: var(--s1); }
.human-zone { padding: var(--s2) var(--s3); border: 1px solid var(--human-zone-edge);
  border-radius: var(--r2); background: var(--human-zone-bg); }
.human-zone h3 { color: var(--human-zone-edge); }
.human-zone .badge:not(.screening) { background: var(--surface); }
.decision-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--s1); }
.decision-card { display: flex; align-items: center; gap: var(--s1); cursor: pointer; font-size: .89em;
  min-height: 2.7rem; position: relative; background: var(--surface); border: 1px solid var(--button-edge);
  border-radius: var(--r1); padding: .2rem var(--s2); line-height: 1.2; }
.decision-card small { display: block; font-size: var(--xs); font-weight: 400; }
.decision-card input { position: absolute; opacity: 0; inset: 0; width: 100%; height: 100%; margin: 0; cursor: pointer; }
.decision-card:hover, .decision-card:has(:checked) { background: var(--selected); border-color: var(--action); }
.decision-card:has(:checked) { box-shadow: inset 0 0 0 1px var(--action); }
.decision-card:has(:focus-visible) { outline: 2.5px solid var(--focus); outline-offset: 2px; }
.review-form { gap: var(--s1); }
.review-form > button { justify-self: start; }
.session-meta { font-size: var(--xs); padding-block: .1rem; }
.session-fields { margin-top: var(--s2); }
.session-fields > button { align-self: end; justify-self: start; }
.field-error { color: var(--danger-fg); font-size: var(--xs); }
.field-error:empty { display: none; }
.review-form input[aria-invalid="true"] { border-color: var(--danger-fg); }
details { min-width: 0; }
summary { color: var(--info-fg); font-weight: 650; overflow-wrap: anywhere; }
.tier > details { border-top: 1px solid var(--line); padding-block: var(--s1); }
dl { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.5fr); gap: var(--s1) var(--s2);
  margin-block: var(--s2); overflow-wrap: anywhere; }
dd { margin: 0; }
.review-history { margin: 0; padding-inline-start: var(--s5); }
.notice:not(:empty) { margin: var(--s2) var(--s5) 0; padding: var(--s2);
  background: var(--selected); border-radius: var(--r1); overflow-wrap: anywhere; }
@media (min-width: 1100px) {
  .notice:not(:empty) { margin-top: var(--s1); padding-block: var(--s1); font-size: var(--sm); }
}
.notice[role="alert"] { background: var(--danger-bg); color: var(--danger-fg); }
.empty { display: grid; justify-items: center; text-align: center; gap: var(--s2); padding: var(--s5); }
.empty > .icon, .halt > .icon { width: 2rem; height: 2rem; }
.halt { padding: var(--s6); max-width: 42rem; }
.file-grid, .boundary-grid, .question-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: var(--s2); }
.file-card, .boundary-card { display: grid; align-content: start; gap: var(--s1);
  background: var(--subtle); border-radius: var(--r2); padding: var(--s3); }
.file-card .icon { color: var(--info-fg); }
.boundary-card p { color: var(--muted); }
.question-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); margin-block: var(--s3); }
.custody-scope code { background: var(--warning-bg); color: var(--warning-fg); padding: .2rem; }
dialog { width: min(47rem, 100% - 1.5rem); max-height: 90dvh; padding: var(--s4); background: var(--surface);
  color: var(--ink); border: 1px solid var(--line); border-radius: var(--r3); }
dialog::backdrop { background: var(--backdrop); }
@media (max-width: 1239px) {
  .layout { grid-template-columns: minmax(15rem, .55fr) minmax(0, 1fr); }
  .priority-grid { grid-template-columns: minmax(14rem, .65fr) minmax(0, 1.45fr); }
  .donut-box { grid-template-columns: 1fr; }
  .priority-donut { max-width: 6rem; }
}
@media (max-width: 1099px) {
  .shell { display: block; }
  .rail { position: static; height: auto; display: grid; grid-template-columns: auto minmax(0, 1fr);
    align-items: center; gap: var(--s2); padding: var(--s2) var(--s4); }
  #nav { grid-column: 1 / -1; grid-row: 2; grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .rail-tools { display: flex; flex-wrap: wrap; justify-content: end; margin-top: 0; }
}
@media (max-width: 850px) {
  .topbar { grid-template-columns: minmax(0, 1fr); }
  .top-actions { justify-content: start; }
  .overview-grid, .layout { grid-template-columns: minmax(0, 1fr); }
  .donut-box { grid-template-columns: minmax(5rem, .5fr) minmax(0, 1fr); }
  .priority-donut { max-width: 8rem; }
  .boundary-grid, .file-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 760px) {
  .rail .workspace-tab { justify-content: center; }
  .workspace-tab .icon, .tab-count { display: none; }
}
@media (max-width: 600px) {
  main, .topbar { padding-inline: var(--s2); }
  .rail { grid-template-columns: minmax(0, 1fr); padding-inline: var(--s2); }
  #nav { grid-row: auto; gap: .125rem; }
  .rail .workspace-tab { justify-content: center; min-height: 2.25rem; padding-inline: .125rem; font-size: var(--xs); }
  .rail-tools { justify-content: start; gap: .125rem; }
  .rail .rail-tools button { gap: .25rem; padding-inline: .25rem; min-height: 2rem; font-size: .6875rem; }
  .rail .rail-tools .icon { width: .75rem; height: .75rem; }
  .studio-hero { grid-template-columns: minmax(0, 1fr); padding: var(--s3); }
  .hero-copy h2 { font-size: calc(1.43rem * var(--content-scale)); }
  .hero-actions { display: flex; flex-wrap: wrap; }
  .studio-flow { grid-template-columns: minmax(0, 1fr); gap: var(--s1); }
  .studio-flow li + li { border-inline-start: 0; border-top: 1px solid var(--line); padding: var(--s1) 0 0; }
  .matrix, .decision-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .matrix .model-card:first-child { grid-column: 1 / -1; }
  .question-grid { grid-template-columns: minmax(0, 1fr); }
  .panel { padding-inline: var(--s2); }
  .events-table, #consensus-matrix .table-scroll { margin-inline: 0; }
}
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { transition: none !important; } }
"""

# HTML parsing constructs SVG nodes in the correct namespace, including those in the template.
SVG_MARKUP = """
<svg id="ss-icon-sprite" hidden aria-hidden="true">
  <symbol id="ss-shield" viewBox="0 0 24 24"><path d="M12 2 3 5v6c0 5 3 8 9 11 6-3 9-6 9-11V5z M12 5.5 6.5 7.4V11c0 3 1.5 5.1 5.5 7.3 4-2.2 5.5-4.3 5.5-7.3V7.4z M9.4 11.8l1.8 1.8 3.4-3.5"/></symbol>
  <symbol id="ss-shield-alert" viewBox="0 0 24 24"><path d="M12 2 3 5v6c0 5 3 8 9 11 6-3 9-6 9-11V5z M12 7v6 M12 16h.01"/></symbol>
  <symbol id="ss-code" viewBox="0 0 24 24"><path d="m8 7-5 5 5 5 M16 7l5 5-5 5 M14 5l-4 14"/></symbol>
  <symbol id="ss-help" viewBox="0 0 24 24"><path d="M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0z M9 9a3 3 0 1 1 4 2.8c-.6.3-1 .7-1 2.2 M12 17h.01"/></symbol>
  <symbol id="ss-projector" viewBox="0 0 24 24"><path d="M3 4h18v13H3z M8 21l4-4 4 4 M6 13l4-4 3 2 4-4"/></symbol>
  <symbol id="ss-verify" viewBox="0 0 24 24"><path d="M20 7v5h-5 M4 17v-5h5 M4.8 8a8 8 0 0 1 13-2l2.2 3 M19.2 16a8 8 0 0 1-13 2L4 15"/></symbol>
  <symbol id="ss-export" viewBox="0 0 24 24"><path d="M12 3v12 M7 10l5 5 5-5 M4 16v4h16v-4"/></symbol>
  <symbol id="ss-tab-dashboard" viewBox="0 0 24 24"><path d="M3 3h18v18H3z M7 16v-3 M12 16V8 M17 16v-5"/></symbol>
  <symbol id="ss-tab-queue" viewBox="0 0 24 24"><path d="M4 5h16v14H4z M4 10h16 M4 14h16 M9 5v14"/></symbol>
  <symbol id="ss-tab-journal" viewBox="0 0 24 24"><path d="M6 4h13v16H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z M8 4v16 M11 9h5 M11 13h5"/></symbol>
  <symbol id="ss-tab-seal" viewBox="0 0 24 24"><path d="M5 4h14v16H5z M14 8l-3 8 M10 8l-3 8 M8 11h8 M7 14h8"/></symbol>
  <symbol id="ss-empty-log" viewBox="0 0 24 24"><path d="M7 5H5v16h14V5h-2 M9 3h6v4H9z M8 13l2 2 5-5 M8 18h8"/></symbol>
  <symbol id="ss-empty-search" viewBox="0 0 24 24"><path d="M20 20l-5-5 M10 17a7 7 0 1 0 0-14 7 7 0 0 0 0 14z M7.5 10h5"/></symbol>
  <symbol id="ss-check" viewBox="0 0 24 24"><path d="M5 12l4 4L19 6"/></symbol>
  <symbol id="ss-alert" viewBox="0 0 24 24"><path d="M12 3 2.5 20h19z M12 9v4 M12 16.5h.01"/></symbol>
</svg>
<template id="ss-svg-proto"><svg><defs><pattern><path></path><circle></circle></pattern></defs><g></g><rect></rect><circle></circle><line></line><path></path><text></text><title></title><use></use></svg></template>
"""
