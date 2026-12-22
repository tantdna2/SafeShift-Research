"""Self-contained Vietnamese HTML, CSS, and safe DOM rendering for CT3-M2."""

import base64
from hashlib import sha256
from html import escape
import json

from safeshift.evaluation.ct3_ui_theme import CSS, SVG_MARKUP


JS = r"""'use strict';
const bootstrap = JSON.parse(document.getElementById('ct3-ui-bootstrap').textContent);
const app = document.getElementById('app');
const nav = document.getElementById('nav');
const feedback = document.getElementById('feedback');
const peers = {
  UNQUERIED_PEER: ['unqueried', 'Chưa gọi'],
  PEER_INVALID: ['invalid', 'Lỗi định dạng'],
  PEER_TECHNICAL_ERROR: ['technical', 'Lỗi kỹ thuật'],
  PURCHASED_OUTPUT_MISSING: ['missing', 'Thiếu đầu ra'],
  PEER_NORMAL: ['normal', 'Bình thường'],
  PEER_HAZARD: ['hazard', 'Nguy hiểm']
};
const reasonNames = {
  PURCHASED_ABSTENTION: 'Bắt buộc kiểm tra', PURCHASED_HAZARD: 'Ưu tiên bất đồng',
  HNLO_ACQUISITION: 'Tín hiệu nghi ngờ HNLO', HASH_FILL: 'Lấp đầy suất K'
};
const stateNames = {
  verified: 'Khớp bản ghi', 'model-generated': 'Do mô hình sinh',
  unavailable: 'Chưa có ở nguồn này', conflict: 'Có bất đồng nhãn'
};
const decisionNames = {
  CONFIRM_NORMAL: 'Xác nhận bình thường', ESCALATE_HAZARD_L1: 'Nâng cảnh báo Mức 1',
  ESCALATE_HAZARD_L2: 'Nâng cảnh báo Mức 2', ESCALATE_HAZARD_L3: 'Nâng cảnh báo Mức 3',
  INSUFFICIENT_EVIDENCE: 'Chưa đủ bằng chứng kết luận', DEFER_ADJUDICATION: 'Tạm hoãn phán quyết'
};
const modelNames = {qwen3: 'Qwen3', internvl35: 'InternVL3.5', minicpm: 'MiniCPM'};
const hnloNames = {
  USED_FOR_ACQUISITION_WITHIN_SERIES: 'Dùng để chọn ca trong cùng nguồn',
  USED_FOR_TIEBREAK_WITHIN_SERIES: 'Dùng để phá hòa trong cùng nguồn',
  MISSING_OR_INELIGIBLE: 'Thiếu điểm hoặc ca chưa đủ điều kiện',
  NOT_USED_BY_POLICY: 'Chính sách này chưa dùng tín hiệu'
};
const headNames = {
  NONE: 'Chưa có biên nhận', CLI_SUPPLIED_RECEIPT: 'Biên nhận cung cấp qua dòng lệnh',
  APP_GENERATED_LOCAL_SIDECAR: 'Biên nhận do ứng dụng tạo cùng nhật ký',
  NO_REVIEW_LOG: 'Chưa cấu hình nhật ký',
  UNANCHORED_INTERNAL_CHAIN_ONLY: 'Chuỗi nội bộ chưa có biên nhận đối chiếu',
  EXTERNAL_HEAD_RECEIPT_MATCHED: 'Đầu chuỗi khớp biên nhận'
};
const workspaces = [
  ['tong-quan', 'Tổng quan', 'tab-dashboard'],
  ['hang-doi', 'Hàng đợi', 'tab-queue'],
  ['nhat-ky', 'Nhật ký', 'tab-journal'],
  ['nguon-goc', 'Kiểm chứng', 'tab-seal']
];

const sealMessage = 'Tệp hàng đợi và chuỗi sự kiện đã qua đối chiếu mã băm SHA-256. '
  + 'Dấu hiệu sửa đổi được xử lý tại cổng toàn vẹn, độc lập với bất đồng mô hình. '
  + 'Kết luận an toàn thực địa cần bằng chứng và đánh giá riêng.';
const captureMessage = 'Đưa vào hàng đợi (queue capture) là chọn ca chờ xem xét. '
  + 'Nhãn gốc được giữ nguyên và nguy hiểm thực địa còn cần xác minh.';
const peerSeverity = [
  'PEER_HAZARD:Level01', 'PEER_HAZARD:Level02', 'PEER_HAZARD:Level03',
  'PEER_INVALID', 'PEER_TECHNICAL_ERROR', 'PURCHASED_OUTPUT_MISSING',
  'PEER_NORMAL:Level04', 'UNQUERIED_PEER'
];
const states = ['verified', 'model-generated', 'unavailable', 'conflict'];
const sealKeys = ['file_sha256', 'export_sha256', 'cohort_sha256',
                  'ledger_sha256', 'queue_sha256', 'products_sha256'];
let model = bootstrap.model;
let selectedId = null;
let page = 0;
let sort = ['rank', 1];
let filters = {};
let search = '';
let pageSize = 25;
let busy = false;
let reviewBlocked = false;
let draft = {reviewer_code: 'demo-reviewer', policy_or_rubric_version: 'demo-v1',
             reason_code: 'SYNTHETIC_REVIEW', reviewer_decision: 'DEFER_ADJUDICATION',
             timestamp_utc: ''};
let queueKeys = null;
let activeTab = 'tong-quan';
let quick = 'all';
let fullTable = false;
let techMode = false;
let refreshQueue = null;
let chartId = 0;
let onboardingOpen = true;

function el(tag, value, cls) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (cls) node.className = cls;
  return node;
}
function code(value) { return el('code', value ?? 'null'); }
function badge(value, label = stateNames[value] ?? value, cls = '') {
  const node = el('span', label, ['tag', states.includes(value) ? value : '', cls].join(' ').trim());
  node.title = value;
  return node;
}
function button(label, action, cls, glyph) {
  const node = el('button', label, cls);
  node.type = 'button';
  node.addEventListener('click', action);
  if (glyph) node.prepend(icon(glyph));
  return node;
}
function section(parent, title, id, cls = 'panel', heading = 'h2') {
  const node = el('section', undefined, cls);
  if (id) node.id = id;
  node.append(el(heading, title));
  parent.append(node);
  return node;
}
function notice(title, message, variant = '', urgent = false) {
  const node = el('div', undefined, 'banner ' + variant);
  if (urgent) node.setAttribute('role', 'alert');
  node.append(el('strong', title), el('p', message));
  return node;
}
function details(label, ...children) {
  const node = el('details');
  node.append(el('summary', label), ...children);
  return node;
}
function shortened(value, leading = 10, trailing = 6) {
  if (value == null) return code(value);
  if (value.length <= leading + trailing + 1) return code(value);
  return details(value.slice(0, leading) + '…' + value.slice(-trailing), code(value));
}
function named(names, key) { return names[key] ? [key, names[key]] : key; }
function list(parent, fields) {
  const dl = el('dl');
  for (const [label, value, flag] of fields) {
    const dd = el('dd');
    dd.append(value instanceof Node ? value : code(value));
    if (flag) dd.append(' ', badge(flag));
    dl.append(el('dt', label), dd);
  }
  parent.append(dl);
}
function fieldList(parent, record, flags = {}) {
  list(parent, Object.entries(record).map(([key, value]) => [key, value, flags[key]]));
}
function peerMark(peer) {
  const [variant, description] = peers[peer.state];
  const hue = {normal: 'neutral', hazard: 'danger', unqueried: 'unqueried'}[variant] ?? 'warning';
  const canonical = variant === 'hazard' ? peer.label : variant === 'invalid' ? 'INVALID' : null;
  return aiBadge(description + (variant === 'hazard' ? ' · ' + peer.label : ''), hue,
    variant === 'hazard' ? null : canonical);
}
function ratio(count, total) {
  return count + ' / ' + total + (total === 0 ? ' · tỷ lệ không xác định'
    : ' · ' + new Intl.NumberFormat('vi', {maximumFractionDigits: 1}).format(count * 100 / total) + '%');
}
function svgEl(tagName, attrs = {}) {
  const node = document.getElementById('ss-svg-proto').content.querySelector(tagName).cloneNode(false);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}
function icon(name) {
  const svg = svgEl('svg', {class: 'icon', viewBox: '0 0 24 24', 'aria-hidden': 'true'});
  svg.append(svgEl('use', {href: '#ss-' + name}));
  return svg;
}
function chart(parts, scale, label) {
  const svg = svgEl('svg', {class: 'chart',
    role: 'img', 'aria-label': label + '. ' + parts.map(([name, n]) => name + ' ' + n).join(', ')});
  svg.append(svgEl('rect', {class: 'track', width: '100%', height: '100%', rx: 6}));
  const segments = parts.filter(([, count]) => count > 0);
  let start = 0;
  for (const [index, [, count, series]] of segments.entries()) {
    const length = count * 100 / scale;
    const left = index ? 1.25 : 0;
    const right = index < segments.length - 1 ? 1.25 : 0;
    const geometry = {height: '100%', rx: 6, style:
      'x:calc(' + start + '% + ' + left + 'px);width:max(0px,calc(' + length + '% - ' + (left + right) + 'px))'};
    svg.append(svgEl('rect', {...geometry, class: 'fill series-' + series}));
    if (series === 'overload') {
      const patternId = 'ss-overload-' + ++chartId;
      const defs = svgEl('defs');
      const pattern = svgEl('pattern', {id: patternId, patternUnits: 'userSpaceOnUse', width: 10, height: 10});
      pattern.append(svgEl('path', {d: 'M-2 2l4-4 M0 10L10 0 M8 12l4-4', 'stroke-opacity': '.35'}));
      defs.append(pattern);
      svg.append(defs, svgEl('rect', {...geometry, fill: 'url(#' + patternId + ')'}));
    }
    start += length;
  }
  return svg;
}
function shapeMark(hue) {
  const svg = svgEl('svg', {class: 'swatch', width: 10, height: 10,
    viewBox: '0 0 11 11', 'aria-hidden': 'true'});
  const marks = {
    neutral: ['circle', {cx: 5.5, cy: 5.5, r: 4}],
    danger: ['path', {d: 'M5.5 0.5 10.5 5.5 5.5 10.5 0.5 5.5z'}],
    warning: ['path', {d: 'M5.5 1 10.5 10 0.5 10z'}],
    unqueried: ['circle', {cx: 5.5, cy: 5.5, r: 4, class: 'hollow', 'stroke-dasharray': '2 1.5'}],
    square: ['rect', {x: 1, y: 1, width: 9, height: 9, rx: 2}],
    overload: ['path', {d: 'M3 1h5l2 2v5l-2 2H3L1 8V3z'}]
  };
  svg.append(svgEl(...marks[hue]));
  return svg;
}
function legendMark(series) {
  const hue = ['neutral', 'danger', 'warning', 'unqueried', 'square'][series] ?? 'overload';
  const svg = shapeMark(hue);
  svg.classList.add('series-' + series);
  return svg;
}
function chartLegend(parts, denominator) {
  const legend = el('ul', undefined, 'legend');
  for (const [name, count, series, total = denominator] of parts) {
    const item = el('li');
    item.append(legendMark(series), ' ', name, ' · ', el('strong', ratio(count, total), 'count'));
    legend.append(item);
  }
  return legend;
}
function svgText(parent, value, attrs) {
  const node = svgEl('text', attrs);
  node.textContent = value;
  parent.append(node);
}
function percent(count, total) {
  return total ? new Intl.NumberFormat('vi', {maximumFractionDigits: 1}).format(100 * count / total) + '%' : '—';
}
function ring(parts, total, value, caption, label, compact = false) {
  const svg = svgEl('svg', {viewBox: '0 0 140 140', role: 'img', 'aria-label': label,
    class: compact ? 'progress-ring' : 'priority-donut'});
  const r = compact ? 56 : 54;
  const geometry = {cx: 70, cy: 70, r, 'stroke-width': compact ? 10 : 17, fill: 'none'};
  svg.append(svgEl('circle', {...geometry, class: 'ring-track'}));
  let offset = 0;
  for (const [count, hue] of parts) {
    if (!count || !total) continue;
    const share = 100 * count / total;
    svg.append(svgEl('circle', {...geometry, pathLength: 100, class: 'ring-segment ' + hue,
      transform: 'rotate(-90 70 70)', 'stroke-dasharray': share + ' ' + (100 - share),
      'stroke-dashoffset': -offset}));
    offset += share;
  }
  svgText(svg, value, {x: 70, y: caption ? 71 : 80, class: 'ring-value', 'text-anchor': 'middle'});
  if (caption) svgText(svg, caption, {x: 70, y: 91, class: 'ring-caption', 'text-anchor': 'middle'});
  return svg;
}
function onboarding(area, attention) {
  const hero = el('section', undefined, 'studio-hero');
  const summary = el('div', undefined, 'hero-copy');
  summary.append(el('h2', 'Phát hiện rủi ro mất an toàn lao động mà một mô hình AI đơn lẻ dễ bỏ sót'));
  const guide = el('p', 'Mô hình chính Qwen3 quét diện rộng. SafeShift gọi thêm InternVL3.5 và MiniCPM để kiểm tra chéo khi cần, rồi chọn các ca ưu tiên để con người thẩm định.');
  guide.id = 'quick-start-guide';
  summary.append(guide);
  const actions = el('div', undefined, 'hero-actions');
  const toggle = button('', () => { onboardingOpen = !onboardingOpen; sync(); }, 'hero-link');
  toggle.setAttribute('aria-controls', guide.id);
  function sync() {
    guide.hidden = !onboardingOpen;
    toggle.textContent = onboardingOpen ? 'Thu gọn hướng dẫn' : 'Hiện hướng dẫn';
    toggle.setAttribute('aria-expanded', String(onboardingOpen));
  }
  sync();
  actions.append(button(attention ? 'Thẩm định ngay ' + attention + ' ca cần lưu ý →' : 'Mở danh sách hàng đợi →',
    () => openQueue(attention ? 'attention' : 'all'), 'primary'),
    button('6 câu hỏi hiểu nhanh', () => document.getElementById('help-toggle').click(), 'hero-secondary', 'help'),
    toggle);
  hero.append(summary, actions);
  area.append(hero);
}
function screening(row) {
  const states = peerStates(row);
  if (states.includes('PEER_HAZARD') || row.field_status.case === 'conflict') {
    const hazard = states.includes('PEER_HAZARD');
    const conflict = row.field_status.case === 'conflict';
    const label = hazard && conflict ? 'Bất đồng · Cảnh báo nguy hiểm' : hazard ? 'Cảnh báo nguy hiểm' : 'Bất đồng nhãn';
    return ['danger', label];
  }
  if (quickFilters.failure[1](row)) {
    for (const [state, label] of [
      ['PEER_TECHNICAL_ERROR', 'Lỗi kỹ thuật mô hình'],
      ['PEER_INVALID', 'Lỗi định dạng đầu ra'],
      ['PURCHASED_OUTPUT_MISSING', 'Thiếu đầu ra cần kiểm tra']
    ]) {
      if (states.includes(state)) return ['warning', label];
    }
    return ['warning', 'Ca bắt buộc kiểm tra'];
  }
  const normal = row.cpu_derived.focal.label === 'Level04' && states.includes('PEER_NORMAL')
    && states.every(state => state === 'PEER_NORMAL' || state === 'UNQUERIED_PEER');
  return ['neutral', normal ? 'Đồng thuận dự đoán bình thường' : 'Chưa ghi nhận bất đồng'];
}
function mark(hue, label) {
  const node = el('span', undefined, 'badge screening ' + hue);
  node.dataset.hue = hue;
  node.append(shapeMark(hue));
  if (label) node.append(el('span', label));
  return node;
}
function aiBadge(label, hue, canonical) {
  const node = mark(hue, label);
  if (canonical) node.append(el('span', '· ' + canonical, 'tech-code'));
  return node;
}
function focalBadge(row) {
  const label = row.cpu_derived.focal.label;
  const description = prediction(label);
  const hue = description === 'Nguy hiểm' ? 'danger' : label === 'Level04' ? 'neutral' : 'warning';
  return aiBadge(description + (hue === 'danger' ? ' · ' + label : ''), hue,
    hue === 'danger' ? null : label);
}
function priorityCharts(area) {
  const group = el('div', undefined, 'overview-grid priority-grid');
  const priority = section(group, 'Phân nhóm ưu tiên', '', 'panel');
  const counts = {danger: 0, warning: 0, neutral: 0};
  for (const row of model.cases) counts[screening(row)[0]]++;
  const total = model.verified_cases_n;
  const groups = [
    ['danger', 'AI cảnh báo nguy hiểm / Bất đồng', 'priority-danger'],
    ['warning', 'Lỗi hoặc thiếu đầu ra AI', 'priority-warning'],
    ['neutral', 'Chưa ghi nhận bất đồng', 'priority-neutral']
  ];
  const legend = el('div', undefined, 'donut-legend');
  for (const [hue, label, filter] of groups) {
    const item = button('', () => openQueue(filter), 'donut-filter');
    const marker = mark(hue, '');
    marker.setAttribute('aria-hidden', 'true');
    item.append(marker, el('span', label), el('strong', counts[hue] + ' · ' + percent(counts[hue], total), 'count'));
    legend.append(item);
  }
  const chartBox = el('div', undefined, 'donut-box');
  chartBox.append(ring(groups.map(([hue]) => [counts[hue], hue]), total, total, 'ca hàng đợi',
    groups.map(([hue, label]) => label + ' ' + counts[hue]).join(', ')), legend);
  priority.append(chartBox);
  const matrix = section(group, 'Ma trận đối chiếu dự đoán', 'consensus-matrix', 'panel');
  const view = table(['Ca ưu tiên', 'Qwen3', 'InternVL3.5', 'MiniCPM', 'Kết luận sàng lọc AI'],
    'Ma trận đối chiếu tối đa 5 ca ưu tiên');
  for (const row of model.cases.slice(0, 5)) {
    const choose = () => openQueue('all', {}, row.audit_case_id);
    const entry = button('Ca #' + row.rank, choose, 'case-link');
    const tr = addRow(view.body, [entry, focalBadge(row), peerMark(row.cpu_derived.peers.internvl35),
      peerMark(row.cpu_derived.peers.minicpm), mark(...screening(row))]);
    tr.addEventListener('click', event => { if (event.target !== entry) choose(); });
  }
  matrix.append(view.wrapper);
  if (total > 5) {
    const footer = el('div', undefined, 'controls between matrix-footer');
    footer.append(el('small', 'Đang hiển thị 5 / ' + total + ' ca ưu tiên hàng đầu'),
      button('Xem toàn bộ ' + total + ' ca →', () => openQueue(), 'text-action'));
    matrix.append(footer);
  }
  area.append(group);
}
function reasonColumns(parent) {
  const entries = Object.entries(reasonNames).map(([key, label]) => [key, label, model.reason_counts[key] ?? 0]);
  const max = Math.max(1, ...entries.map(([, , count]) => count));
  const svg = svgEl('svg', {viewBox: '0 0 480 138', class: 'reason-columns',
    role: 'img', 'aria-label': entries.map(([, label, count]) => label + ' ' + count).join(', ')});
  for (const y of [30, 72, 114]) svg.append(svgEl('line', {x1: 4, x2: 476, y1: y, y2: y, class: 'graph-grid'}));
  const controls = el('div', undefined, 'reason-buttons');
  for (const [i, [key, label, count]] of entries.entries()) {
    const x = 60 + 120 * i;
    const h = count * 84 / max;
    svg.append(svgEl('rect', {x: x - 25, y: 114 - h, width: 50, height: h, rx: 4,
      class: 'fill series-' + i}));
    svgText(svg, count + ' · ' + percent(count, model.verified_cases_n),
      {x, y: 107 - h, class: 'graph-label', 'text-anchor': 'middle'});
    const choose = () => openQueue('all', {reason: key});
    const hit = svgEl('rect', {x: x - 58, y: 6, width: 116, height: 108, class: 'column-hit'});
    hit.addEventListener('click', choose);
    svg.append(hit);
    controls.append(button(label, choose, 'reason-filter'));
  }
  parent.append(svg, controls, el('small', captureMessage, 'capture-note'));
}
function capacityGauge(parent) {
  const b = model.budget;
  const w = model.workload;
  const backlog = b.capacity_status === 'OVERLOAD' ? w.mandatory_backlog_n : 0;
  const capacity = [
    ['Ca bắt buộc đã chọn', w.mandatory_selected_n, 0],
    ['Ca chọn theo xếp hạng', b.K_used - w.mandatory_selected_n, 1],
    ['Suất trống', w.unused_review_slots_n, 3]
  ];
  if (backlog) capacity.push(['Tràn ngoài trần K (+' + backlog + ')', backlog, 'overload', w.mandatory_n]);
  const scale = b.K_cap + backlog;
  const threshold = scale ? 4 + 452 * b.K_cap / scale : 4;
  const gauge = svgEl('svg', {viewBox: '0 0 480 60', class: 'capacity-gauge',
    role: 'img', 'aria-label': 'Trần K = ' + b.K_cap + '. ' +
      capacity.map(([name, count]) => name + ': ' + count).join(', ')});
  const bar = chart(capacity, scale, 'Công suất người thẩm định');
  for (const [key, value] of Object.entries({class: 'chart gauge-bar', x: 4, y: 27, width: 452, height: 20,
    'aria-hidden': 'true'})) bar.setAttribute(key, value);
  gauge.append(bar, svgEl('line', {x1: threshold, x2: threshold, y1: 19, y2: 58, class: 'threshold'}));
  svgText(gauge, 'Trần K = ' + b.K_cap,
    {x: threshold, y: 15, 'text-anchor': threshold < 100 ? 'start' : 'end', class: 'graph-label'});
  parent.append(gauge, chartLegend(capacity, b.K_cap));
  if (backlog) parent.append(notice('Vượt công suất thẩm định',
    backlog + ' ca bắt buộc nằm ngoài trần K. Kiểm tra lại công suất trước khi lập lịch.', 'warning', true));
  const calls = [['Qwen3', model.model_calls.qwen3, 0], ['InternVL3.5', model.model_calls.internvl35, 1],
    ['MiniCPM', model.model_calls.minicpm, 2], ['Tiết kiệm chưa gọi', b.M_cap - b.M_used, 3]];
  parent.append(el('h3', 'Ngân sách lượt gọi mô hình AI · ' + b.M_used + ' / ' + b.M_cap),
    chart(calls, b.M_cap, 'Phân bổ lượt gọi mô hình'), chartLegend(calls, b.M_cap));
}
function dashboard(area, attention) {
  onboarding(area, attention.count);
  const total = model.verified_cases_n;
  const b = model.budget;
  const flow = el('ol', undefined, 'studio-flow');
  const steps = [
    ['Quét và đối chiếu AI', b.M_used + ' / ' + b.M_cap + ' lượt gọi AI', 'Qwen3 · InternVL3.5 · MiniCPM', 'M'],
    ['Chọn ca ưu tiên', total + ' / ' + b.K_cap + ' ca chờ thẩm định', attention.count + ' ca cần lưu ý', 'K'],
    ['Con người thẩm định', model.reviewed_cases_n + ' / ' + total + ' ca đã duyệt',
      model.review_events_n + ' sự kiện trong nhật ký', '']
  ];
  for (const [i, [label, value, note, key]] of steps.entries()) {
    const step = el('li');
    const copy = el('div');
    const name = el('h3', label);
    if (key) name.append(el('span', key, 'tech-code'));
    copy.append(name, el('strong', value), el('small', note));
    step.append(el('span', i + 1, 'step-number'), copy);
    if (i === 2) step.append(ring([[model.reviewed_cases_n, 'progress']], total,
      percent(model.reviewed_cases_n, total), '', 'Tiến độ duyệt ' + value, true));
    flow.append(step);
  }
  area.append(flow);
  priorityCharts(area);
  const analysis = el('div', undefined, 'overview-grid analysis-grid');
  reasonColumns(section(analysis, 'Vì sao ca được đưa vào hàng đợi?', '', 'panel'));
  capacityGauge(section(analysis, 'Công suất người thẩm định', '', 'panel stack'));
  area.append(analysis);
}
function select(options, value, change) {
  const node = el('select');
  for (const option of options) {
    const [key, label] = Array.isArray(option) ? option : [option, option];
    const item = el('option', label);
    item.value = key;
    node.append(item);
  }
  node.value = value;
  node.addEventListener('change', () => change(node.value));
  return node;
}
function labeled(label, field) {
  const node = el('label', label);
  node.append(field);
  return node;
}
function reviewCount(row) { return row.human_reviewer_decisions.length; }
function isPeerColumn(key) { return key === 'internvl35' || key === 'minicpm'; }
function column(row, key) {
  if (key === 'review') return reviewCount(row);
  if (key === 'case_flag') return row.field_status.case;
  if (key === 'focal') return row.cpu_derived.focal.label ?? 'null';
  if (isPeerColumn(key)) {
    const {state, label} = row.cpu_derived.peers[key];
    const severityKey = state === 'PEER_HAZARD' || state === 'PEER_NORMAL'
      ? state + ':' + label : state;
    return peerSeverity.indexOf(severityKey);
  }
  return row[key];
}
function filterValue(row, key) {
  if (isPeerColumn(key)) return row.cpu_derived.peers[key].state;
  if (key === 'review') return Math.min(2, reviewCount(row));
  return column(row, key);
}
const quickFilters = {
  all: ['Tất cả', () => true],
  attention: ['Cần lưu ý', needsAttention],
  hazard: ['Cảnh báo nguy hiểm', row => peerStates(row).includes('PEER_HAZARD')],
  failure: ['Lỗi / Thiếu đầu ra', row => row.reason === 'PURCHASED_ABSTENTION'
    || peerStates(row).some(state => ['PEER_INVALID', 'PEER_TECHNICAL_ERROR', 'PURCHASED_OUTPUT_MISSING'].includes(state))],
  conflict: ['Có bất đồng nhãn', row => row.field_status.case === 'conflict'],
  pending: ['Chưa duyệt', row => !reviewCount(row)],
  'priority-danger': ['Cảnh báo hoặc bất đồng', row => screening(row)[0] === 'danger'],
  'priority-warning': ['Lỗi hoặc thiếu đầu ra', row => screening(row)[0] === 'warning'],
  'priority-neutral': ['Chưa ghi nhận bất đồng', row => screening(row)[0] === 'neutral']
};
function peerStates(row) { return Object.values(row.cpu_derived.peers).map(peer => peer.state); }
function needsAttention(row) {
  return ['conflict', 'failure', 'hazard'].some(key => quickFilters[key][1](row));
}
function attentionSummary(total) {
  const groups = [
    ['conflict', 'ca bất đồng nhãn (conflict)'],
    ['failure', 'ca lỗi hoặc thiếu đầu ra mô hình đối chiếu / bắt buộc kiểm tra'],
    ['hazard', 'ca có mô hình đối chiếu cảnh báo nguy hiểm']
  ];
  const counts = {conflict: 0, failure: 0, hazard: 0};
  for (const row of model.cases) {
    const match = groups.find(([key]) => quickFilters[key][1](row));
    if (match) counts[match[0]]++;
  }
  const count = counts.conflict + counts.failure + counts.hazard;
  const detail = groups.filter(([key]) => counts[key]).map(([key, label]) => counts[key] + ' ' + label).join(', ');
  return {count, detail: count ? detail + '.' : 'Chưa có bất đồng, cảnh báo hoặc lỗi cần xem xét.',
    chip: count + '/' + total + ' cần lưu ý'};
}
function openQueue(filter = 'all', advanced = {}, id = null) {
  filters = advanced; quick = filter; search = ''; page = 0;
  if (id) {
    fullTable = false;
    selectedId = id;
    const index = filtered().findIndex(row => row.audit_case_id === id);
    page = pageSize ? Math.max(0, Math.floor(index / pageSize)) : 0;
  }
  const alreadyOpen = activeTab === 'hang-doi';
  activate('hang-doi', true, !id);
  if (alreadyOpen) refreshQueue?.();
  if (id) document.getElementById('case-heading')?.focus();
}
function emptyState(glyph, title, description, action) {
  const node = el('div', undefined, 'empty');
  node.append(icon(glyph), el('h3', title), el('p', description), action);
  return node;
}
function filtered() {
  const query = search.trim().toLowerCase();
  const [key, direction] = sort;
  const result = model.cases.filter(row => {
    const searchable = [row.rank, row.audit_case_id, row.reason, reasonNames[row.reason],
      ...row.human_reviewer_decisions.flatMap(event => [event.reviewer_code, event.reviewer_decision,
        decisionNames[event.reviewer_decision]])];
    return searchable.some(value => String(value).toLowerCase().includes(query))
      && quickFilters[quick][1](row) && Object.entries(filters).every(([filter, value]) =>
        !value || String(filterValue(row, filter)) === value);
  });
  return result.sort((a, b) => {
    const av = column(a, key), bv = column(b, key);
    return (av < bv ? -direction : av > bv ? direction : 0) || a.rank - b.rank;
  });
}
function table(headers, ariaLabel) {
  const wrapper = el('div', undefined, 'table-scroll');
  wrapper.tabIndex = 0;
  wrapper.setAttribute('role', 'region');
  wrapper.setAttribute('aria-label', ariaLabel);
  const node = el('table');
  const head = el('thead'), row = el('tr'), body = el('tbody');
  for (const header of headers) {
    const th = el('th');
    th.scope = 'col';
    th.append(header);
    row.append(th);
  }
  head.append(row);
  node.append(head, body);
  wrapper.append(node);
  return {wrapper, body, headers: [...row.cells]};
}
function addRow(body, cells) {
  const row = el('tr');
  for (const value of cells) {
    const td = el('td');
    td.append(value);
    row.append(td);
  }
  body.append(row);
  return row;
}
function focalMark(row) {
  const {label, source_kind} = row.cpu_derived.focal;
  const cell = el('div');
  const flag = row.field_status.cpu_derived.focal.label;
  cell.append(badge(label), ' · ', code(source_kind), ' · ', badge(flag));
  return cell;
}
function prediction(label) {
  if (label === 'Level04') return 'Bình thường';
  if (['Level01', 'Level02', 'Level03'].includes(label)) return 'Nguy hiểm';
  return label === 'INVALID' ? 'Lỗi định dạng' : 'Chưa có nhãn';
}
function queue(panel) {
  const tools = el('div', undefined, 'panel queue-tools stack');
  const layout = el('div', undefined, 'layout');
  const area = el('div', undefined, 'panel queue-area stack');
  const detail = el('section', undefined, 'panel drawer stack');
  detail.id = 'ho-so';
  detail.setAttribute('aria-labelledby', 'case-heading');
  layout.append(area, detail);
  panel.append(tools, layout);

  const actions = el('div', undefined, 'controls');
  const searchBox = el('input', undefined, 'search');
  searchBox.type = 'search';
  searchBox.placeholder = 'Tìm hạng, mã ca, lý do hoặc quyết định…';
  searchBox.setAttribute('aria-label', 'Tìm kiếm ca (/)');
  searchBox.addEventListener('input', () => { search = searchBox.value; page = 0; refresh(); });
  const advanced = button('Bộ lọc chi tiết', () => {
    filterGrid.hidden = !filterGrid.hidden;
    advanced.setAttribute('aria-expanded', String(!filterGrid.hidden));
  });
  advanced.setAttribute('aria-expanded', 'false');
  const toggle = button('', () => { fullTable = !fullTable; refresh(); }, 'view-toggle');
  toggle.setAttribute('aria-controls', 'queue-layout');
  layout.id = 'queue-layout';
  const reset = button('Đặt lại bộ lọc', () => {
    filters = {}; search = ''; quick = 'all'; page = 0; refresh();
  });
  actions.append(searchBox, advanced, reset, toggle);
  const chips = el('div', undefined, 'controls');
  chips.setAttribute('role', 'group');
  chips.setAttribute('aria-label', 'Lọc nhanh');
  const chipButtons = Object.entries(quickFilters).filter(([key]) => !key.startsWith('priority-')).map(([key, [label]]) => {
    const chip = button(label, () => { quick = key; page = 0; refresh(); }, 'chip');
    chips.append(chip);
    return [key, chip];
  });
  const filterGrid = el('div', undefined, 'filters');
  const definitions = [
    ['reason', 'Lý do', model.reasons.map(key => named(reasonNames, key))],
    ['case_flag', 'Đối chiếu nhãn', [['conflict', 'Có bất đồng nhãn'], ['verified', 'Chưa ghi nhận bất đồng']]],
    ['internvl35', 'InternVL3.5', Object.entries(peers).map(([key, value]) => [key, value[1]])],
    ['minicpm', 'MiniCPM', Object.entries(peers).map(([key, value]) => [key, value[1]])],
    ['hnlo_state', 'Tín hiệu HNLO', model.hnlo_states.map(key => named(hnloNames, key))],
    ['review', 'Số lượt duyệt', [['0', 'Chưa duyệt'], ['1', '1 lượt duyệt'], ['2', 'Từ 2 lượt']]]
  ];
  const filterNodes = definitions.map(([key, label, choices]) => {
    const control = select([['', 'Tất cả'], ...choices], filters[key] ?? '', value => {
      filters[key] = value; page = 0; refresh();
    });
    filterGrid.append(labeled(label, control));
    return [key, control];
  });
  advanced.setAttribute('aria-controls', 'queue-filters');
  filterGrid.id = 'queue-filters';
  tools.append(actions, chips, filterGrid);
  filterGrid.hidden = true;

  const columns = [['rank', 'Hạng'], ['audit_case_id', 'Mã ca'], ['reason', 'Lý do vào hàng'],
    ['focal', 'Focal (Qwen3)'], ['internvl35', 'InternVL3.5'], ['minicpm', 'MiniCPM'],
    ['case_flag', 'Đối chiếu nhãn'], ['review', 'Trạng thái duyệt']];
  const sortButtons = columns.map(([key, label]) => button(label, () => {
    sort = [key, sort[0] === key ? -sort[1] : 1]; page = 0; refresh();
  }));
  const display = table(sortButtons, 'Hàng đợi kiểm tra');
  display.wrapper.classList.add('queue-table');
  const pager = el('div', undefined, 'queue-pager');
  const prev = button('Trang trước', () => { page--; refresh(); });
  const next = button('Trang sau', () => { page++; refresh(); });
  const count = el('span');
  count.setAttribute('aria-live', 'polite');
  const sizePicker = select(['25', '50', ['0', 'Tất cả']], String(pageSize),
    value => { pageSize = Number(value); page = 0; refresh(); });
  sizePicker.setAttribute('aria-label', 'Ca mỗi trang');
  sizePicker.title = 'Ca mỗi trang';
  pager.append(count, sizePicker, prev, next);
  const stream = el('div', undefined, 'case-stream');
  stream.setAttribute('aria-label', 'Dòng ca ưu tiên');
  const activeFilter = el('span', undefined, 'filter-indicator');
  chips.append(activeFilter);
  const empty = emptyState('empty-search', 'Không tìm thấy ca phù hợp', 'Thử bỏ điều kiện lọc hoặc đổi từ khóa.',
    button('Xóa bộ lọc để xem toàn bộ ca', () => { reset.click(); searchBox.focus(); }));
  area.append(el('h2', 'Ca ưu tiên'), pager, display.wrapper, stream, empty);

  let rows = [];
  let focusButtons = new Map();
  function showCase(id) {
    fullTable = false;
    refresh(id);
    detail.querySelector('h2')?.focus();
  }
  function move(step, fromDetail = false) {
    const index = rows.findIndex(row => row.audit_case_id === selectedId) + step;
    if (!rows[index]) return;
    page = Math.floor(index / (pageSize || rows.length));
    refresh(rows[index].audit_case_id);
    if (fromDetail) {
      const direction = detail.querySelector(step < 0 ? '.previous-case' : '.next-case');
      (direction.disabled ? detail.querySelector('h2') : direction).focus();
    } else focusButtons.get(selectedId)?.focus();
  }
  function refresh(preferred = selectedId) {
    rows = filtered();
    const size = pageSize || rows.length || 1;
    const pages = Math.ceil(rows.length / size);
    page = Math.max(0, Math.min(page, pages - 1));
    const visible = rows.slice(page * size, (page + 1) * size);
    const active = visible.find(row => row.audit_case_id === preferred) ?? visible[0];
    selectedId = active?.audit_case_id ?? null;
    searchBox.value = search;
    chipButtons.forEach(([key, chip]) => chip.setAttribute('aria-pressed', String(quick === key)));
    filterNodes.forEach(([key, control]) => { control.value = filters[key] ?? ''; });
    prev.disabled = page <= 0;
    next.disabled = page + 1 >= pages;
    prev.title = prev.disabled ? 'Đang ở trang đầu' : '';
    next.title = next.disabled ? 'Đang ở trang cuối' : '';
    count.textContent = rows.length + ' ca · Trang ' + (pages ? page + 1 : 0) + '/' + pages;
    empty.hidden = Boolean(active);
    display.wrapper.hidden = !active || !fullTable;
    stream.hidden = !active || fullTable;
    detail.hidden = !active || fullTable;
    layout.classList.toggle('full-table', fullTable || !active);
    toggle.textContent = fullTable ? 'Bàn chia đôi' : 'Bảng rộng 8 cột';
    toggle.setAttribute('aria-pressed', String(fullTable));
    const customFilter = quick.startsWith('priority-') ? quickFilters[quick][0] : '';
    const activeLabels = [customFilter, ...filterNodes.filter(([key]) => filters[key])
      .map(([, control]) => control.selectedOptions[0]?.textContent)].filter(Boolean);
    activeFilter.textContent = activeLabels.join(' · ');
    activeFilter.hidden = !activeLabels.length;
    columns.forEach(([key, label], index) => {
      const activeSort = sort[0] === key;
      display.headers[index].setAttribute('aria-sort', activeSort ?
        (sort[1] > 0 ? 'ascending' : 'descending') : 'none');
      sortButtons[index].textContent = label + (activeSort ? (sort[1] > 0 ? ' ↑' : ' ↓') : '');
    });
    display.body.replaceChildren();
    stream.replaceChildren();
    focusButtons = new Map();
    for (const row of visible) {
      const id = row.audit_case_id;
      const choose = () => showCase(id);
      const selected = id === selectedId;
      const reviews = reviewCount(row);
      const reviewLabel = el('small', undefined, 'review-status');
      if (reviews) reviewLabel.append(icon('check'), 'Đã duyệt (' + reviews + ')');
      else reviewLabel.textContent = 'Chưa duyệt';
      if (fullTable) {
        const selectCase = button(String(row.rank), choose, 'numeric case-link');
        selectCase.setAttribute('aria-label', 'Mở hồ sơ ca hạng ' + row.rank);
        selectCase.tabIndex = selected ? 0 : -1;
        focusButtons.set(id, selectCase);
        const shortID = code(id.slice(0, 8) + '…');
        const tr = addRow(display.body, [selectCase, shortID, reasonNames[row.reason], focalBadge(row),
          peerMark(row.cpu_derived.peers.internvl35), peerMark(row.cpu_derived.peers.minicpm),
          row.field_status.case === 'conflict' ? mark('danger', 'Có bất đồng nhãn')
            : mark('neutral', 'Chưa ghi nhận bất đồng'), reviewLabel]);
        tr.setAttribute('aria-selected', String(selected));
        tr.addEventListener('click', event => { if (event.target !== selectCase) choose(); });
      } else {
        const card = button('', choose, 'stream-card');
        card.setAttribute('aria-pressed', String(selected));
        card.tabIndex = selected ? 0 : -1;
        const head = el('span', undefined, 'stream-head');
        head.append(el('span', '#' + row.rank, 'stream-rank'), el('strong', 'Ca ưu tiên #' + row.rank),
          reviewLabel);
        const marks = el('span', undefined, 'stream-models');
        const outcomes = [focalBadge(row), peerMark(row.cpu_derived.peers.internvl35),
          peerMark(row.cpu_derived.peers.minicpm)];
        for (const [i, name] of ['Qwen3', 'InternVL', 'MiniCPM'].entries()) {
          const status = outcomes[i];
          const item = el('span', undefined, 'model-mini');
          const hue = status.dataset.hue;
          item.append(shapeMark(hue), name);
          item.setAttribute('aria-label', name + ': ' + status.children[1].textContent);
          item.dataset.hue = hue;
          marks.append(item);
        }
        card.append(head, mark(...screening(row)), marks, el('span', id.slice(0, 8) + '…', 'tech-code'));
        stream.append(card);
        focusButtons.set(id, card);
      }
    }
    if (active && activeTab === 'hang-doi' && !detail.hidden) {
      const index = rows.indexOf(active);
      renderDetail(detail, active, {move, index, total: rows.length});
    } else detail.replaceChildren();
  }
  queueKeys = (event, target) => {
    if (event.key === '/' && !target?.closest('input, select, textarea, [contenteditable]')) {
      event.preventDefault(); searchBox.focus(); return;
    }
    if (event.key === 'Escape' && target === searchBox) {
      event.preventDefault(); (focusButtons.get(selectedId) ?? reset).focus();
    }
    if (['ArrowUp', 'ArrowDown'].includes(event.key) &&
        target?.closest('.queue-table, .case-stream, .drawer-head')) {
      event.preventDefault();
      move(event.key === 'ArrowDown' ? 1 : -1, detail.contains(target));
    }
  };
  refreshQueue = () => refresh();
  refresh();
}
function eventsTable(parent, events, compact = false) {
  if (!events.length) { parent.append(el('p', 'Chưa có sự kiện duyệt.', 'muted')); return; }
  if (compact) {
    const history = el('ol', undefined, 'review-history');
    for (const event of events) {
      const item = el('li');
      const fields = el('div');
      fieldList(fields, event);
      item.append(details(decisionNames[event.reviewer_decision] + ' · ' + event.timestamp_utc, fields));
      history.append(item);
    }
    parent.append(history);
    return;
  }
  const view = table(['Lượt', 'Ca thẩm định', 'Quyết định', 'Người duyệt & Rubric',
    'Thời điểm UTC', 'Liên kết chuỗi băm'], 'Chuỗi sự kiện duyệt');
  view.wrapper.classList.add('events-table');
  const ranks = new Map(model.cases.map(row => [row.audit_case_id, row.rank]));
  for (const event of events) {
    const rank = ranks.get(event.audit_case_id);
    const auditCase = el('div', undefined, 'event-case');
    if (rank !== undefined) auditCase.append(el('strong', 'Ca #' + rank));
    auditCase.append(shortened(event.audit_case_id, 8, 4));
    const reviewer = el('div');
    reviewer.append(code(event.reviewer_code), ' · ', code(event.policy_or_rubric_version));
    const links = el('dl', undefined, 'event-links');
    for (const [label, value] of [
      ['Mã lý do', code(event.reason_code)],
      ['Mã băm bằng chứng', shortened(event.evidence_snapshot_sha256)],
      ['Mã băm sự kiện trước', shortened(event.prev_event_sha256)],
      ['Mã băm sự kiện', shortened(event.event_sha256)]
    ]) {
      const data = el('dd');
      data.append(value);
      links.append(el('dt', label), data);
    }
    addRow(view.body, [code(event.sequence), auditCase,
      badge(event.reviewer_decision, decisionNames[event.reviewer_decision]), reviewer,
      code(event.timestamp_utc), details('Mã lý do & 3 mã băm', links)]);
  }
  parent.append(view.wrapper);
}
function comparison(parent, row) {
  const {peers: values} = row.cpu_derived;
  const area = section(parent, 'So sánh nhanh ba mô hình', '', 'stack ai-zone', 'h3');
  const matrix = el('div', undefined, 'matrix');
  const key = row.hnlo_state;
  const hnlo = hnloNames[key];
  const focalResult = focalBadge(row);
  const focalCard = el('div', undefined, 'model-card ' + focalResult.dataset.hue);
  focalCard.append(el('strong', 'Qwen3 · Mô hình chính'), focalResult, el('small', 'Lượt quét chính'),
    el('span', 'Focal', 'tech-code'));
  matrix.append(focalCard);
  for (const [index, [peerKey, value]] of Object.entries(values).entries()) {
    const result = peerMark(value);
    const card = el('div', undefined, 'model-card ' + result.dataset.hue);
    const phase = value.phase ? 'Giai đoạn ' + (value.phase === 'STAGE1' ? '1' : '2')
      : 'Chưa gọi · Tiết kiệm ngân sách';
    card.append(el('strong', modelNames[peerKey] + ' · Đối chiếu ' + (index + 1)), result, el('small', phase),
      el('span', 'Peer · ' + value.state, 'tech-code'));
    matrix.append(card);
  }
  area.append(matrix, el('small', 'Tín hiệu ưu tiên HNLO · ' + hnlo));
}
function caseExplanation(row) {
  const {focal, peers: values} = row.cpu_derived;
  const predictions = Object.entries(values).map(([key, peer]) => {
    const name = modelNames[key];
    return name + ' ' + ({
      PEER_HAZARD: 'báo nguy hiểm', PEER_NORMAL: 'dự đoán bình thường',
      UNQUERIED_PEER: 'chưa được gọi', PURCHASED_OUTPUT_MISSING: 'thiếu đầu ra',
      PEER_INVALID: 'trả đầu ra sai định dạng', PEER_TECHNICAL_ERROR: 'gặp lỗi kỹ thuật'
    }[peer.state]);
  });
  const reason = {
    PURCHASED_ABSTENTION: 'Ca thuộc nhóm phải kiểm tra vì lượt gọi đối chiếu thiếu kết quả dùng được.',
    PURCHASED_HAZARD: 'Tín hiệu nguy hiểm từ mô hình đối chiếu làm tăng ưu tiên của ca.',
    HNLO_ACQUISITION: 'Tín hiệu nghi ngờ được dùng khi chọn ca.',
    HASH_FILL: 'Ca được chọn theo quy tắc lấp đầy suất thẩm định còn lại.'
  }[row.reason];
  const alignment = row.field_status.case === 'conflict' ? ' Hồ sơ có bất đồng nhãn.' : '';
  const hnlo = row.reason === 'HNLO_ACQUISITION' ? ' ' + hnloNames[row.hnlo_state] + '.' : '';
  return 'Qwen3 ' + (focal.label ? 'dự đoán ' + prediction(focal.label).toLocaleLowerCase('vi')
    : 'chưa có nhãn dùng được') + '. ' + predictions.join(', ') + '. ' + reason + alignment + hnlo;
}
function evidence(parent, row) {
  const flags = row.field_status;
  const area = section(parent, 'Hồ sơ bằng chứng', '', 'stack tier', 'h3');
  const original = el('div');
  fieldList(original, row.original_execution, flags.original_execution);
  const {focal, peers: values, ...lineage} = row.cpu_derived;
  const derived = el('div');
  fieldList(derived, lineage, flags.cpu_derived);
  list(derived, [['Qwen3', focalMark(row)], ['HNLO', row.hnlo_state, flags.hnlo_state],
    ['hnlo_cross_series_pooled', String(model.hnlo_cross_series_pooled)],
    ['evidence_snapshot_sha256', row.evidence_snapshot_sha256]]);
  for (const [peer, value] of Object.entries(values)) {
    derived.append(el('h3', modelNames[peer]));
    fieldList(derived, value, flags.cpu_derived.peers[peer]);
  }
  const chain = el('div');
  eventsTable(chain, row.human_reviewer_decisions);
  const tiers = [
    ['Tầng 1 · Thực thi gốc', row.original_execution.status === null
      ? 'Nguồn này chưa có dấu vết thực thi theo ca.'
      : 'Thông tin lượt chạy, cấu hình và đầu ra gốc.', original],
    ['Tầng 2 · Dẫn xuất & Xếp hàng CPU', 'Dấu vết tạo nhãn và đưa ca vào hàng đợi.', derived],
    ['Tầng 3 · Chuỗi băm sự kiện', reviewCount(row)
      ? reviewCount(row) + ' sự kiện gắn với bản chụp bằng chứng của ca.' : 'Ca này chưa có sự kiện duyệt.', chain]
  ];
  for (const [index, [title, description, fields]] of tiers.entries()) {
    const tier = details(title, el('p', description), fields);
    if (index === 1) tier.insertBefore(el('p', '0 ảnh mở · 0 bounding box/polygon · 0 rationale AI', 'muted'), fields);
    area.append(tier);
  }
}
function renderDetail(parent, row, navigation) {
  const head = el('div', undefined, 'drawer-head stack');
  const top = el('div', undefined, 'controls between');
  const title = el('h2', 'Hồ sơ ca #' + row.rank);
  title.tabIndex = -1;
  title.id = 'case-heading';
  const before = button('← Ca trước', () => navigation.move(-1, true), 'previous-case');
  const after = button('Ca sau →', () => navigation.move(1, true), 'next-case');
  before.disabled = navigation.index === 0;
  after.disabled = navigation.index === navigation.total - 1;
  before.title = before.disabled ? 'Đang ở ca đầu trong bộ lọc' : '';
  after.title = after.disabled ? 'Đang ở ca cuối trong bộ lọc' : '';
  const context = el('div', undefined, 'controls between');
  const explanation = el('strong', reasonNames[row.reason]);
  explanation.title = row.reason;
  context.append(explanation, el('span', row.reason + ' · field_status: ' + row.field_status.case + ' · ' +
    row.audit_case_id.slice(0, 10) + '…', 'tech-code'));
  const navButtons = el('div', undefined, 'controls');
  navButtons.append(before, after);
  top.append(title, navButtons);
  head.append(top, context);
  parent.replaceChildren(head);
  parent.append(notice('Vì sao ca này cần người thẩm định?', caseExplanation(row), 'case-explanation'));
  comparison(parent, row);
  const reviewed = el('section', undefined, 'human-zone stack');
  const headHuman = el('div', undefined, 'controls between');
  const reviews = reviewCount(row);
  const conflict = row.field_status.human_reviewer_decisions === 'conflict';
  headHuman.append(el('h3', 'Quyết định của người kiểm tra'),
    el('span', reviews ? reviews + ' lượt duyệt' : 'Chưa duyệt', 'badge'),
    ...(conflict ? [mark('warning', 'Nhiều phán quyết khác nhau')] : []));
  reviewed.append(headHuman);
  if (reviews) {
    const history = el('div');
    eventsTable(history, row.human_reviewer_decisions, true);
    reviewed.append(details('Xem lịch sử thẩm định', history));
  }
  parent.append(reviewed);
  if (!model.allow_write || reviewBlocked) {
    let reason = 'Phiên được cấu hình chỉ đọc.';
    if (reviewBlocked) reason = 'Tạm khóa ghi. Hãy xác minh trạng thái nhật ký trước khi thao tác tiếp.';
    if (model.data_mode === 'INTERNAL_CUSTODY_READONLY') reason = 'Hồ sơ lưu ký nội bộ khóa ghi quyết định duyệt.';
    if (model.runtime_mode === 'STATIC_SNAPSHOT_OFFLINE') reason = 'Bản chụp tĩnh ngoại tuyến chỉ dùng để tra cứu. Khởi chạy máy chủ cục bộ trên dữ liệu tổng hợp để thử ghi quyết định.';
    reviewed.append(el('p', reason, 'read-only-note'));
  } else reviewForm(reviewed, row.audit_case_id);
  evidence(parent, row);
}
function reviewForm(parent, id) {
  if (!draft.timestamp_utc) draft.timestamp_utc = new Date().toISOString();
  const form = el('form', undefined, 'review-form stack');
  form.noValidate = true;
  form.setAttribute('aria-label', 'Ghi quyết định duyệt thử nghiệm');
  const choices = el('div', undefined, 'decision-grid');
  choices.setAttribute('role', 'radiogroup');
  choices.setAttribute('aria-label', 'Chọn quyết định');
  const descriptions = {
    CONFIRM_NORMAL: ['check', 'Ghi nhận ca bình thường'],
    ESCALATE_HAZARD_L1: ['alert', 'Nguy hiểm cao nhất'],
    ESCALATE_HAZARD_L2: ['alert', 'Nguy hiểm mức 2'],
    ESCALATE_HAZARD_L3: ['alert', 'Nguy hiểm mức 3'],
    INSUFFICIENT_EVIDENCE: ['help', 'Cần thêm bằng chứng'],
    DEFER_ADJUDICATION: ['tab-journal', 'Xem xét vào lượt sau']
  };
  for (const key of model.review_choices) {
    const [glyph, description] = descriptions[key];
    const radio = el('input');
    radio.type = 'radio';
    radio.name = 'reviewer_decision';
    radio.value = key;
    radio.checked = key === draft.reviewer_decision;
    radio.addEventListener('change', () => { if (radio.checked) draft.reviewer_decision = key; });
    const card = el('label', undefined, 'decision-card');
    const copy = el('span');
    copy.append(el('strong', decisionNames[key]), el('small', description));
    card.append(radio, icon(glyph), copy);
    choices.append(card);
  }
  const fields = el('div', undefined, 'filters session-fields');
  const metaText = () => 'Phiên thử nghiệm: ' + draft.reviewer_code + ' · Rubric ' +
    draft.policy_or_rubric_version + ' · Giờ UTC tự động (Tùy chỉnh)';
  const sessionDetails = details(metaText(), fields);
  sessionDetails.className = 'session-meta';
  form.append(choices, sessionDetails);
  const inputs = [
    ['reviewer_code', 'Mã người duyệt'], ['policy_or_rubric_version', 'Phiên bản rubric'],
    ['reason_code', 'Mã lý do'], ['timestamp_utc', 'Thời điểm ISO-8601 UTC']
  ];
  const timestampError = el('span', '', 'field-error');
  timestampError.id = 'timestamp-error';
  timestampError.setAttribute('role', 'alert');
  for (const [key, label] of inputs) {
    const input = el('input');
    input.required = true;
    input.name = key;
    input.maxLength = 96;
    input.value = draft[key];
    const field = labeled(label, input);
    if (key === 'timestamp_utc') {
      input.placeholder = '2026-12-07T10:30:00Z';
      input.setAttribute('aria-describedby', timestampError.id);
      field.append(timestampError);
    }
    input.addEventListener('input', () => {
      draft[key] = input.value;
      sessionDetails.firstElementChild.textContent = metaText();
      input.removeAttribute('aria-invalid');
      fieldError.textContent = '';
      if (key === 'timestamp_utc') clearTimestampError();
    });
    const fieldError = key === 'timestamp_utc' ? timestampError : el('span', '', 'field-error');
    if (key !== 'timestamp_utc') {
      fieldError.id = key + '-error';
      fieldError.setAttribute('role', 'alert');
      field.append(fieldError);
      input.setAttribute('aria-describedby', fieldError.id);
    }
    fields.append(field);
  }
  const timestamp = form.elements.namedItem('timestamp_utc');
  function clearTimestampError() {
    timestampError.textContent = '';
    timestamp.removeAttribute('aria-invalid');
  }
  const submit = el('button', 'Ghi quyết định vào nhật ký', 'primary');
  submit.id = 'submit-review';
  submit.type = 'submit';
  submit.dataset.request = '';
  submit.disabled = busy;
  fields.append(button('Cập nhật giờ UTC', () => {
    draft.timestamp_utc = new Date().toISOString();
    timestamp.value = draft.timestamp_utc;
    clearTimestampError();
  }));
  form.append(submit);
  form.addEventListener('submit', event => {
    event.preventDefault();
    const missing = [...form.querySelectorAll('input[required]')].find(input => !input.value.trim());
    if (missing) {
      sessionDetails.open = true;
      missing.setAttribute('aria-invalid', 'true');
      document.getElementById(missing.getAttribute('aria-describedby')).textContent = 'Vui lòng điền trường này.';
      missing.focus();
      return;
    }
    const value = timestamp.value.trim();
    const validShape = /^\d{4}-\d{2}-\d{2}T(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d{1,6})?(?:Z|\+00:00)$/.test(value);
    const instant = validShape ? new Date(value) : null;
    if (!instant || !Number.isFinite(instant.getTime()) ||
        instant.toISOString().slice(0, 10) !== value.slice(0, 10) || value.startsWith('0000-')) {
      sessionDetails.open = true;
      timestamp.setAttribute('aria-invalid', 'true');
      timestampError.textContent = 'Vui lòng nhập thời điểm UTC hợp lệ (ví dụ 2026-12-07T10:30:00Z) hoặc bấm Cập nhật giờ UTC.';
      timestamp.focus();
      return;
    }
    clearTimestampError();
    draft.timestamp_utc = value;
    request('/api/append-decision', {...draft, audit_case_id: id});
  });
  parent.append(form);
}
function liveActions(parent, verifyOnly = false, suffix = '') {
  if (model.runtime_mode !== 'LOOPBACK_LIVE') return;
  const actions = [
    ['verify', verifyOnly ? 'Xác minh lại trên đĩa' : 'Kiểm tra lại trên đĩa', 'verify']
  ];
  if (!verifyOnly && model.allow_export) actions.push(['export-bundle', 'Xuất gói báo cáo tĩnh', 'export']);
  for (const [route, label, glyph] of actions) {
    const control = button(label, () => request('/api/' + route), '', glyph);
    control.id = route + suffix;
    control.dataset.request = '';
    control.disabled = busy;
    parent.append(control);
  }
}
function journal(panel) {
  const area = section(panel, 'Biên nhận đầu chuỗi', '', 'panel stack');
  const tags = el('div', undefined, 'controls');
  tags.append(badge(model.chain_head_anchoring, headNames[model.chain_head_anchoring]),
    badge(model.head_receipt_origin, headNames[model.head_receipt_origin]));
  area.append(tags, el('p', model.head_receipt_warning));
  if (model.trusted_head) {
    const head = el('div');
    fieldList(head, model.trusted_head);
    area.append(details('Xem chi tiết biên nhận TrustedLogHead', head));
  }
  const events = section(panel, 'Chuỗi sự kiện duyệt', '');
  if (model.review_events.length) eventsTable(events, model.review_events);
  else {
    const writable = model.allow_write && !reviewBlocked;
    events.append(emptyState('empty-log', 'Chưa có quyết định duyệt nào trong nhật ký',
      writable ? 'Chọn một ca trong hàng đợi để ghi quyết định thử nghiệm vào chuỗi băm.'
        : 'Phiên đang khóa ghi. Bạn có thể tra cứu và đối chiếu báo cáo đã có.',
      button(writable ? 'Mở Hàng đợi để thẩm định ca →' : 'Mở Hàng đợi để xem ca →',
        () => openQueue(), 'primary')));
  }
  const actions = section(panel, 'Xuất gói báo cáo tĩnh', '', 'panel stack');
  const files = el('div', undefined, 'file-grid');
  for (const [name, description] of [
    ['ui_bundle.html', 'Giao diện tương tác ngoại tuyến'],
    ['report.md', 'Báo cáo tổng hợp đọc nhanh'],
    ['report.json', 'Dữ liệu kiểm toán chuẩn máy đọc'],
    ['verify.json', 'Biên bản đối chiếu mã băm']
  ]) {
    const card = el('div', undefined, 'file-card');
    card.append(icon('tab-journal'), code(name), el('small', description));
    files.append(card);
  }
  actions.append(files, el('p', 'Bốn tệp phản ánh dữ liệu tại thời điểm xuất. Cùng một trạng thái cho gói tái lập từng byte.'));
  const controls = el('div', undefined, 'controls');
  liveActions(controls, false, '-journal');
  if (controls.hasChildNodes()) actions.append(controls);
}
function provenance(panel) {
  const limits = section(panel, 'Bốn ranh giới khi đọc hồ sơ', '', 'panel');
  const cards = el('div', undefined, 'boundary-grid');
  for (const [label, description] of [
    ['Toàn vẹn dữ liệu SHA-256', 'Mã băm khớp xác nhận tính toàn vẹn của bản ghi. Tính đúng của nhãn và xác thực danh tính cần bằng chứng riêng.'],
    ['Bất đồng mô hình AI', 'Các dự đoán khác nhau là tín hiệu để xem xét. Dấu hiệu sửa đổi được đối chiếu bằng các niêm phong.'],
    ['Đưa vào hàng đợi', 'Ca được chọn để chờ xem xét. Nhãn gốc được giữ nguyên.'],
    ['Phán quyết thẩm định', 'Nhật ký ghi nhận quyết định của người kiểm tra. Kết luận an toàn thực địa cần bằng chứng và đánh giá riêng.']
  ]) {
    const card = el('div', undefined, 'boundary-card');
    card.append(el('h3', label), el('p', description));
    cards.append(card);
  }
  limits.append(cards);
  const area = section(panel, 'Đối chiếu niêm phong SHA-256', '');
  const definitions = [
    'Tệp đầu vào được đọc từ đĩa', 'Bản xuất hàng đợi đầy đủ', 'Nhóm ca dùng để tạo hàng đợi',
    'Sổ lượt gọi mô hình', 'Danh sách ca được chọn và thứ hạng', 'Danh mục sản phẩm mô hình'
  ];
  const seals = table(['Nội dung được niêm phong', 'Mã băm SHA-256'], 'Sáu niêm phong');
  sealKeys.forEach((key, index) => {
    const name = el('span', definitions[index]);
    const hash = shortened(model[key]);
    hash.title = key;
    addRow(seals.body, [name, hash]);
  });
  area.append(seals.wrapper);
  const sources = section(panel, 'Sản phẩm mô hình và quyền xem', '', 'panel stack');
  const view = table(['Mô hình', 'Chuỗi nguồn', 'Định danh đã niêm phong'], 'Sản phẩm mô hình');
  for (const [modelName, series] of Object.entries(model.provenance.products)) {
    for (const [name, identity] of Object.entries(series)) {
      const fields = el('div');
      fieldList(fields, identity);
      addRow(view.body, [modelNames[modelName] ?? modelName, code(name), details('Xem định danh', fields)]);
    }
  }
  sources.append(view.wrapper);
  const role = el('div');
  list(role, [['Vai trò', model.role], ['Phạm vi', model.access_control_scope]]);
  sources.append(el('p', 'Vai trò giới hạn nội dung hiển thị trên máy này. Quyền tệp do hệ điều hành quản lý.'),
    details('Xem phạm vi vai trò RoleAccessGate', role));
  for (const [key, label] of [['synthetic_trace_summary', 'Tóm tắt dấu vết tổng hợp'],
                              ['post_lock_readiness_summary', 'Mức sẵn sàng sau khóa']]) {
    if (!model[key]) continue;
    const summary = el('div');
    fieldList(summary, model[key]);
    sources.append(details(label, summary));
  }
  const source = el('div');
  list(source, [['Chính sách', model.policy], ['Lược đồ', model.schema], ['Mức sẵn sàng', model.readiness_state],
    ['Phạm vi lưu ký', model.audit_id_custody], ['Trạng thái kết quả', model.result_status],
    ['Trạng thái nguồn đầu vào', model.upstream_result_status]]);
  sources.append(details('Xem trạng thái và chính sách nguồn dữ liệu', source));
  if (model.data_mode === 'INTERNAL_CUSTODY_READONLY') {
    const scope = el('div', undefined, 'controls custody-scope');
    for (const value of [model.audit_id_custody, model.result_status, model.upstream_result_status]) {
      if (value) scope.append(code(value));
    }
    sources.append(scope);
  }
}
function message(text, urgent = false) {
  feedback.setAttribute('role', urgent ? 'alert' : 'status');
  feedback.textContent = text;
}
async function request(path, payload = {}) {
  if (busy) return;
  busy = true;
  const focusedId = document.activeElement?.id;
  for (const control of document.querySelectorAll('[data-request]')) control.disabled = true;
  app.setAttribute('aria-busy', 'true');
  message('Đang xử lý yêu cầu cục bộ…');
  try {
    const response = await fetch(path, {method: 'POST', cache: 'no-store',
      headers: {'Content-Type': 'application/json', 'X-SafeShift-CSRF': bootstrap.csrf_token},
      body: JSON.stringify(payload)});
    const data = await response.json();
    if (path === '/api/verify' && response.ok) {
      model = data;
      reviewBlocked = model.status !== 'VERIFIED';
      message(model.status === 'VERIFIED' ? 'Đã xác minh nguồn và chuỗi trên đĩa.'
        : model.status + ' · ' + model.error_code, reviewBlocked);
    } else if (!response.ok) {
      message((data.event_persisted ? 'Đã ghi sự kiện vào nhật ký. Dừng gửi lại và đối chiếu biên nhận.'
        : 'Yêu cầu cục bộ chưa hoàn tất. Kiểm tra thông báo trước khi thử lại.') + ' · ' + data.code, true);
      if (data.retry_forbidden || data.status === 'INTEGRITY_HALT' || data.status === 'ACCESS_DENIED') {
        reviewBlocked = true;
        model = {...model, status: data.status, error_code: data.code, cases: [], allow_export: false};
      }
    } else if (path === '/api/append-decision') {
      draft.timestamp_utc = new Date().toISOString();
      const current = await fetch('/api/state', {cache: 'no-store'});
      if (!current.ok) throw Error();
      model = await current.json();
      message('Đã ghi sự kiện số ' + data.event.sequence + ' vào nhật ký.');
    } else {
      message('Đã xuất gói trong thư mục đã cấu hình · ' + data.bundle);
    }
  } catch {
    if (path === '/api/append-decision') {
      reviewBlocked = true;
      message('Chưa xác nhận trạng thái ghi. Hãy xác minh nhật ký trước khi gửi thêm.', true);
    } else {
      message('Không nhận được phản hồi hợp lệ từ máy chủ cục bộ.', true);
    }
  } finally {
    busy = false;
    app.removeAttribute('aria-busy');
    render();
    const target = focusedId && document.getElementById(focusedId);
    if (target && !target.closest('[hidden]')) target.focus();
    else if (model.status !== 'VERIFIED') document.getElementById('halt-heading')?.focus();
    else if (path === '/api/append-decision') document.getElementById('case-heading')?.focus();
  }
}
function glossary() {
  const dialog = document.getElementById('help');
  let restore;
  const toggle = button('Hướng dẫn 60 giây (?)', () => {
    if (dialog.open) { dialog.close(); return; }
    restore = document.activeElement;
    dialog.showModal();
    toggle.setAttribute('aria-expanded', 'true');
  }, '', 'help');
  toggle.id = 'help-toggle';
  toggle.setAttribute('aria-controls', dialog.id);
  toggle.setAttribute('aria-expanded', String(dialog.open));
  const head = el('div', undefined, 'controls between');
  const title = el('h2', 'Hướng dẫn 60 giây');
  title.id = 'help-title';
  head.append(title, button('Đóng (Esc)', () => dialog.close()));
  dialog.replaceChildren(head);
  const glossaryList = [
    ['M', 'Ngân sách lượt gọi mô hình AI. Mỗi lượt gọi được tính vào trần M.'],
    ['K', 'Số suất người kiểm tra có thể dành cho hàng đợi.'],
    ['Mô hình chính (Focal)', 'Qwen3 tạo dự đoán dùng làm điểm xuất phát.'],
    ['Mô hình đối chiếu (Peer)', 'InternVL3.5 và MiniCPM cung cấp nhãn bổ sung khi được gọi.'],
    ['Đối chiếu nhãn', 'Có bất đồng khi Qwen3 dự đoán bình thường và mô hình đối chiếu báo nguy hiểm, '
      + 'khi nhãn C1 khác nhãn dẫn xuất CPU hoặc khi các lượt duyệt có phán quyết khác nhau.'],
    ['Đầu ra dự đoán', 'Level04 là bình thường, Level01–03 là nguy hiểm theo mô hình. '
      + 'Lỗi định dạng, lỗi kỹ thuật, thiếu đầu ra và chưa gọi được ghi riêng.'],
    ['Trạng thái duyệt', 'Đếm các lượt người kiểm tra đã ghi quyết định cho ca.'],
    ['Tín hiệu HNLO', 'Điểm chênh giữa nhãn nguy hiểm và bình thường (Hazard–Normal Label Log-Odds). '
      + 'Dùng để ưu tiên xem một số ca Qwen3 đoán bình thường nhưng vẫn có dấu hiệu nghi ngờ.'],
  ];
  const terms = el('dl');
  for (const [term, text] of glossaryList) terms.append(el('dt', term), el('dd', text));
  const body = el('div', undefined, 'stack');
  const questions = el('div', undefined, 'question-grid');
  for (const [question, answer] of [
    ['SafeShift giải quyết bài toán gì?', 'Ưu tiên xem lại những ca có dấu hiệu mất an toàn mà một mô hình đơn lẻ dễ bỏ sót.'],
    ['Sao kết hợp 3 mô hình AI?', 'Qwen3 quét diện rộng. InternVL3.5 và MiniCPM đối chiếu khi cần trong giới hạn lượt gọi.'],
    ['Mô hình nào đang báo nguy hiểm?', 'Mở hồ sơ ca và xem thẻ dự đoán có hình thoi đỏ. Mỗi thẻ ghi rõ tên mô hình.'],
    ['Sao ca này được xếp ưu tiên?', 'Hồ sơ ca nêu lý do chọn cùng dự đoán và tình trạng đầu ra của từng mô hình.'],
    ['Tôi cần làm gì tiếp theo?', 'Mở hàng đợi, đối chiếu ba dự đoán. Trong phiên thử nghiệm cục bộ, chọn và ghi quyết định vào nhật ký.'],
    ['Đâu là kết quả AI, đâu là phán quyết con người?', 'Hai phần được đặt riêng trong hồ sơ. Phần quyết định có nền xanh lam và lịch sử duyệt riêng.']
  ]) {
    const card = el('div', undefined, 'boundary-card');
    card.append(el('h3', question), el('p', answer));
    questions.append(card);
  }
  const shortcuts = table(['Phím', 'Thao tác'], 'Phím tắt');
  for (const [key, action] of [['1–4', 'Chuyển không gian'], ['/', 'Tìm ca'],
    ['↑ / ↓', 'Chọn ca hoặc di chuyển trong nhóm quyết định'], ['P', 'Chuyển chế độ trình chiếu'],
    ['?', 'Mở hướng dẫn'], ['Esc', 'Đóng hướng dẫn hoặc rời ô tìm kiếm']]) {
    addRow(shortcuts.body, [code(key), action]);
  }
  body.append(questions, details('Từ điển thuật ngữ', terms), details('Bảng phím tắt', shortcuts.wrapper),
    notice('Toàn vẹn bản ghi', sealMessage));
  dialog.append(body);
  dialog.onclose = () => {
    toggle.setAttribute('aria-expanded', 'false');
    if (restore instanceof HTMLElement && restore.isConnected) restore.focus();
  };
  return toggle;
}
function locationTab() {
  const fragment = location.hash.slice(1);
  return workspaces.some(([id]) => id === fragment) ? fragment : 'tong-quan';
}
function activate(id, navigate = false, focus = navigate) {
  if (model.status !== 'VERIFIED') return;
  const changed = activeTab !== id;
  activeTab = id;
  document.getElementById('workspace-title').textContent = workspaces.find(([key]) => key === id)[1];
  for (const [key] of workspaces) {
    const active = key === id;
    const tab = document.getElementById('tab-' + key);
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
    document.getElementById(key).hidden = !active;
  }
  if (changed && id === 'hang-doi') refreshQueue?.();
  if (navigate && location.hash !== '#' + id) history.pushState(null, '', '#' + id);
  if (navigate && changed) window.scrollTo(0, 0);
  if (focus) document.getElementById('tab-' + id).focus({preventScroll: true});
}
function render() {
  const toolbar = document.getElementById('toolbar');
  const modes = document.getElementById('modes');
  const contrast = document.getElementById('contrast');
  const brand = document.getElementById('brand-icon');
  if (!brand.hasChildNodes()) brand.append(icon('shield'));
  app.replaceChildren();
  nav.replaceChildren();
  modes.replaceChildren();
  toolbar.replaceChildren();
  queueKeys = null;
  refreshQueue = null;
  chartId = 0;
  const help = glossary();
  const projector = button('Chế độ trình chiếu', () => {
    contrast.checked = !contrast.checked;
    projector.setAttribute('aria-pressed', String(contrast.checked));
  }, '', 'projector');
  projector.id = 'projector';
  projector.setAttribute('aria-pressed', String(contrast.checked));
  const utilities = document.getElementById('rail-tools');
  const technical = button('Hiện mã kỹ thuật', () => {
    techMode = !techMode;
    document.querySelector('.shell').classList.toggle('show-tech', techMode);
    technical.setAttribute('aria-pressed', String(techMode));
  }, '', 'code');
  technical.id = 'tech-toggle';
  technical.setAttribute('aria-pressed', String(techMode));
  utilities.replaceChildren(technical, projector, help);
  const live = model.runtime_mode === 'LOOPBACK_LIVE';
  function modePill(token, label, variant = '') {
    const pill = el('span', label, 'mode-pill ' + variant);
    pill.title = token;
    modes.append(pill);
  }
  if (model.data_mode === 'INTERNAL_CUSTODY_READONLY') modePill(model.data_mode,
    'Hồ sơ lưu ký nội bộ (Chỉ đọc) · INTERNAL CUSTODY ONLY', 'mode-data');
  if (model.data_mode === 'SYNTHETIC_DEMO') modePill(model.data_mode,
    'Bản trình diễn dữ liệu tổng hợp · SYNTHETIC DEMO — NOT RESEARCH RESULT', 'mode-data');
  if (live) modePill(model.runtime_mode, 'Máy chủ cục bộ · 127.0.0.1', 'mode-runtime');
  else modePill(model.runtime_mode, 'Bản chụp tĩnh ngoại tuyến (Offline Snapshot)', 'mode-runtime');
  if (model.status !== 'VERIFIED') {
    nav.hidden = true;
    document.getElementById('workspace-title').textContent = 'Hồ sơ tạm dừng';
    utilities.hidden = true;
    const area = el('section', undefined, 'panel halt stack');
    area.setAttribute('role', 'alert');
    const heading = el('h2', model.status === 'ACCESS_DENIED'
      ? 'Phiên chưa có quyền truy cập' : 'Dừng kiểm tra toàn vẹn');
    heading.id = 'halt-heading';
    heading.tabIndex = -1;
    area.append(icon('shield-alert'), heading, el('p', 'Nguồn hoặc nhật ký chưa qua xác minh, hoặc phiên thiếu quyền mở hồ sơ.'),
      el('p', 'Danh sách ca đã được ẩn để bảo toàn hồ sơ.'), code(model.status + ' · ' + model.error_code),
      el('p', live ? 'Kiểm tra tệp, quyền và biên nhận đã cấu hình, rồi xác minh lại trên đĩa.'
        : 'Đề nghị người giữ hồ sơ xác minh nguồn và tạo lại bản chụp.'));
    const controls = el('div', undefined, 'controls');
    liveActions(controls, true);
    area.append(controls);
    app.append(area);
    return;
  }
  nav.hidden = false;
  utilities.hidden = false;
  const integrity = button('Toàn vẹn dữ liệu: Khớp 6/6 mã băm SHA-256',
    () => activate('nguon-goc', true), 'integrity-status', 'check');
  toolbar.append(integrity);
  liveActions(toolbar);
  const attention = attentionSummary(model.verified_cases_n);
  const counts = [model.verified_cases_n + ' ca', attention.chip, model.review_events_n, '6/6 khớp'];
  const renderers = [dashboard, queue, journal, provenance];
  activeTab = locationTab();
  workspaces.forEach(([id, label, glyph], index) => {
    const tab = button(label, () => activate(id, true), 'workspace-tab', glyph);
    tab.setAttribute('aria-label', label + ' · ' + counts[index]);
    const chip = el('span', counts[index], 'tab-count');
    if (id === 'hang-doi') chip.title = attention.chip + '. ' + attention.detail;
    if (id === 'nguon-goc') chip.prepend(icon('check'));
    tab.append(chip);
    tab.id = 'tab-' + id;
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-controls', id);
    nav.append(tab);
    const panel = el('section', undefined, 'stack');
    panel.id = id;
    panel.setAttribute('role', 'tabpanel');
    panel.setAttribute('aria-labelledby', tab.id);
    panel.tabIndex = 0;
    app.append(panel);
    renderers[index](panel, attention);
  });
  activate(activeTab);
}

document.addEventListener('keydown', event => {
  const target = event.target instanceof Element ? event.target : null;
  if (event.ctrlKey || event.metaKey || event.altKey || event.isComposing) return;
  const editing = target?.closest('input, select, textarea, [contenteditable]');
  const help = document.getElementById('help');
  if (event.key === '?' && !editing && model.status === 'VERIFIED') {
    event.preventDefault(); document.getElementById('help-toggle').click(); return;
  }
  if (help.open) return;
  if (model.status !== 'VERIFIED') return;
  if (!editing && event.key.toLowerCase() === 'p') {
    event.preventDefault(); document.getElementById('projector').click(); return;
  }
  const position = workspaces.findIndex(([id]) => id === activeTab);
  if (!editing && /^[1-4]$/.test(event.key)) {
    event.preventDefault(); activate(workspaces[Number(event.key) - 1][0], true); return;
  }
  if (target?.closest('[role="tab"]')) {
    const next = {ArrowLeft: (position + 3) % 4, ArrowRight: (position + 1) % 4,
      ArrowUp: (position + 3) % 4, ArrowDown: (position + 1) % 4, Home: 0, End: 3}[event.key];
    if (next !== undefined) { event.preventDefault(); activate(workspaces[next][0], true); return; }
  }
  if (event.key === '/' && !editing && activeTab !== 'hang-doi') activate('hang-doi', true, false);
  if (activeTab === 'hang-doi') queueKeys?.(event, target);
});
if (typeof window !== 'undefined') {
  window.addEventListener('hashchange', () => activate(locationTab()));
  window.addEventListener('popstate', () => activate(locationTab()));
}
render();
"""

_SCRIPT_HASH = base64.b64encode(sha256(JS.encode("utf-8")).digest()).decode("ascii")
_JSON_ESCAPES = str.maketrans({
    "&": r"\u0026", "<": r"\u003c", ">": r"\u003e", "\u2028": r"\u2028", "\u2029": r"\u2029",
})


def content_security_policy(*, live):
    connect = "'self'" if live else "'none'"
    return ("default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; "
            "img-src data:; style-src 'unsafe-inline'; "
            f"script-src 'sha256-{_SCRIPT_HASH}'; connect-src {connect};")


def render_html(model, *, csrf_token=None):
    live = model["runtime_mode"] == "LOOPBACK_LIVE"
    bootstrap = {"model": model}
    if live and csrf_token is not None:
        bootstrap["csrf_token"] = csrf_token
    data = json.dumps(bootstrap, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).translate(_JSON_ESCAPES)
    # Browsers enforce frame-ancestors only from the HTTP response header.
    meta_policy = content_security_policy(live=live).replace(" frame-ancestors 'none';", "")
    policy = escape(meta_policy, quote=True)
    return (
        '<!doctype html>\n<html lang="vi"><head><meta charset="utf-8">\n'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<title>SafeShift Studio · Bàn thẩm định an toàn đa mô hình</title><style>{CSS}</style></head>\n'
        '<body><input id="contrast" class="contrast-toggle" type="checkbox" hidden>'
        '<div class="shell">'
        f'{SVG_MARKUP}<aside id="rail" class="rail" aria-label="Điều hướng SafeShift">'
        '<div class="brand"><span id="brand-icon"></span><div class="brand-text">'
        '<strong>SafeShift</strong><small>Thẩm định An toàn Đa Mô hình</small></div></div>'
        '<nav id="nav" role="tablist" aria-label="Không gian làm việc" hidden></nav>'
        '<div id="rail-tools" class="rail-tools" aria-label="Tiện ích"></div></aside>'
        '<div class="studio-canvas"><header class="topbar"><div class="top-context">'
        '<h1 id="workspace-title">Tổng quan</h1><div class="modes" id="modes"></div></div>'
        '<div id="toolbar" class="top-actions" aria-label="Công cụ dữ liệu"></div></header>'
        '<div id="feedback" class="notice" role="status"></div>'
        '<main id="app"><noscript>Cần bật JavaScript để xem hồ sơ thẩm định.</noscript></main>'
        '</div><dialog id="help" aria-labelledby="help-title"></dialog></div>\n'
        f'<script id="ct3-ui-bootstrap" type="application/json">{data}</script>\n'
        f'<script id="ct3-ui-app">{JS}</script></body></html>\n'
    )
