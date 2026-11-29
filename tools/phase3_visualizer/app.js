"use strict";
// Sole Phase 3 trace client. Never reconstruct unseen values from response logprobs.
const $ = id => document.getElementById(id);
const escapeHtml = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const value = item => item == null ? "未记录" : typeof item === "object" ? JSON.stringify(item) : String(item);
const text = item => escapeHtml(value(item));
const number = item => typeof item === "number" && Number.isFinite(item) ? item.toPrecision(5) : "未记录";
const probability = item => typeof item === "number" && Number.isFinite(item) ? Math.exp(item) : null;
const percent = item => typeof item === "number" && Number.isFinite(item) ? `${(item * 100).toFixed(3)}%` : "未记录";
let current = null, selectedStep = 0, selectedRound = 0, selectedNode = null, topologyNodes = [];

function showError(message) { $("error").textContent = message; $("error").hidden = false; }
async function getJson(path) {
  const response = await fetch(path, {cache:"no-store"});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}
function metric(label, datum) { return `<div class="stat"><small>${escapeHtml(label)}</small><strong>${text(datum)}</strong></div>`; }
function bar(amount, type) {
  const n = typeof amount === "number" && Number.isFinite(amount) ? Math.max(0, amount) : null;
  return `<div class="value">${n === null ? "未记录" : percent(n)}</div><div class="mass-bar ${type}"><i style="width:${n === null ? 0 : Math.min(100,n * 100)}%"></i></div>`;
}
function pair(domain, base) { return `<div class="pair"><div><small>Domain</small>${bar(domain,"domain")}</div><div><small>Base</small>${bar(base,"base")}</div></div>`; }
function fields(obj) { return Object.entries(obj || {}).map(([k,v]) => `<span>${escapeHtml(k)}: ${text(v)}</span>`).join(""); }
function table(items, columns, title) {
  if (!Array.isArray(items) || !items.length) return `<div class="panel"><h3>${escapeHtml(title)}</h3><p>未记录</p></div>`;
  return `<div class="panel"><h3>${escapeHtml(title)}</h3><table><thead><tr>${columns.map(([label])=>`<th>${escapeHtml(label)}</th>`).join("")}</tr></thead><tbody>${items.map((row,index)=>`<tr>${columns.map(([,cell])=>`<td>${cell(row,index)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function ledgerTable(ledgers, title) {
  return table(ledgers, [["侧 / 行",(r,i)=>text(r.model ?? r.side ?? (["Domain", "Base"][i] ?? i))], ["剩余",r=>text(r.remaining)], ["提交",r=>text(r.committed)], ["ngram",r=>text(r.ngram)], ["未知",r=>text(r.unknown)], ["不可达",r=>text(r.impossible)], ["截尾",r=>text(r.dropped)], ["Top-K",r=>text(r.dropped_topk)], ["θ",r=>text(r.dropped_theta)]], title);
}
// Every drawn box is a recorded beam/root. Parent links only connect recorded IDs.
// Missing parents are labelled references, never generated placeholder beams.
function buildTopology(rounds, through) {
  const nodes = [], edges = [], external = [], headings = [];
  let previous = new Map(), column = 0;
  const columnWidth = 238, boxWidth = 202, rowHeight = 74, top = 46;
  for (let ri = 0; ri <= through; ri++) {
    const round = rounds[ri];
    const roots = Array.isArray(round.roots) ? round.roots : [];
    const current = new Map();
    const rootIds = new Set(roots.map(beam=>String(beam.id)));
    for (const [group, rows] of [["根", roots], ["候选", round.beams]]) {
      if (!rows.length) continue;
      const x = 16+column*columnWidth;
      headings.push(`<text class="topology-heading" x="${x}" y="25">R${escapeHtml(round.depth ?? ri+1)} ${group} · ${rows.length}</text>`);
      rows.forEach((beam,index)=>{
        const root = group === "根";
        const node = {beam,root,round:ri,x,y:top+index*rowHeight};
        nodes.push(node);
        current.set(String(beam.id),node);
        if (root || beam.parent_id == null) return;
        const parentId = String(beam.parent_id);
        const parent = rootIds.has(parentId) ? current.get(parentId) : previous.get(parentId);
        if (parent && parent !== node) edges.push({parent,node});
        else external.push({node,parentId});
      });
      column++;
    }
    previous = current;
  }
  const height = Math.max(140, ...nodes.map(node=>node.y+rowHeight));
  const width = Math.max(238, column*columnWidth+16);
  const line = ({parent,node}) => `<path class="topology-link" d="M${parent.x+boxWidth} ${parent.y+24} C${parent.x+boxWidth+18} ${parent.y+24},${node.x-18} ${node.y+24},${node.x} ${node.y+24}"/>`;
  const unknown = ({node,parentId}) => `<text class="topology-external" x="${node.x}" y="${node.y-4}">父级 ${escapeHtml(parentId)} · 未记录于已选轮次</text>`;
  const drawn = nodes.map((node,index)=>{
    const {beam,x,y,root,round} = node;
    const domain = beam.mass?.[0], base = beam.mass?.[1];
    const barWidth = n => typeof n === "number" && Number.isFinite(n) ? Math.min(160,Math.max(0,n)*160) : 0;
    const label = String(beam.token_text ?? beam.token_id ?? "root").slice(0,26);
    const caption = `${beam.disposition ?? beam.status ?? "未记录"} · ${beam.id ?? "未记录"}`.slice(0,36);
    const desc = `R${rounds[round].depth ?? round+1} ${root?"根节点":"候选"} ${label}; Domain ${percent(domain)}, Base ${percent(base)}; ${caption}`;
    return `<g class="topology-node" data-node="${index}" tabindex="0" role="button" aria-label="${escapeHtml(desc)}"><title>${escapeHtml(desc)}</title><rect class="topology-box" x="${x}" y="${y}" width="${boxWidth}" height="58" rx="8"/><text class="topology-label" x="${x+9}" y="${y+16}">${escapeHtml(label)}</text><text class="topology-caption" x="${x+9}" y="${y+29}">${escapeHtml(caption)}</text><rect class="topology-track" x="${x+9}" y="${y+34}" width="160" height="5" rx="2"/><rect class="topology-domain" x="${x+9}" y="${y+34}" width="${barWidth(domain)}" height="5" rx="2"/><rect class="topology-track" x="${x+9}" y="${y+43}" width="160" height="5" rx="2"/><rect class="topology-base" x="${x+9}" y="${y+43}" width="${barWidth(base)}" height="5" rx="2"/><text class="topology-mass-label" x="${x+175}" y="${y+39}">D</text><text class="topology-mass-label" x="${x+175}" y="${y+48}">B</text></g>`;
  }).join("");
  return {nodes, svg:`<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="已记录的候选路径、逐轮父子连线及 Domain 和 Base 质量" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">${headings.join("")}${edges.map(line).join("")}${external.map(unknown).join("")}${drawn}</svg>`};
}
function showNode(index) {
  const node = topologyNodes[index];
  if (!node) return;
  selectedNode = index;
  const detail = $("nodeDetail");
  detail.innerHTML = `<strong>R${escapeHtml(current.determinations[selectedStep].visualization.rounds[node.round].depth ?? node.round+1)} · ${node.root?"根节点":"候选"} · ${text(node.beam.id)}</strong><pre></pre>`;
  detail.querySelector("pre").textContent = JSON.stringify(node.beam,null,2);
  $("topology").querySelectorAll(".topology-node").forEach((element,i)=>element.classList.toggle("selected",i===index));
}
function renderRound(step) {
  const rounds = step.visualization.rounds;
  $("roundNav").innerHTML = rounds.map((r,i)=>`<button type="button" data-round="${i}" class="${i===selectedRound?"active":""}" aria-pressed="${i===selectedRound}">R${escapeHtml(r.depth ?? i+1)}</button>`).join("");
  if (!rounds.length) { $("roundPanel").innerHTML = '<p class="empty small-empty">真实 converter 未记录决策轮次；没有伪造树节点。</p>'; return; }
  const round = rounds[selectedRound];
  const audit = round.decision_audit || {};
  const decision = `<div class="panel"><h3>R${escapeHtml(round.depth ?? selectedRound+1)} 决策证据</h3><div class="round-meta">${fields(audit)}</div></div>`;
  const topology = buildTopology(rounds,selectedRound);
  topologyNodes = topology.nodes;
  selectedNode = null;
  const topologyPanel = `<section class="panel" aria-label="真实候选拓扑"><h3>逐轮候选树 · 已记录节点</h3><p>每一列为真实 Round；连线只连接已记录的父子节点，未捕获的父级会明确标注。双条分别为 Domain / Base 质量；点击或聚焦节点查看完整证据。</p><div id="topology" class="topology-scroll">${topology.svg}</div><aside id="nodeDetail" class="node-detail" aria-live="polite">选择一个节点查看原始记录。</aside></section>`;
  const beamColumns = [["候选 / 路径", b=>`<strong>${text(b.token_text ?? b.token_id ?? "root")}</strong><br><code>${text(b.path)}</code>`], ["父级",b=>text(b.parent_id)], ["质量 · 真实值",b=>pair(b.mass?.[0],b.mass?.[1])], ["状态 / 决策",b=>`${text(b.status)}<br>${text(b.disposition)}`], ["待定字节",b=>`<code>${text(b.pending_utf8)}<br>hex ${text(b.pending_hex)}</code>`]];
  const roots = Array.isArray(round.roots) && round.roots.length ? table(round.roots,beamColumns,"根节点快照") : "";
  const beams = table(round.beams,beamColumns,"候选树 · 逐节点证据");
  const commits = table(round.committed_outcomes, [["路径",r=>text(r.path)], ["Main token ID",r=>text(r.token_id)], ["方式",r=>text(r.method)], ["Domain / Base 质量",r=>pair(r.mass?.[0],r.mass?.[1])]], "本轮真实提交");
  const assignments = table(round.ngram_assignments, [["路径",r=>text(r.path)], ["分配子节点",r=>Array.isArray(r.children) ? r.children.map(child=>`${text(child.token_id)} · ${number(child.probability)}`).join("<br>") : "未记录"]], "语料分配（真实捕获）");
  $("roundPanel").innerHTML = decision + `<div class="legend"><span><i class="series-key"></i>Domain</span><span><i class="series-key base"></i>Base</span></div>` + topologyPanel + roots + beams + commits + assignments + ledgerTable(round.ledgers,"本轮结算账本");
}
function renderStep() {
  const steps = current.determinations;
  const step = steps[selectedStep];
  selectedRound = 0;
  $("stepRange").max = steps.length;
  $("stepRange").value = selectedStep+1;
  $("stepPrev").disabled = selectedStep === 0;
  $("stepNext").disabled = selectedStep === steps.length-1;
  $("stepLabel").textContent = `${selectedStep+1} / ${steps.length} · determination ${step.determination}`;
  const commit = step.commit;
  const m = step.metrics;
  const committedMain = commit ? commit.main_token_ids.map((id,i)=>`${commit.main_pieces[i]} (#${id})`).join(" · ") : "未提交";
  $("metrics").innerHTML = metric("Main 前缀（提交前）",step.main_prefix || "（空）") + metric("已提交 Main tokens",committedMain) + metric("提交后 Main 文本",commit?.current_main_text ?? "未提交") + metric("Domain 已提交 tokens",commit ? commit.domain_tokens : "未提交") + metric("Tree forward",m.forward_count ?? "未记录") + metric("Physical forward",m.physical_forward_count ?? "未记录") + metric("实际轮深度",m.round_depth ?? step.visualization.rounds.length) + metric("Payload 耗时 (s)",m.payload_ready_seconds ?? "未记录");
  renderRound(step);
  const dist = step.distribution;
  $("distribution").innerHTML = table(dist.token_ids.map((token_id,i)=>({token_id,domain:dist.domain_logprobs[i],base:dist.base_logprobs[i]})), [["Main token ID",r=>`<code>${text(r.token_id)}</code>`],["Domain · logprob / 概率",r=>`${number(r.domain)} / ${percent(probability(r.domain))}`],["Base · logprob / 概率",r=>`${number(r.base)} / ${percent(probability(r.base))}`]], "融合 payload（非 Main 采样分布）");
  $("ledgers").innerHTML = ledgerTable(step.visualization.ledgers,"最终真实账本");
  $("raw").textContent = JSON.stringify(step,null,2);
}
async function loadRequest(rid) {
  current = await getJson(`/api/request/${encodeURIComponent(rid)}`);
  $("result").hidden = false;
  $("requestTitle").textContent = current.request_id;
  $("statusBadge").textContent = current.status === "complete" ? `提交完整 · ${current.commit_count}/${current.determination_count}` : `未完成 · ${current.commit_count}/${current.determination_count}`;
  $("statusBadge").className = `badge ${current.status === "complete" ? "ok" : "warn"}`;
  if (!current.determinations.length) { $("result").hidden = true; return; }
  selectedStep = 0; renderStep();
}
async function reload() {
  $("error").hidden = true;
  $("result").hidden = true;
  try {
    const data = await getJson("/api/requests");
    const old = $("requestSelect").value;
    const items = data.requests;
    $("requestSelect").innerHTML = "";
    for (const item of items) {
      const option = document.createElement("option");
      option.value = item.request_id;
      option.textContent = `${item.request_id} · ${item.determination_count} determination · ${item.status}`;
      $("requestSelect").appendChild(option);
    }
    $("empty").hidden = Boolean(items.length);
    $("requestSelect").disabled = !items.length;
    if (items.length) { if (items.some(i=>i.request_id===old)) $("requestSelect").value=old; await loadRequest($("requestSelect").value); }
    $("connection").className="status ok";
    $("connection").innerHTML="<i></i>真实 trace 已读取";
  } catch (err) { showError(err.message); $("connection").className="status"; $("connection").innerHTML="<i></i>真实 trace 读取失败"; }
}
$("reload").addEventListener("click",reload);
$("requestSelect").addEventListener("change",async()=>{try {$("error").hidden=true; await loadRequest($("requestSelect").value);}catch(err){showError(err.message);}});
$("stepRange").addEventListener("input",event=>{selectedStep=Number(event.target.value)-1;renderStep();});
$("stepPrev").addEventListener("click",()=>{selectedStep--;renderStep();});
$("stepNext").addEventListener("click",()=>{selectedStep++;renderStep();});
$("roundNav").addEventListener("click",event=>{const target=event.target.closest("button[data-round]");if(target){selectedRound=Number(target.dataset.round);renderRound(current.determinations[selectedStep]);}});
$("roundPanel").addEventListener("click",event=>{const target=event.target.closest("[data-node]");if(target)showNode(Number(target.dataset.node));});
$("roundPanel").addEventListener("keydown",event=>{if(event.key!=="Enter"&&event.key!==" ")return;const target=event.target.closest("[data-node]");if(target){event.preventDefault();showNode(Number(target.dataset.node));}});
reload();
