"use strict";

const $ = id => document.getElementById(id);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c =>
  ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
const fmt = n => Number(n).toLocaleString("ko-KR");
const pct = n => n == null ? "—" : (100*n).toFixed(1)+"%";
const option = (id, name) => `<option value="${esc(id)}">${esc(name)}</option>`;
const icons = {
  chart:"M3 3v18h18M6 15l5-6 4 3 6-8",
  replay:"M3 10a9 9 0 1 1 2 8M3 4v6h6M11 8l5 4-5 4z",
  store:"M4 11v10h16V11M3 4h18l1 6q-2 5-5 0-3 5-5 0-3 5-5 0-3 5-5 0zM9 21v-6h6v6",
  shield:"M12 2l8 3v7q0 6-8 10-8-4-8-10V5zM8 12l3 3 5-6",
  search:"M17 17l5 5M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0",
  calendar:"M3 5h18v16H3zM3 10h18M8 3v4m8-4v4",
  lock:"M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3M12 14v3",
  doc:"M5 2h9l5 5v15H5zM14 2v6h5M9 12h6M9 16h5",
  pulse:"M2 12h5l3-9 4 18 3-9h5",
  github:"M9 22v-4q-5 2-7-3m13 7v-4q0-1-1-2c9-1 8-10 6-11l-.2-3L16 4q-4-1-8 0L4 2l-.2 3c-3 4-2 10 6 11l-1 2"
};
const icon = key => `<i><svg aria-hidden="true" width="${key==="github"?22:18}" height="${key==="github"?22:18}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="${icons[key]}"/></svg></i>`;
document.querySelectorAll("[data-icon]").forEach(el => el.outerHTML = icon(el.dataset.icon));

let data, metrics, live = false, selectedDate, currentView = "finance";
const pending = new Map();
const docs = new Map();
const checks = new Set();
const track = (value, color="#245ae2") => `<div class="track"><span style="--width:${100*Math.max(0,Math.min(1,Number(value)||0))}%;--bar:${color}"></span></div>`;
const title = (symbol, label, count) => `<h2>${icon(symbol)}${label}${count==null?"":`<span class="count">${count}</span>`}</h2>`;
function badge(id) {
  return `<button class="badge" data-doc="${esc(id)}">[${esc(id)}]</button>`;
}
function cited(text) {
  return esc(text).replace(/\[([\w.:-]+)\]/g, (match,id) => docs.has(id)?badge(id):match);
}
function showDoc(d, blocked=false) {
  docs.set(d.doc_id, {...d,blocked});
  return `<div class="doc">${badge(d.doc_id)}<strong>${esc(d.title)}</strong><small>${esc(d.source)} · ${esc(d.published_date)}</small></div>`;
}
document.addEventListener("click", event => {
  const button = event.target.closest("[data-doc]");
  if (!button) return;
  const d = docs.get(button.dataset.doc);
  if (!d) return;
  $("docBody").innerHTML = `<span class="tag">${esc(d.doc_id)}</span>
    <h2 id="docTitle">${esc(d.title)}</h2><small>${esc(d.source)} · ${esc(d.published_date)}</small>
    <p>${esc(d.text)}</p><strong class="${d.blocked?"negative":"positive"}">${d.blocked?"시점절단으로 차단됨":"기준일에 이용 가능한 근거"}</strong>`;
  $("reader").showModal();
});

// Superseded slider requests can never overwrite the newest cutoff.
async function api(path, body, render) {
  if (!live) return;
  pending.get(path)?.abort();
  const controller = new AbortController();
  pending.set(path, controller);
  try {
    const r = await fetch("./api/v1/"+path, {method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify(body),signal:controller.signal});
    if (!r.ok) throw new Error(String(r.status));
    const value = await r.json();
    if (!controller.signal.aborted) {
      render(value);
      $("error").hidden = true;
    }
  } catch (error) {
    if (controller.signal.aborted) return;
    $("error").textContent="API 응답을 불러오지 못해 저장된 예시를 표시합니다.";
    $("error").hidden=false;
  }
}

function marketChart() {
  const w=$("marketPlot").clientWidth;
  if (!w || !data) return;
  const series=data.assets[$("ticker").value].signals.slice(20);
  const i=Number($("cutoff").value)-20, last=series.length-1;
  const left=43, right=w-12, x=j=>left+(right-left)*j/last, cut=x(i);
  const close=series.map(r=>r.close), vol=series.map(r=>r.realized_volatility_20d);
  const dd=series.map(r=>-r.drawdown_20d);
  const lo=Math.min(...close), hi=Math.max(...close), maxV=Math.max(.01,...vol), minD=Math.min(-.01,...dd);
  const y=n=>175-(n-lo)*125/(hi-lo||1);
  const y2=n=>234+(maxV-n)*65/(maxV-minD);
  const path=(vs,scale)=>vs.map((v,j)=>(j?"L":"M")+x(j).toFixed(1)+" "+scale(v).toFixed(1)).join(" ");
  const text=(x,y,t,c="#63748c",anchor="start",cl="")=>`<text class="${cl}" x="${x}" y="${y}" text-anchor="${anchor}" fill="${c}">${esc(t)}</text>`;
  const line=(a,b,c,d,color,dash="")=>`<path d="M${a} ${b}L${c} ${d}" stroke="${color}" stroke-dasharray="${dash}"/>`;
  const grid=(a,label)=>line(left,a,right,a,"#dce4ef","3 4")+text(left-7,a+4,label,undefined,"end");
  const px = n => hi>10000 ? (n/1000).toFixed(0)+"k":n.toFixed(0);
  const chip=Math.max(left+44,Math.min(right-44,cut));
  let body=`<defs>
    <clipPath id="past"><rect x="0" width="${cut}" height="310"/></clipPath>
    <clipPath id="future"><rect x="${cut}" width="${right-cut}" height="310"/></clipPath>
    <linearGradient id="fill" x2="0" y2="1"><stop stop-color="#3277ff" stop-opacity=".22"/><stop offset="1" stop-color="#3277ff" stop-opacity="0"/></linearGradient>
    <pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse"><path d="M0 8L8 0" stroke="#e8b3a0" opacity=".18"/></pattern>
    </defs>
    <rect x="${left}" y="33" width="${cut-left}" height="275" fill="#f6faff"/>
    <rect x="${cut}" y="33" width="${right-cut}" height="275" fill="#fff6f1"/>
    <rect x="${cut}" y="33" width="${right-cut}" height="275" fill="url(#hatch)"/>`;
  for (let n=0;n<=3;n++) {
    const value=lo+(hi-lo)*n/3;
    body+=grid(y(value),px(value));
  }
  body+=grid(y2(maxV),Math.round(maxV*100)+"%")+grid(y2(0),"0%")+grid(y2(minD),Math.round(minD*100)+"%");
  body+=`<path d="${path(close,y)} L${right} 193H${left}Z" fill="url(#fill)" clip-path="url(#past)"/>`;
  for (const [vs,scale,color,width] of [[close,y,"#245ae2",2.4],[vol,y2,"#7755d8",1.8],[dd,y2,"#0c9285",1.8]]) {
    const d=path(vs,scale);
    body+=`<path d="${d}" clip-path="url(#past)" fill="none" stroke="${color}" stroke-width="${width}" stroke-linejoin="round"/>
      <path d="${d}" clip-path="url(#future)" fill="none" stroke="#98a2b2" stroke-width="1.55" stroke-dasharray="4 3"/>`;
  }
  body+=`<rect x="${left}" y="193" width="${right-left}" height="28" fill="white"/>`;
  body+=text(left,211,"● 20D 실현 변동성","#7048cd","start","strong")+text(left+121,211,"● 낙폭","#087f73","start","strong");
  body+=line(cut,29,cut,306,"#2157de","4 3")+`<circle cx="${cut}" cy="${y(close[i])}" r="5" fill="#2359df" stroke="white" stroke-width="2"/>
    <rect x="${chip-44}" y="2" width="88" height="24" rx="6" fill="#245ae2"/>`+
    text(chip,18,series[i].as_of,"white","middle","strong");
  if (right-cut>160) body+=text(right-8,18,"미래 데이터 차단","#b45134","end","strong");
  const ticks=w<450?3:6;
  for(let n=0;n<=ticks;n++) {
    const j=Math.round(last*n/ticks);
    body+=text(x(j),326,series[j].as_of.slice(5).replace("-","."),undefined,n===0?"start":n===ticks?"end":"middle");
  }
  $("marketPlot").innerHTML=`<svg role="img" aria-label="가격, 20일 실현 변동성과 낙폭. ${series[i].as_of} 이후 자료 차단" viewBox="0 0 ${w} 341">${body}</svg>`;
}

function gauge(regime) {
  const names=["LOW","ELEVATED","HIGH_STRESS"], colors=["#0d9d87","#e99a1b","#df5c47"];
  const index=names.indexOf(regime), c=colors[index];
  const pointer=Math.PI*(1+(index+.5)/3);
  const point=(a,r)=>[135+Math.cos(a)*r,126+Math.sin(a)*r].join(",");
  let marks="";
  for(let n=0;n<57;n++) {
    const angle=Math.PI*(1+(n+.5)/57);
    marks+=`<polyline points="${point(angle,94)} ${point(angle,112)}" stroke="${colors[Math.floor(n/19)]}" stroke-width="3.8" stroke-linecap="round"/>`;
  }
  return `<svg class="gauge" viewBox="0 0 270 158" role="img" aria-label="위험 국면 ${esc(regime)}">${marks}

    <circle transform="translate(${point(pointer,103)})" r="8" fill="white" stroke="${c}" stroke-width="4"/>
    <text class="regime" x="135" y="105" text-anchor="middle" fill="${c}">${esc(regime)}</text>
    <text x="135" y="126" text-anchor="middle" fill="#546783">${["안정","주의","고위험"][index]} 국면</text>
    <text x="12" y="149" fill="#087d6a">Low</text><text x="258" y="149" text-anchor="end" fill="#bd422c">High</text></svg>`;
}

function renderFinance({timecut:r,evidence,blocked_docs:blocked,report}) {
  const metric=(name,v,color)=>`<div class="metric"><div class="row">${name}<strong>${pct(v)}</strong></div>${track(v,color)}</div>`;
  $("risk").innerHTML=`<div>${title("pulse","위험 국면")}<div class="sub">TimeCut Sequence Encoder · ${r.method==="timecut_v2"?"v2":"규칙 기반 추정"}</div></div>
    <div class="dial">${gauge(r.risk_regime)}<div class="sub">최근 60거래일 최대 낙폭 ${pct(r.max_drawdown_60d)}</div></div>${metric("변동성 확대 확률",r.volatility_expansion_probability)}${metric("낙폭 위험",r.drawdown_risk,"#7657d9")}`;
  $("allowed").innerHTML=title("doc","검색된 근거 문서",evidence.length)+
    '<div class="sub">Evidence-RAG · 기준일까지 공개된 자료</div><div class="doclist">'+
    (evidence.map(d=>showDoc(d)).join("")||"공개된 자료가 없습니다.")+"</div>";
  $("blocked").innerHTML=title("lock","미래 문서 차단",blocked.length)+
    '<div class="sub">Look-Ahead Trap Blocked</div><div class="doclist">'+
    (blocked.map(d=>showDoc(d,true)).join("")||"차단할 문서가 없습니다.")+"</div>";
  const open=$("json") && !$("json").hidden;
  $("report").innerHTML=`<div class="row">${title("shield","근거 기반 리스크 리포트")}
    <button class="outline" id="toggle" aria-controls="json" aria-expanded="${!!open}">{ } JSON ${open?"닫기":"보기"}</button></div>
    <div class="sub">${esc(data.model)} · ${report.engine==="deterministic"?"규칙 기반 재현":"모델 응답"}</div>
    <p>${cited(report.summary)}</p><ol>${report.actions.map(a=>`<li>${esc(a)}</li>`).join("")}</ol>
    <pre id="json" ${open?"":"hidden"}>${esc(JSON.stringify({timecut:r,report},null,2))}</pre><small>${esc(report.disclaimer)}</small>`;
  $("toggle").onclick=()=>{
    $("json").hidden=!$("json").hidden;
    $("toggle").setAttribute("aria-expanded",String(!$("json").hidden));
    $("toggle").textContent="{ } JSON "+($("json").hidden?"보기":"닫기");
  };
}

function updateMarket() {
  const ticker=$("ticker").value, a=data.assets[ticker], i=Number($("cutoff").value);
  const r=a.signals[i], cutoff=r.as_of, inject=$("trap").checked;
  selectedDate=cutoff;
  $("date").textContent=cutoff;
  $("cutoff").setAttribute("aria-valuetext",cutoff);
  $("cutoff").style.setProperty("--progress",(i-20)/(a.signals.length-21)*100+"%");
  const change=r.close/a.signals[Math.max(0,i-1)].close-1;
  $("price").innerHTML=`<strong>${a.currency==="USD"?"$"+r.close.toFixed(2):fmt(r.close)+"원"}</strong>
    <b class="${change>=0?"positive":"negative"}">${change>0?"+":""}${pct(change)}</b><small>${esc(a.source)}</small>`;
  marketChart();
  const list=[...a.documents];
  if (inject) list.push({doc_id:"TRAP-01",published_date:new Date(Date.parse(cutoff)+86400000).toISOString().slice(0,10),
    title:"기준일 이후 실적 속보",text:"미래 정보 유입 여부를 점검하는 가상 문서입니다.",source:"검증용"});
  const available=d=>d.published_date<=cutoff && (!d.available_date||d.available_date<=cutoff);
  const evidence=list.filter(available).sort((a,b)=>b.published_date.localeCompare(a.published_date));
  const blocked=list.filter(d=>!available(d)).sort((a,b)=>a.published_date.localeCompare(b.published_date));
  const sources=evidence.slice(0,2);
  const report={
    summary:`${a.name}의 20거래일 연환산 변동성은 ${pct(r.realized_volatility_20d)}, 최근 20거래일 고점 대비 하락폭은 ${pct(r.drawdown_20d)}입니다. `+
      (sources.map(d=>d.text+" ["+d.doc_id+"]").join(" ")||"이 시점에 공개된 근거 문서가 없습니다."),
    risks:[{label:"변동성 확대",probability:r.volatility_expansion_probability},{label:"낙폭 위험",probability:r.drawdown_risk}],
    citations:sources.map(d=>d.doc_id),actions:["단기 변동성과 최근 고점 대비 낙폭을 함께 점검하세요.","공시 시각과 수치의 기준 기간을 대조하세요."],
    disclaimer:"연구용 시점절단 분석이며 투자 자문이나 매매 추천이 아닙니다.",engine:"deterministic"
  };
  renderFinance({timecut:r,evidence,blocked_docs:blocked,report});
  api("analyze",{ticker,cutoff_date:cutoff,query:"",inject_future_trap:inject},renderFinance);
}

function setTicker() {
  const signals=data.assets[$("ticker").value].signals;
  $("cutoff").max=signals.length-1;
  $("cutoff").min=20;
  $("cutoff").value=Math.max(20,signals.findLastIndex(r=>r.as_of<=selectedDate));
  $("from").textContent=signals[20].as_of.slice(5);
  $("to").textContent=signals.at(-1).as_of.slice(5);
  updateMarket();
}

function renderMetrics() {
  const pairBars=(label,a,b)=>`<div class="compare"><strong>${esc(label)}</strong>
    <div class="row">${track(a,"#96a7bf")}<small>${pct(a)}</small></div>
    <div class="row">${track(b)}<small>${pct(b)}</small></div></div>`;
  const key=(a,b)=>`<div class="legend"><b class="base">${a}</b><b class="adapter">${b}</b></div>`;
  $("metricsSource").textContent=metrics.demo?"예시 지표 · 학습 결과 대기":"평가 산출물";
  $("compare").innerHTML=`<div class="row"><h2>응답 품질 비교</h2>${key("Base","FinReason Adapter")}</div>`+
    (metrics.comparison?.length?metrics.comparison.map(m=>pairBars(m.label,m.base,m.adapter)).join(""):"<p>리플레이 집계 대기</p>");
  const versions=metrics.timecut;
  $("versions").innerHTML=`<div class="row"><h2>TimeCut</h2>${key("v1","v2")}</div>`+
    (versions?Object.entries(versions).map(([k,v])=>`<div class="datum"><h3>${esc(k)} 학습 규모</h3>
      <p>${v.samples?fmt(v.samples)+"개 샘플":"집계 대기"} ${v.assets?"· "+fmt(v.assets)+"개 자산":""}</p></div>`).join("")+
      pairBars("변동성 확대 AUROC",versions.v1?.volatility_auroc,versions.v2?.volatility_auroc)+
      pairBars("낙폭 위험 AUROC",versions.v1?.drawdown_auroc,versions.v2?.drawdown_auroc):"<p>학습 지표 집계 대기</p>")+
    (metrics.summaries?`<details><summary>원본 지표 JSON</summary><pre>${esc(JSON.stringify(metrics.summaries,null,2))}</pre></details>`:"");
}

function showReplay(c) {
  const answer=(label,a)=>{
    const pass=a.passed??(a.json_compliant && a.citations.length>0 && a.citations.every(id=>c.eligible_ids.includes(id)));
    return `<div class="${pass?"pass":"warn"}"><div class="row"><h2>${label}</h2><strong>${pass?"PASS":"FAIL"}</strong></div>
      <p>${esc(a.text)}</p><small>${a.published_date?"공개일 "+esc(a.published_date)+" · ":""}${pass?"근거 검증 통과":a.json_compliant?"근거 검증 실패":"응답 형식 오류"}</small></div>`;
  };
  $("answers").innerHTML=`<p><b>${esc(c.ticker)} · ${esc(c.cutoff_date)}</b> &nbsp; ${esc(c.query)}</p>
    <div class="pair">${answer("Base",c.base)}${answer("FinReason Adapter",c.adapter)}</div>
    <p class="muted">${c.source==="artifacts"?"저장된 모델 응답":"실제 발표 일정에 맞춘 예시 응답"} · Out-of-time replay</p>`;
}
function replay() {
  const id=$("benchmark").value;
  const c=data.replay_cases.find(v=>v.benchmark_id===id);
  if (c) showReplay(c);
  else $("answers").textContent="저장된 응답 조회 중";
  api("replay",{benchmark_id:id},showReplay);
}

function storeChart() {
  const s=data.stores[$("shop").value];
  const rows=s.records.filter(r=>r.date<=$("storeDate").value && (!r.published_date||r.published_date<=$("storeDate").value)).slice(-35);
  if (!rows.length) return;
  const last=rows.at(-1);
  const chart=$("storeChart");
  chart.innerHTML=`<div class="row"><h2>최근 매장 지표</h2><span class="tag">${esc(s.sector)}</span></div>
    <p class="muted">${rows[0].date} — ${last.date} · 가상 매장</p><div class="plot" id="shopPlot"></div>
    <div class="row datum"><strong>주문 ${last.order_count}건</strong><strong>예약 ${last.reservation_count}건</strong>
    <strong>광고비 ${fmt(last.ad_spend)}원</strong><strong>평점 ${last.review_rating}</strong></div>`;
  const w=$("shopPlot").clientWidth;
  if (!w) return;
  const graph=[["revenue","POS 매출","원","#245ae2"],["inventory_days","재고","일","#0a8b7b"],["roas","광고 효율 · ROAS","배","#7554cf"]].map(([k,label,unit,color],j)=>{
    const vs=rows.map(r=>r[k]), max=Math.max(...vs,1), y=112*j;
    const x=i=>5+i*(w-10)/Math.max(rows.length-1,1), height=n=>y+96-n/max*63;
    const d=vs.map((n,i)=>(i?"L":"M")+x(i)+" "+height(n)).join(" ");
    return `<text x="0" y="${y+17}" class="strong" fill="#475977">${label}</text>
      <text x="${w}" y="${y+17}" class="strong" text-anchor="end" fill="${color}">${fmt(last[k])}${unit}</text>
      <path d="M0 ${y+97}H${w}" stroke="#dbe4ee"/><path d="${d}L${x(vs.length-1)} ${y+96}H5Z" fill="${color}" fill-opacity=".08"/>
      <path d="${d}" fill="none" stroke="${color}" stroke-width="2.4" stroke-linejoin="round"/>
      <circle cx="${x(vs.length-1)}" cy="${height(last[k])}" r="4" fill="${color}"/>`;
  }).join("");
  $("shopPlot").innerHTML=`<svg viewBox="0 0 ${w} 336" role="img" aria-label="최근 매출, 재고 일수와 광고 효율">${graph}</svg>`;
}
function renderStore({report:r,blocked_count,evidence}) {
  evidence.forEach(d=>docs.set(d.doc_id,d));
  $("diagnosis").innerHTML=title("pulse","운영 위험 진단",r.risks.length)+
    `<div class="sub">기준일 이후 기록 ${blocked_count}건 차단</div><p>${cited(r.summary)}</p>`+
    r.risks.map((v,i)=>`<div class="datum"><h3>${i+1}. ${esc(v.label)}</h3><p>${esc(v.detail)} ${badge(v.citations[0])}</p></div>`).join("");
  const key=$("shop").value+$("storeDate").value;
  $("checklist").innerHTML=title("shield","우선 조치 목록")+
    r.actions.map((a,i)=>`<label class="check"><input type="checkbox" value="${key+i}" ${checks.has(key+i)?"checked":""}>${i+1}. ${esc(a)}</label>`).join("");
  $("checklist").onchange=({target:t})=>t.checked?checks.add(t.value):checks.delete(t.value);
}
function store() {
  const store_id=$("shop").value, cutoff_date=$("storeDate").value;
  const s=data.stores[store_id], report=s.reports[cutoff_date];
  if (!report) {
    pending.get("storeagent/analyze")?.abort();
    $("storeChart").textContent=`${s.records[0].date} ~ ${s.records.at(-1).date} 사이의 날짜를 선택하세요.`;
    $("diagnosis").replaceChildren();
    $("checklist").replaceChildren();
    return;
  }
  storeChart();
  const all=[...s.documents,...s.records.map(r=>({doc_id:"POS-"+r.date.replaceAll("-",""),source:"POS",
    published_date:r.published_date||r.date,title:r.date+" 매장 마감",
    text:`매출 ${fmt(r.revenue)}원 · 주문 ${r.order_count}건 · 재고 ${r.inventory_days}일 · 광고비 ${fmt(r.ad_spend)}원 · ROAS ${r.roas}배 · 예약 ${r.reservation_count}건 · 평점 ${r.review_rating} ${r.review_text}`}))];
  const visible=d=>d.published_date<=cutoff_date&&(!d.available_date||d.available_date<=cutoff_date);
  renderStore({report,evidence:all.filter(visible),blocked_count:all.filter(d=>!visible(d)).length});
  api("storeagent/analyze",{store_id,cutoff_date},renderStore);
}

function audit() {
  const a=metrics.audit||data.audit;
  const split=Object.entries(a.temporal_split);
  const palette=["#245ae2","#10a294","#8764de"];
  $("lineage").innerHTML=`<div class="grid"><article><h2>${esc(a.corpus)}</h2>
    <p class="muted">${a.exact?(a.simulated?"모의 실행":"코퍼스 집계"):"프로젝트 명세"} · 시간 순서에 따라 분리한 데이터</p>
    <div class="row stat"><div><small>전체 샘플</small><strong class="big">${fmt(a.samples_min)}${a.exact?"":"+"}</strong></div>
    <div><small>미래 정보 유입 건수</small><strong class="big positive">${fmt(a.look_ahead_violations)}</strong></div></div>
    <div class="track" style="height:16px;margin:24px 0 12px">${split.map(([,v],i)=>`<span style="--width:${Number(v)*100}%;--bar:${palette[i]}"></span>`).join("")}</div>
    <div class="row">${split.map(([k,v])=>`<b>${esc(k)} ${Math.round(v*100)}%</b>`).join("")}</div></article>
    <article><h2>H200 학습 계보</h2>${a.lineage.map((v,i)=>`<div class="datum"><span class="tag">0${i+1}</span> ${esc(v)}</div>`).join("")}</article></div>
    <article><h2>모델 무결성 · SHA-256</h2>${Object.entries(a.sha256).map(([k,v])=>`<div class="row datum"><strong>${esc(k)}</strong><code>${/^[a-f0-9]{64}$/i.test(v)?esc(v):"체크섬 등록 대기"}</code></div>`).join("")}</article>
    <article><h2>오픈소스와 데이터 출처</h2><p>미국 정규장 분봉과 국내 일봉, 기업 발표 요약을 사용합니다. 매장 장부는 모의 자료입니다. 위험 확률은 보정 전 규칙 기반 추정치입니다.</p>
    <a href="https://github.com/hang154/decisionos-core" target="_blank" rel="noopener">github.com/hang154/decisionos-core ↗</a> &nbsp; <a href="./demo_data.json">데이터 명세와 스냅샷 ↗</a></article>`;
}

function view(name) {
  currentView=name;
  for(const b of document.querySelectorAll("[data-view]")) {
    const active=b.dataset.view===name;
    $(b.dataset.view).hidden=!active;
    if (active) b.setAttribute("aria-current","page");
    else b.removeAttribute("aria-current");
  }
  ({finance:updateMarket,replay,store,audit})[name]();
}
async function init() {
  const res=await fetch("./demo_data.json");
  if (!res.ok) throw new Error("snapshot");
  data=await res.json();
  selectedDate=data.default_cutoff;
  metrics=data.metrics;
  $("ticker").innerHTML=Object.entries(data.assets).map(([k,a])=>option(k,k+" · "+a.name)).join("");
  $("ticker").value="NVDA";
  $("shop").innerHTML=Object.entries(data.stores).map(([k,s])=>option(k,s.name)).join("");
  const sample=Object.values(data.stores)[0].records;
  $("storeDate").min=sample[0].date;
  $("storeDate").max=sample.at(-1).date;
  $("storeDate").value=selectedDate;
  $("benchmark").innerHTML=data.replay_cases.map(c=>option(c.benchmark_id,c.benchmark_id+" · "+c.ticker)).join("");
  $("ticker").onchange=setTicker;
  $("cutoff").oninput=$("trap").onchange=updateMarket;
  $("shop").onchange=$("storeDate").onchange=store;
  $("benchmark").onchange=replay;
  document.querySelectorAll("[data-view]").forEach(b=>b.onclick=()=>view(b.dataset.view));
  $("status").textContent="정적 데모";
  setTicker();
  renderMetrics();
  window.addEventListener("resize",()=>currentView==="finance"?marketChart():currentView==="store"&&storeChart());
  if (location.hostname.endsWith(".github.io")) return;
  try {
    const health=await fetch("./health",{signal:AbortSignal.timeout(2200)});
    if (!health.ok || (await health.json()).cutoff_policy!=="STRICT_POINT_IN_TIME") return;
    live=true;
    $("status").className="live";
    $("status").textContent="API 연결됨";
    const reply=await fetch("./api/v1/metrics");
    if (reply.ok) {
      const m=await reply.json();
      if (m.comparison||m.timecut) metrics=m;
      else if (m.summaries) metrics={...metrics,summaries:m.summaries,audit:m.audit||data.audit};
      if (m.benchmarks?.length) $("benchmark").innerHTML=m.benchmarks.map(id=>option(id,id)).join("");
      renderMetrics();
    }
    view(currentView);
  } catch { /* The bundled snapshot is the offline execution path. */ }
}
init().catch(()=>{
  $("error").hidden=false;
  $("error").textContent="데이터를 불러오지 못했습니다. demo_data.json과 함께 HTTP로 실행하세요.";
});
