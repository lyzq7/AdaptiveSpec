// 一份离线报告只包含已通过独立复核的记录。切换输入不会触发服务请求。
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const db = JSON.parse(el("dataset").textContent);
  const cases = new Map(db.cases.map(c => [c.id,c]));
  const types = {zh:"中文问答", en:"英文问答", code:"代码生成", completion:"代码补全",
    repeat:"重复文本", json:"结构化 JSON", math:"数学推理", long:"长上下文"};
  const splits = {"core-replacement":"替代集",holdout:"留出集",extension:"扩展集"};
  const modes = {hardware:"硬件感知", cost:"实测成本", acceptance:"接受率",
    fixed2:"固定 K = 2", fixed4:"固定 K = 4", fixed8:"固定 K = 8"};
  const reasons = {fixed:"固定长度", dwell:"最短驻留", calibrated:"设备标定与反馈",
    cost:"实测单位成本", sample:"初次测量", explore:"周期探索", cooldown:"退化冷却",
    recover:"恢复探测", acceptance:"近期接受率", pressure:"内存压力保护",
    "low-memory":"内存余量较低", hysteresis:"收益不足以切换", budget:"剩余预算保护"};
  const text = (id,str) => { el(id).textContent = str; };
  function node(tag, cls, value) {
    const x = document.createElement(tag);
    if (cls) x.className = cls;
    if (value !== undefined) x.textContent = value;
    return x;
  }
  const fmt = (v,d=2) => v.toFixed(d);
  const commas = n => n.toLocaleString("en-US");
  const oneLine = s => s.replace(/\s+/g," ").trim();
  const labels = {cpu:"CPU · 8 线程",hip:"AMD HIP · 4 线程"};
  const ui = {device:"cpu", steps:[], tick:0, ids:[], prompt:0};
  function configure() {
    for (const [category,label] of Object.entries(types)) {
      const group = document.createElement("optgroup");
      group.label = label;
      for (const c of db.cases.filter(c => c.category === category)) {
        const title = label + " · " + splits[c.split] + " " + c.id.split("-").at(-1);
        group.append(new Option(title + "　" + oneLine(c.prompt).slice(0,30), c.id));
      }
      el("case").append(group);
    }
    for (const [k,v] of Object.entries(modes)) el("mode").add(new Option(v,k));
    for (let j=0; j<5; ++j) el("trial").add(new Option("第 " + (j+1) + " 轮", String(j)));
    el("case").value = "extension-en-1";
    for (const name of ["case","mode","trial"]) el(name).onchange = () => series();
    for (const device of ["cpu","hip"]) {
      el(device).onclick = () => {
        if (device !== ui.device) { ui.device=device; series(); }
      };
    }
    el("seek").oninput = e => display(e.target.valueAsNumber-1);
    el("prev").onclick = () => display(ui.tick-1);
    el("next").onclick = () => display(ui.tick+1);
    el("reject").onclick = () => {
      for (let i=1; i<=ui.steps.length; ++i) {
        const j=(ui.tick+i)%ui.steps.length;
        if (ui.steps[j].rejected) { display(j); break; }
      }
    };
    const s=db.stats;
    text("totals","已核对 " + commas(s.requests) + " 次请求与 " + commas(s.rounds) +
      " 轮投机循环，含 " + commas(s.rejected_rounds) + " 轮拒绝和 " + commas(s.bonus_rounds) + " 轮全收。");
    text("source","冻结提交 " + db.source + "　·　替代集 24 条 / 独立留出 16 条 / 扩展 8 条　·　同设备、同提示、同轮次对照");
    series();
  }
  function unpack(data) {
    let emitted=1;
    return data.map(([k,n,a,match,why,draft,d,v,r,wall,mem]) => {
      const x={k,n,a,match,reason:db.reasons[why],draft,d,v,r,wall,mem,
        start:emitted, ctx:ui.prompt+emitted, rejected:n>a};
      emitted+=a+1;
      return x;
    });
  }
  function series() {
    const id=el("case").value, mode=el("mode").value, rep=Number(el("trial").value);
    const meta=cases.get(id), source=db.devices[ui.device][id];
    for (const dev of ["cpu","hip"]) el(dev).setAttribute("aria-pressed", String(dev===ui.device));
    const [baseline,calls] = source.runs.baseline[rep];
    const [ms,forward,rows,ttft,raw] = source.runs[mode][rep];
    ui.ids=source.ids; ui.prompt=meta.length; ui.steps=unpack(raw);
    text("scope",labels[ui.device] + "　·　该策略全组加速比 " + fmt(db.summaries[ui.device][mode],3) + "×");
    text("promptTitle",ui.prompt + " 项输入　" + oneLine(meta.prompt).slice(0,118));
    text("prompt",meta.prompt);
    text("latency","贪心 " + fmt(baseline) + " ms　→　" + modes[mode] + " " + fmt(ms) + " ms");
    text("speed",fmt(baseline/ms,3) + "×");
    el("speed").classList.toggle("slower",baseline<ms);
    text("calls","目标前向 " + calls + " → " + forward + " 次　·　共 " + rows + " 行　·　首项耗时 " + fmt(ttft) + " ms");
    el("seek").max=String(ui.steps.length);
    el("reject").disabled=!ui.steps.some(s=>s.rejected);
    const chart=el("columns");
    chart.replaceChildren();
    ui.steps.forEach((s,i) => {
      const button=node("button");
      button.type="button";
      button.setAttribute("aria-label","第 "+(i+1)+" 轮，K 为 "+s.k+"，提出 "+s.n+"，接受 "+s.a);
      const bars=node("span","bars");
      for (const [kind,height] of [["requested",s.k],["proposed",s.n],["accepted",s.a]]) {
        if (height===0) continue;
        const part=node("em",kind);
        part.style.height=(height*12.5)+"%";
        bars.append(part);
      }
      button.append(bars,node("b",null,i+1));
      button.onclick=() => display(i);
      chart.append(button);
    });
    // 默认展示候选最多的部分拒绝轮，便于观察失效尾部。时延仍显示完整请求。
    const partial=ui.steps.reduce((best,s,index) => {
      if (!s.a || !s.rejected) return best;
      return best<0 || s.n>ui.steps[best].n ? index : best;
    },-1);
    const proposed=ui.steps.findIndex(s=>s.n>0);
    display(partial>=0 ? partial : Math.max(0,proposed));
  }
  function ticks() {
    const chart=el("columns"), n=ui.steps.length;
    const gap=Math.max(1,Math.ceil(38*n/Math.max(chart.clientWidth,180)));
    [...chart.children].forEach((bar,i) => {
      const active=i===ui.tick;
      bar.setAttribute("aria-pressed",String(active));
      bar.lastChild.hidden = !active && (i%gap!==0 || Math.abs(i-ui.tick)<gap);
    });
  }
  function display(i) {
    const n=ui.steps.length;
    if (i<0 || i>=n) return;
    ui.tick=i;
    ticks();
    const s=ui.steps[i];
    el("seek").value=String(i+1);
    el("prev").disabled=i===0;
    el("next").disabled=i===n-1;
    text("step","第 "+(i+1)+" / "+n+" 轮");
    const tag=s.rejected ? "拒绝并修正" : s.n ? "全收与奖励" : "单行解码";
    text("verdict",tag);
    text("reason","K = "+s.k+"　·　"+(reasons[s.reason]||s.reason)+"　·　后缀匹配 "+s.match+" 项");
    text("cost",fmt(s.wall,3)+" ms");
    const account=el("account");
    account.replaceChildren();
    for (const [key,val] of [
      ["计算前","KV "+(s.ctx-1)+" / 提交 "+s.ctx],
      [s.n?"一次批验":"单行前向","KV "+(s.ctx+s.n)+" / "+(s.n+1)+" 行"],
      ["结算后","KV "+(s.ctx+s.a)+" / 提交 "+(s.ctx+s.a+1)]
    ]) {
      const col=node("div");
      col.append(node("small",null,key),node("b",null,val));
      account.append(col);
    }
    const batch=el("batch");
    batch.replaceChildren();
    function item(kind,name,id) {
      const box=node("div","item "+kind);
      box.append(node("span",null,name),node("b",null,id));
      batch.append(box);
    }
    item("pending","待计算",ui.ids[s.start-1]);
    s.draft.forEach((id,j) => {
      if (j>=s.n) item("cut","未送验",id);
      else if (j<s.a) item("accept","接受 "+(j+1),id);
      else item("discard",j===s.a?"首次拒绝":"丢弃",id);
    });
    const bonus=ui.ids[s.start+s.a];
    item("new",s.rejected?"修正":s.n?"奖励":"预测",bonus);
    let verdict;
    if (s.rejected) {
      verdict="第 "+(s.a+1)+" 个候选 "+s.draft[s.a]+" 与目标预测 "+bonus+" 不同。保留 "+s.a+
        " 个命中项，撤销 "+(s.n-s.a)+" 行 KV。";
    } else if (s.n) {
      verdict="全部 "+s.a+" 个候选通过。最后一行同时预测了奖励项 "+bonus+"，无需再做一次前向。";
    } else {
      verdict=(s.start+1===ui.ids.length?"仅余一个输出位置。":!s.k?"策略本轮关闭投机。":s.draft.length?"收益筛选裁掉了所有候选。":"历史中没有可复制的后缀。")+
        "只处理上轮待计算的 ID，得到 "+bonus+"。";
    }
    text("explain",verdict+"新预测已提交，"+(i===n-1?"本次请求到达上限，随后清空缓存。":"它的 KV 将在下一轮写入。"));
    const time=el("times");
    time.replaceChildren();
    for (const [name,value] of [["草稿",fmt(s.d,4)+" ms"],["验证",fmt(s.v,3)+" ms"],
        ["结算",fmt(s.r,4)+" ms"],["每项",fmt(s.wall/(s.a+1),3)+" ms"],
        ["可用内存比例",s.mem<0?"未采集":fmt(s.mem*100,1)+"%"]]) {
      const span=node("span",null,name+" ");
      span.append(node("b",null,value));
      time.append(span);
    }
    text("match",ui.ids.length+" 个 ID 与同设备贪心一致");
    const cells=el("tokens");
    ui.ids.forEach((id,j) => {
      let b=cells.children[j];
      if (!b) {
        b=node("button");
        b.type="button";
        b.onclick=() => display(ui.steps.findIndex(x=>j>=x.start && j<=x.start+x.a));
        cells.append(b);
      }
      b.className=j<s.start ? "old":j<s.start+s.a?"accept":j===s.start+s.a?"new":"future";
      b.textContent=id;
      b.disabled=j===0;
      const role={old:"之前已提交",accept:"本轮接受",new:"本轮新预测",future:"之后产生"};
      b.setAttribute("aria-label","第 "+(j+1)+" 项，ID "+id+"，"+(j?role[b.className]:"预填充"));
    });
  }
  configure();
  window.addEventListener("resize",ticks);
})();
