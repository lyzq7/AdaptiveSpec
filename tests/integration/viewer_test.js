(() => {
  let checks=0;
  try {
    const g=id=>document.getElementById(id);
    const assert=(v,m)=>{checks++;if(!v)throw Error(m);};
    const set=(id,val)=>{g(id).value=val;g(id).dispatchEvent(new Event("change"));};
    const nodeValue=id=>g(id).textContent;
    const db=JSON.parse(g("dataset").textContent);
    const initial = nodeValue("step");
    assert(initial === "第 11 / 22 轮", initial);
    assert(nodeValue("account").includes("KV 31 / 提交 32"),"initial");
    assert(nodeValue("account").includes("KV 37 / 提交 38"),"settlement");
    assert(g("batch").querySelectorAll(".accept").length===5,"accepted");
    assert(g("batch").querySelectorAll(".discard").length===3,"invalid suffix");
    assert(g("batch").querySelector(".new b").textContent==="1140","corrected token");
    g("prev").click();assert(nodeValue("verdict")==="全收与奖励","bonus");
    g("next").click();assert(nodeValue("step")===initial,"next");
    g("reject").click();assert(nodeValue("step")!==initial && nodeValue("verdict")==="拒绝并修正","next rejection");
    g("seek").value=1; g("seek").dispatchEvent(new Event("input"));
    assert(g("prev").disabled&&nodeValue("verdict")==="单行解码","first");
    g("tokens").lastChild.click();assert(g("next").disabled,"last");
    g("columns").children[10].click();assert(nodeValue("step")===initial,"chart button");
    assert(g("case").options.length===48 && g("mode").options.length===6,"public selection");
    const layout=()=> {
      assert(document.documentElement.scrollWidth<=innerWidth+1,"overflow "+document.documentElement.scrollWidth+"/"+innerWidth);
      for (const sel of ["#step",".item","#tokens button",".account>div","button:not([id]) b"]) {
        for (const target of document.querySelectorAll(sel)) {
          if (target.clientWidth) assert(target.scrollWidth<=target.clientWidth+1,sel+" overflow "+target.scrollWidth+"/"+target.clientWidth);
        }
      }
    };
    layout();
    for (let j=0;j<48;j++) {
      const hw=j%2?"hip":"cpu";g(hw).click();
      const id=g("case").options[j].value;
      set("case",id);
      const mode=g("mode").options[j%6].value;
      set("mode",mode);set("trial",String(j%5));
      const readings=db.devices[hw][id];
      const seq=readings.runs[mode][j%5][4];
      assert(g("columns").children.length===seq.length,"events");
      const k=Math.floor(seq.length/2);
      g("columns").children[k].click();
      const step=seq[k];
      assert(g("batch").querySelectorAll(".accept").length===step[2],id+": accept");
      assert(g("batch").querySelectorAll(".discard").length===step[1]-step[2],id+": reject");
      assert(g("batch").querySelectorAll(".cut").length===step[5].length-step[1],id+": trim");
      assert(Number(g("tokens").lastChild.textContent)===readings.ids.at(-1),id+": output");
      layout();
    }
    window.parent.postMessage("QA-PASS-"+checks+"-"+innerWidth, "*");
  } catch (err) {
    window.parent.postMessage("QA-FAIL-"+checks+"-"+err.message, "*");
  }
})();
