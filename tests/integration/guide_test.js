// 注入独立的临时副本。只读取本地页面，禁止发出网络请求。
(async()=>{
  let n=0;
  parent.postMessage('RUNNING','*');
  function expect(ok,msg){
    if(!ok)throw new Error(msg);
    n++;
  }
  try{
    expect(order.length===36&&Object.keys(pages).length===36,"article-count");
    expect(new Set(order).size===order.length&&Object.keys(sources).length>=75,"source-count");
    const allImages=new Set(),visit=new Set();
    let math=0,figures=0;
    for(const key of order){
      render(key);
      const a=$("article");
      expect($("pageTitle").textContent===pages[key].title,"title-"+key);
      expect(a.innerText.length>=200,"missing-body-"+key);
      expect(!a.querySelector("script,iframe,object,form,embed"),"active-"+key);
      expect(!a.innerText.includes("@@TYPESCRIPT"),"typesetting-"+key);
      expect(document.documentElement.scrollWidth<=innerWidth+1,"scroll-"+key+"-"+document.documentElement.scrollWidth);
      expect(a.scrollWidth<=a.clientWidth+2,"article-"+key+"-"+a.scrollWidth+"-"+a.clientWidth);
      expect($("nav").scrollWidth<=$("nav").clientWidth+1,"side-"+key);
      for(const link of a.querySelectorAll("a")){
        const href=link.getAttribute("href");
        if(href.startsWith("#src/")){
          const file=decodeURIComponent(href.slice(5));
          visit.add(file);
          expect(has(sources,file),"source-"+file);
        }else if(href.startsWith("#"))expect(has(pages,href.slice(1)),href);
        else expect(href.startsWith("https://")&&link.rel.includes("noreferrer"),"external");
      }
      if(ids.includes(key)){
        $("lab").open=true;
        expect($("cmd").textContent.includes("scripts/lab.py "+key+" --gdb"),"command-"+key);
        expect($("symbol").textContent.startsWith("aspec::"),"symbol-"+key);
        expect($("lab").scrollWidth<=$("lab").clientWidth+1,"lab-"+key);
      }
      math+=a.querySelectorAll("math").length;
      for(const formula of a.querySelectorAll(".formula .katex")){
        expect(formula.scrollWidth<=formula.clientWidth+1,"formula-"+key+"-"+formula.scrollWidth+"-"+formula.clientWidth);
      }
      for(const img of a.querySelectorAll("img"))allImages.add(img.src);
      for(const node of a.querySelectorAll(".flow")){
        figures++;
        expect(!!node.querySelector(".mermaid-code"),"source view");
        if(node.querySelector(".direction")){
          const img=node.querySelector("img"),old=img.src;
          node.querySelector(".direction").click();
          expect(img.src!==old,"diagram direction");
          allImages.add(img.src);
        }
      }
    }
    expect(visit.size===Object.keys(sources).length,"unreachable file");
    expect(math>=76&&figures===22,"media totals "+math+"-"+figures);
    parent.postMessage("IMAGE|"+n+"|"+allImages.size,"*");
    await Promise.all([...allImages].map(src=>new Promise((resolve,reject)=>{
      expect(src.startsWith("data:image/"),"external media");
      const img=new Image();
      img.onload=()=>{
        if(img.naturalWidth<10||img.naturalHeight<10){reject(new Error("image dimensions"));return;}
        n++;resolve();
      };
      img.onerror=()=>reject(new Error("image parse failure"));
      img.src=src;
      img.hidden=true;document.body.append(img);
    })));
    expect(allImages.size===40,"all images "+allImages.size);
    for(const file of visit){
      openCode(file);
      const raw=document.createElement("pre");
      raw.innerHTML=sources[file];
      expect($("detail").textContent===raw.textContent.replace(/\n$/,""),"copy-text-"+file);
      $("close").click();
    }
    render("10");
    $("article").querySelector(".source").click();
    expect($("reader").open&&$("dialogTitle").textContent==="src/verifier/verify.cpp","dialog");
    expect($("detail").innerText.includes("Verdict verify"),"code");
    expect($("detail").querySelectorAll(".line").length>=20,"lines");
    $("close").click();
    $("article").querySelector(".mermaid-code").click();
    expect($("detail").innerText.includes("flowchart TD"),"diagram source");
    $("close").click();
    $("article").querySelector(".zoom").click();
    expect($("reader").open&&$("detail").querySelector("img"),"zoom");
    $("close").click();
    $("query").value="verify.cpp";$("query").oninput();
    expect($("found").querySelector("a.file").textContent.includes("verify.cpp"),"search file");
    $("query").value="回滚";$("query").oninput();
    expect(!!$("found").querySelector("a[href='#11']"),"search article");
    $("query").value="";$("query").oninput();
    if(mobile.matches){
      $("navToggle").click();
      expect($("nav").classList.contains("open"),"nav open");
      $("scrim").click();
      expect(!$("nav").classList.contains("open"),"nav close");
    }
    expect(performance.getEntriesByType("resource").every(e=>!e.name.startsWith("http")),"network");
    parent.postMessage("PASS|"+n+"|"+innerWidth,"*");
  }catch(err){parent.postMessage("FAIL|"+n+"|"+String(err).slice(0,160),"*");}
})();
