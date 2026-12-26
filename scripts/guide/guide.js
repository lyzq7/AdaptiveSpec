"use strict";
const $=id=>document.getElementById(id);
const {pages,sources,charts,diagrams}=JSON.parse($("data").textContent);
$("data").remove();
const mobile=matchMedia("(max-width:850px)");
const ids=Array.from({length:21},(_,i)=>String(i).padStart(2,"0"));
const groups=[
  ["从这里开始",ids.slice(0,3)],
  ["Transformer 与推理",ids.slice(3,8)],
  ["投机解码",ids.slice(8,15)],
  ["设备与工程",ids.slice(15)],
  ["上机与参考",["README","WSL","DEMO","API","source-reading-guide","handbook-map","design-decisions"]],
  ["实测与验收",["BENCHMARK_REPORT","experiments","FINAL_REPORT","LIMITATIONS","RESUME","TASKS","STATUS","AGENTS"]]
];
const order=groups.flatMap(([_,items])=>items);
const has=(obj,key)=>Object.prototype.hasOwnProperty.call(obj,key);
const text=(tag,str,cls)=>{
  const elem=document.createElement(tag);
  if(cls)elem.className=cls;
  elem.textContent=str;
  return elem;
};
if(location.pathname.endsWith("AdaptiveSpec-guide.html")) $("trace").href="./AdaptiveSpec-trace.html";
let current, headings=[],activeIndex=-1;
const entry=(key)=>{
  const a=document.createElement("a");
  a.href="#"+key;
  if(ids.includes(key)) a.append(text("span",key,"index"));
  a.append(text("span",pages[key].title));
  return a;
};
const searchable={};
for(const [group,items] of groups){
  $("menu").append(text("div",group,"group"));
  for(const key of items){
    const node=document.createElement("template");
    node.innerHTML=pages[key].html;
    searchable[key]=[key,pages[key].title,pages[key].file,pages[key].symbol||"",node.content.textContent].join(" ").toLowerCase();
    $("menu").append(entry(key));
  }
}
function sync(){
  document.querySelectorAll("#menu a,#found a,.links a:not(.trace)").forEach(a=>{
    const active=a.hash==="#"+current;
    a.classList.toggle("active",active);
    if(active) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  });
  const nav=$("nav"),a=$("menu").querySelector(".active");
  if(a&&(a.offsetTop<nav.scrollTop+76||a.offsetTop+a.offsetHeight>nav.scrollTop+nav.clientHeight))
    nav.scrollTop=a.offsetTop-130;
}
function fold(show){
  $("nav").classList.toggle("open",show);
  $("scrim").hidden=!show;
  $("navToggle").setAttribute("aria-expanded",String(show));
  $("navToggle").setAttribute("aria-label",show?"收起目录":"打开目录");
  sync();
}
$("navToggle").onclick=()=>fold(!$("nav").classList.contains("open"));
$("scrim").onclick=()=>fold(false);
mobile.addEventListener("change",()=>fold(false));
$("query").oninput=()=>{
  const term=$("query").value.toLowerCase().trim(),results=$("found");
  $("menu").hidden=Boolean(term);
  results.hidden=!term;
  results.replaceChildren();
  $("nav").scrollTop=0;
  if(!term){sync();return;}
  const related=order.filter(k=>searchable[k].includes(term));
  const files=Object.keys(sources).filter(k=>k.toLowerCase().includes(term)).sort();
  results.append(text("div",related.length+" 篇相关文档","group"));
  for(const k of related)results.append(entry(k));
  results.append(text("div",files.length+" 个相关文件","group"));
  for(const file of files){
    const a=text("a",file,"file");
    a.href="#src/"+encodeURI(file);
    results.append(a);
  }
  sync();
};
$("query").onkeydown=e=>{
  if(e.key==="Enter"&&$("query").value.trim())$("found").querySelector("a")?.click();
};
document.addEventListener("keydown",e=>{
  if($("reader").open)return;
  if(e.key==="/"&&document.activeElement!==$("query")&&!e.ctrlKey&&!e.metaKey&&!e.altKey){
    e.preventDefault();
    if(mobile.matches)fold(true);
    $("query").focus();
    $("query").select();
  }
  if(e.key==="Escape"){
    if($("query").value){$("query").value="";$("query").oninput();}
    else if(mobile.matches)fold(false);
    $("query").blur();
  }
});
const plainCopy=async(node,button)=>{
  const s=node.textContent.replace(/\n$/,"");
  const before=button.textContent;
  try{
    await navigator.clipboard.writeText(s);
    button.textContent="已复制";
    setTimeout(()=>{button.textContent=before;},1600);
  }catch{
    const range=document.createRange();range.selectNodeContents(node);
    const selection=window.getSelection();selection.removeAllRanges();selection.addRange(range);
    button.textContent="按 Ctrl+C";
    setTimeout(()=>{button.textContent=before;},2600);
  }
};
function pop(title,content,isImage=false){
  $("dialogTitle").textContent=title;
  $("copyCode").hidden=isImage;
  $("detail").replaceChildren(content);
  $("detail").classList.toggle("preview",isImage);
  if(!$("reader").open)$("reader").showModal();
  $("detail").scrollTo(0,0);
}
function openCode(file,anchor){
  if(!has(sources,file))return;
  const pre=text("pre","","hl");
  const code=document.createElement("code");
  // Pygments 的 nowrap 模式把每个 token 转成一段独立的、已转义的行内元素。
  const lines=sources[file].replace(/\n$/,"").split("\n");
  // 源码里的换行是原始文本的一部分，随后复制和定位都要保留。
  code.innerHTML=lines.map(line=>'<span class="line">'+line+'</span>').join("\n");
  pre.append(code);
  pop(file,pre);
  const suffix=(anchor||"").split("::").pop().replace(/\(\)$/,"");
  if(suffix.length>=3){
    const target=[...code.children].find(line=>line.textContent.includes(suffix+"("))||
      [...code.children].find(line=>line.textContent.includes(suffix));
    if(target){target.classList.add("marked");$("detail").scrollTop=Math.max(0,target.offsetTop-155);}
  }
}
$("close").onclick=()=>$("reader").close();
$("reader").onclick=e=>{if(e.target===$("reader"))$("reader").close();};
function flow(figure,vertical){
  const spec=diagrams[figure.dataset.flow];
  const draw=(vertical&&spec.vertical)||spec.normal;
  const img=figure.querySelector("img");
  img.src=draw.src; img.width=draw.width;
  figure.classList.toggle("tall",draw===spec.vertical);
  const dir=figure.querySelector(".direction");
  if(dir)dir.textContent=draw===spec.vertical?"横向排版":"纵向排版";
}
function imagePreview(button){
  const original=button.querySelector("img");
  const preview=document.createElement("img");
  preview.alt=original.alt;
  preview.src=original.src;
  if(button.closest(".flow"))preview.style.width=Math.max(560,Number(original.width)*1.5)+"px";
  pop(original.alt,preview,true);
}
document.addEventListener("click",e=>{
  const a=e.target.closest("a");
  if(a&&a.getAttribute("href").startsWith("#src/")){
    e.preventDefault();
    fold(false);
    openCode(decodeURIComponent(a.hash.slice(5)),a.textContent);
    return;
  }
  if(a&&a.getAttribute("href").startsWith("#")&&has(pages,a.hash.slice(1))){
    fold(false);
    if(a.hash==="#"+current){e.preventDefault();window.scrollTo(0,0);}
    return;
  }
  const b=e.target.closest("button");if(!b)return;
  if(b.matches("[data-copy]")){
    const node=b.id==="copyCode"?$("detail").querySelector("pre"):b.closest(".command,.example").querySelector("code");
    plainCopy(node,b);
  }else if(b.matches(".direction")){
    const f=b.closest(".flow");flow(f,!f.classList.contains("tall"));
  }else if(b.matches(".zoom"))imagePreview(b);
  else if(b.matches(".mermaid-code")){
    pop("Mermaid · "+pages[current].title,text("pre",diagrams[b.closest(".flow").dataset.flow].raw,"hl"));
  }
});
function highlightHeading(){
  const after=headings.findIndex(node=>node.getBoundingClientRect().top>120);
  const i=after<0?headings.length-1:Math.max(0,after-1);
  if(i===activeIndex)return;
  [...$("sections").querySelectorAll("a")].forEach((a,j)=>a.classList.toggle("current",i===j));
  activeIndex=i;
}
function render(key=location.hash.slice(1)){
  current=has(pages,key)?key:"00";
  if($("reader").open)$("reader").close();
  const doc=pages[current], article=$("article");
  const lesson=ids.includes(current);
  document.title=doc.title+" · AdaptiveSpec";
  $("pageTitle").textContent=doc.title;
  $("filename").textContent=doc.file;
  $("trail").textContent=lesson?("实验 "+current+"　/　"+groups.find(g=>g[1].includes(current))[0]):"AdaptiveSpec　/　"+groups.find(g=>g[1].includes(current))[0];
  $("lab").hidden=!lesson;
  $("lab").open=false;
  if(lesson){
    $("symbol").textContent=doc.symbol;$("tests").textContent=doc.tests;
    $("cmd").textContent=".\\scripts\\wsl.ps1 'python3 scripts/lab.py "+current+" --gdb'";
  }
  article.innerHTML=doc.html;
  if(lesson&&article.firstElementChild?.querySelector("a[href='#source-reading-guide']")) article.firstElementChild.remove();
  if(lesson&&article.firstElementChild?.textContent.includes("Handbook"))article.firstElementChild.classList.add("reference");
  for(const node of article.querySelectorAll("[data-chart]"))node.querySelector("img").src=charts[node.dataset.chart];
  for(const f of article.querySelectorAll(".flow")){
    const item=diagrams[f.dataset.flow];
    flow(f,Boolean(item.vertical)&&(article.clientWidth<645||item.normal.width>1.9*article.clientWidth));
  }
  headings=[...article.querySelectorAll("h2")];
  const sections=$("sections");
  sections.replaceChildren(text("strong","本页内容"));
  headings.forEach((node,i)=>{
    const link=text("a",node.textContent);
    link.href="#"+current;
    link.onclick=e=>{e.preventDefault();e.stopPropagation();node.scrollIntoView({block:"start"});};
    sections.append(link);
  });
  const pager=$("pager");pager.replaceChildren();
  const at=order.indexOf(current);
  for(const i of [at-1,at+1]){
    if(!order[i]){pager.append(document.createElement("span"));continue;}
    const a=entry(order[i]);a.prepend(text("small",i<at?"← 上一篇":"下一篇 →"));pager.append(a);
  }
  window.scrollTo(0,0);
  activeIndex=-1;highlightHeading();sync();
}
addEventListener("scroll",highlightHeading,{passive:true});
addEventListener("hashchange",()=>render());
render();
