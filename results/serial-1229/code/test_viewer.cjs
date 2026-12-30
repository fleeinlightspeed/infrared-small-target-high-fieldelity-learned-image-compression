// Test the data and event handlers without opening a browser or needing external dependencies.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),vm=require('node:vm');
const html=fs.readFileSync(path.join(__dirname,'../VIEW.html'),'utf8');
const ids={},detail={open:false};
class El{
 constructor(){this.value='';this.children=[];this.style={};this.textContent=''}
 append(...x){this.children.push(...x)}
 appendChild(x){this.children.push(x)}
 replaceChildren(...x){this.children=x}
 scrollIntoView(){}
 closest(x){assert.equal(x,'details');return detail}
}
for(const [,k] of html.matchAll(/ id="([^"]+)"/g)){
 assert(!ids[k]);ids[k]=new El()
}
ids.split.value='test';ids.sort.value='time';ids.order.value='gain';
const dom={getElementById:k=>ids[k],createElement:()=>new El()};
const script=html.split('<script>')[1].split('</script>')[0];
const context=vm.createContext({document:dom});
vm.runInContext(script,context);
for(const split of ['test','hold']){
 ids.split.value=split;ids.split.onchange();
 const s=vm.runInContext('cfg',context),a=Object.entries(s.arms);
 const n=s.names.length;
 assert.equal(n,split==='hold'?64:664);
 assert.equal(ids.table.children.length,a.length);
 for(const [k,v] of a){
   assert.equal(v.m.oversize,0);assert.equal(v.r.length,n);assert(v.r.every((r,i)=>r[1]<=s.l[i][1]));
   ids.arm.value=k;ids.base.value='L';ids.arm.onchange();
   assert.equal(Number(ids.stats.children[0].children[1].textContent),Number(v.m.gain.toFixed(3)));
   ids.base.value=v.m.parent;ids.base.onchange();
   if(!ids.swap.disabled){ids.swap.onclick();assert.equal(ids.base.value,k);ids.swap.onclick()}
 }
 detail.open=true;detail.ontoggle();assert.equal(ids.pictures.children.length,n);
 const key=split==='test'?'E01':'Q07';
 ids.arm.value=key;ids.base.value='L';ids.arm.onchange();
 const cash=s.arms[key].m;
 for(const [mode,num] of [['bytes',cash.byte_returns],['kept',cash.L_equal],['edited',n-cash.L_equal],['down',cash.worse],['',n]]){
   ids.result.value=mode;ids.result.onchange();assert.equal(ids.pictures.children.length,num);
   if(mode==='bytes')assert(ids.pictures.children.every(r=>r.children[8].textContent.includes('回退')));
 }
 ids.filterImage.value=s.names[0];ids.filterImage.oninput();assert.equal(ids.pictures.children.length,1);detail.open=false;
 ids.zero.value='zero';ids.zero.oninput();assert.equal(ids.table.children.length,a.filter(x=>!x[1].m.max_synth).length);
 ids.sort.value='gain';ids.sort.oninput();ids.table.children[0].onclick({target:null});
 ids.search.value='does-not-exist-999';ids.search.oninput();assert.equal(ids.table.children.length,0);
 console.log(split,a.length,'verified',n,'images each')
}

const options=vm.runInContext('presets',context)
assert.equal(options.length,17)
let bands=0
for(const [split,k,b] of options){
 ids.preset.value=[split,k,b].join('/');ids.preset.onchange();
 assert.equal(ids.split.value,split);assert.equal(ids.arm.value,k);assert.equal(ids.base.value,b);
 assert.equal(ids.preset.value,[split,k,b].join('/'))
 assert(ids.sizes.textContent.includes(split==='hold'?'34 个':'368 个'))
 assert(!ids.sizes.textContent.includes('NaN'));assert(ids.sizes.textContent.includes('单项 95% 区间'))
 assert(ids.stats.children[0].children[2].textContent.includes('95% 区间'))
 if(ids.band.textContent){
   bands++;assert.equal(split,'hold');assert(ids.band.textContent.includes('同时区间'))
   ids.swap.onclick();assert(ids.band.textContent.includes('同时区间'))
 }
 if(k==='X09'&&b==='M07'){ids.arm.value=k;ids.base.value=b;ids.arm.onchange();ids.order.value='loss';detail.open=true;detail.ontoggle();assert.equal(ids.pictures.children[0].children[0].textContent,'001327.png');detail.open=false}
}
assert.equal(bands,8)
console.log(options.length,'preset comparisons,',bands,'simultaneous intervals and largest X09 loss verified')
