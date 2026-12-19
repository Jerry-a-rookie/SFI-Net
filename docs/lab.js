const $=id=>document.getElementById(id), n=8, arr=(f,l=n)=>Array.from({length:l},(_,i)=>f(i)), mat=f=>arr(i=>arr(j=>f(i,j))), I=mat((i,j)=>+(i===j)), tr=a=>mat((i,j)=>a[j][i]), sum=a=>a.reduce((x,y)=>x+y,0), mul=(a,b)=>mat((i,j)=>{let v=0;for(let k=0;k<n;k++)v+=a[i][k]*b[k][j];return v}), add=(a,b,s=1,t=1)=>mat((i,j)=>a[i][j]*s+b[i][j]*t), norm=a=>Math.hypot(...a.flat()), max=a=>Math.max(...a.flat().map(Math.abs))
function eig(A){
 let a=structuredClone(A),u=structuredClone(I)
 for(let z=0;z<1000;z++){
  let p=0,q=1
  for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if(Math.abs(a[i][j])>Math.abs(a[p][q])){p=i;q=j}
  if(Math.abs(a[p][q])<1e-14)break
  let t=.5*Math.atan2(2*a[p][q],a[q][q]-a[p][p]),c=Math.cos(t),s=Math.sin(t),r=structuredClone(I)
  r[p][p]=r[q][q]=c;r[p][q]=s;r[q][p]=-s
  a=mul(tr(r),mul(a,r));u=mul(u,r)
 }
 let order=arr(i=>i).sort((i,j)=>a[i][i]-a[j][j])
 return {v:order.map(i=>a[i][i]),u:mat((i,j)=>u[i][order[j]])}
}
const preset=z=>mat((i,j)=>{
 let a=Math.min(i,j),b=Math.max(i,j),d=b-a
 return i==j?0:z==0? (Math.floor(i/4)==Math.floor(j/4)?.99-.08*d:(a==3&&b==4?.82:.04)):z==1?(d==1||d==7?.9:.08):.12+.85*Math.abs(Math.sin(34*a+13*b))
})
function graph(a,k){
 let keep=a.map(row=>arr(i=>i).sort((i,j)=>row[j]-row[i]).slice(0,k))
 let w=mat((i,j)=>i===j?1:a[i][j]*(+keep[i].includes(j)+ +keep[j].includes(i))/2),d=w.map(sum)
 return {w,L:mat((i,j)=>I[i][j]-w[i][j]/Math.sqrt(d[i]*d[j]))}
}
const reference=eig(arr(i=>graph(preset(i),3).L,3).reduce((a,b)=>add(a,b)).map(r=>r.map(x=>x/3)))
let A,pos,pair,bands,weights,frequency,drag
const colors=['#376bc0','#008d79','#d47027','#8963b8','#b94766']
function response(x){
 let t=x/2,h=1-t
 if(bands==2)return [h,t]
 if(bands==5)return [h**4,4*t*h**3,6*t*t*h*h,4*t**3*h,t**4]
 let f=z=>sum(weights.map((w,i)=>w*z**(i+2)))
 return [f(h),1-f(h)-f(t),f(t)]
}
function explicit({u,v},b){
 return mul(mat((i,j)=>u[i][j]*response(v[j])[b]),tr(u))
}
function recurrence(L,b){
 let X=add(L,I,1,-1),prev=I,curr=X,y=mat(()=>0)
 for(let k=0;k<=4;k++){
  let c=sum(arr(j=>{let t=(j+.5)*Math.PI/5;return response(1+Math.cos(t))[b]*Math.cos(k*t)},5))*(k?2:1)/5
  y=add(y,k?curr:prev,1,c)
  if(k)[prev,curr]=[curr,add(mul(X,curr),prev,2,-1)]
 }
 return y
}
const txt=(x,y,v,c='#58718a',size=12)=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" text-anchor="middle" font-size="'+size+'">'+v+'</text>'
const line=(x,y,X,Y,c='#e3eaf1',w=1)=>'<line x1="'+x+'" y1="'+y+'" x2="'+X+'" y2="'+Y+'" stroke="'+c+'" stroke-width="'+w+'"/>'
function draw(w){
 let s=''
 w.forEach((r,i)=>r.forEach((v,j)=>{if(j>i&&v>0)s+=line(...pos[i],...pos[j],'#91aecb',.6+v*3)}))
 if(w[pair[0]][pair[1]])s+=line(...pos[pair[0]],...pos[pair[1]],'#df853c',1+w[pair[0]][pair[1]]*3)
 $('graph').innerHTML=s+pos.map(([x,y],i)=>'<g data-id="'+i+'"><circle cx="'+x+'" cy="'+y+'" r="14" stroke="white" stroke-width="2" fill="'+(pair.includes(i)?'#cb681e':i<4?'#255789':'#098777')+'"/>'+txt(x,y+4,i+1,'white')+'</g>').join('')
 $('edge').textContent='Score  '+(pair[0]+1)+' ↔ '+(pair[1]+1)
 $('weight').value=A[pair[0]][pair[1]]
 $('wv').value=(+$('weight').value).toFixed(2)
}
function curve(v){
 let s=''
 for(let i=0;i<5;i++){
  let y=172-36*i,x=36+i*120
  s+=line(36,y,516,y)+txt(16,y+4,i/4)+txt(x,195,i/2)+line(x,28,x,172)
 }
 for(const x of v)s+=line(36+x*240,172,36+x*240,179,'#143556',2)
 for(let b=0;b<bands;b++){
  let d=arr(i=>(36+i*2.4)+','+(172-144*response(i/100)[b]),201).join(' ')
  s+='<polyline points="'+d+'" fill="none" stroke="'+colors[b]+'" stroke-width="2.8"/>'
 }
 let x=36+frequency*240
 s+=line(x,23,x,172,'#63778c')+txt(Math.max(46,Math.min(x,495)),15,'λ = '+frequency.toFixed(2))
 response(frequency).forEach((v,i)=>s+='<circle cx="'+x+'" cy="'+(172-v*144)+'" r="4.5" fill="'+colors[i]+'" stroke="white"/>')
 $('curve').innerHTML=s+txt(276,216,'Normalized Laplacian eigenvalue',undefined,11)
 $('legend').innerHTML=names().map((l,i)=>'<span style="color:'+colors[i]+'">'+l+' '+response(frequency)[i].toFixed(2)+'</span>').join('')
}
function names(){return bands==3?['Low','Mid','High']:bands==2?['Low','High']:['B₀','B₁','B₂','B₃','B₄']}
let ev
function update(){
 let k=+$('top').value
 $('kv').value=k
 let {w,L}=graph(A,k)
 draw(w)
 let e=eig(L),u=e.u,b=+$('band').value
 ev=e.v
 curve(ev)
 let F=explicit(reference,b),H=explicit(e,b),P=recurrence(L,b)
 $('maps').innerHTML=[F,H,P].map((f,z)=>{
  let m=mul(tr(u),mul(f,u))
  return '<div>'+['Shared reference','Explicit sample','SFI recurrence'][z]+'<svg viewBox="0 0 160 160">'+mat((i,j)=>'<rect x="'+20*j+'" y="'+20*i+'" width="19" height="19" fill="#edf4fa"/><rect x="'+20*j+'" y="'+20*i+'" width="19" height="19" fill="#124c79" opacity="'+Math.sqrt(Math.abs(m[i][j]))+'"><title>'+Math.abs(m[i][j]).toFixed(5)+'</title></rect>').flat().join('')+'</svg></div>'
 }).join('')
 let M=mul(tr(reference.u),mul(L,reference.u)),den=norm(L)
 let stats=[den?norm(mat((i,j)=>i===j?0:M[i][j]))/den:null,den?norm(add(mul(L,F),mul(F,L),1,-1))/den:null,max(add(H,P,1,-1)),max(add(arr(i=>recurrence(L,i),bands).reduce((a,b)=>add(a,b)),I,1,-1))]
 $('stats').innerHTML=stats.map((v,i)=>'<div>'+['Reference residual','Relative commutator','Operator error','Reconstruction error'][i]+'<em>'+(v===null?'Undefined':i<2?v.toFixed(4):v.toExponential(2))+'</em></div>').join('')
}
function setup(B){
 bands=B
 for(const el of $('tabs').children)el.classList.toggle('on',+el.textContent===B)
 $('band').innerHTML=names().map((v,i)=>'<option value="'+i+'">'+v+' band</option>').join('')
 $('band').selectedIndex=B==2?0:(B-1)/2
 $('sliders').innerHTML=B==3?weights.map((w,i)=>'<label>Order '+(i+2)+'<input type="range" min="0" max="1" step=".001" value="'+w+'"><output></output></label>').join(''):''
 $('hint').textContent=B==3?'Adjust one order to redistribute the others. Black ticks mark sample eigenvalues.':'Fixed fourth-order Bernstein grouping. Black ticks mark sample eigenvalues.'
 const sliders=[...$('sliders').querySelectorAll('input')]
 function sync(){sliders.forEach((s,i)=>{s.value=weights[i];s.nextSibling.value=(weights[i]*100).toFixed(1)+'%'})}
 sliders.forEach((s,i)=>s.oninput=()=>{
  let v=+s.value,d=1-weights[i]
  weights=weights.map((w,j)=>j==i?v:(1-v)*(d<1e-9?.5:w/d));sync();update()
 })
 sync();update()
}
function reset(){
 $('top').value=3
 A=preset($('preset').selectedIndex)
 pos=[[43,76],[103,27],[145,101],[128,161],[211,40],[298,83],[252,162],[196,102]]
 pair=[3,4];frequency=.74;weights=[.2,.3,.5];setup(3)
}
$('preset').onchange=reset
$('reset').onclick=()=>{$('preset').selectedIndex=0;reset()}
$('weight').oninput=()=>{let [i,j]=pair;A[i][j]=A[j][i]=+$('weight').value;update()}
$('top').oninput=$('band').onchange=update
for(const el of $('tabs').children)el.onclick=()=>setup(+el.textContent)
const point=(e,id)=>new DOMPoint(e.clientX,e.clientY).matrixTransform($(id).getScreenCTM().inverse())
$('curve').onpointermove=$('curve').onpointerdown=e=>{frequency=Math.max(0,Math.min(2,(point(e,'curve').x-36)/240));curve(ev)}
$('graph').onpointerdown=e=>{
 let g=e.target.closest('g')
 if(g){drag={id:+g.dataset.id,x:e.clientX,y:e.clientY};$('graph').setPointerCapture(e.pointerId)}
}
$('graph').onpointermove=e=>{
 if(!drag||Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<4)return
 drag.moved=true
 let p=point(e,'graph')
 pos[drag.id]=[Math.max(15,Math.min(325,p.x)),Math.max(15,Math.min(181,p.y))]
 draw(graph(A,+$('top').value).w)
}
$('graph').onpointerup=()=>{
 if(drag&&!drag.moved&&drag.id!=pair[1])pair=[pair[1],drag.id]
 drag=null;update()
}
$('graph').onpointercancel=()=>drag=null
reset()
