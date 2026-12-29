const LAB=[[1,"!"],[2,"\""],[3,"#"],[4,"$"],[5,"%"],[6,"&"],[7,"'"],[8,"("],[9,")"],[10,"*"],[11,"+"],[12,","],[13,"-"],[14,"."],[15,"/"],[16,":"],[17,";"],[18,"<"],[19,"="],[20,">"],[21,"?"],[22,"@"],[23,"["],[24,"\\"],[25,"]"],[26,"^"],[27,"_"],[28,"`"],[29,"{"],[30,"|"],[31,"}"],[32,"~"],[33,"0"],[34,"1"],[35,"2"],[36,"3"],[37,"4"],[38,"5"],[39,"6"],[40,"7"],[41,"8"],[42,"9"],[43,"A"],[44,"B"],[45,"C"],[46,"D"],[47,"E"],[48,"F"],[49,"G"],[50,"H"],[51,"I"],[52,"J"],[53,"K"],[54,"L"],[55,"M"],[56,"N"],[57,"O"],[58,"P"],[59,"Q"],[60,"R"],[61,"S"],[62,"T"],[63,"U"],[64,"V"],[65,"W"],[66,"X"],[67,"Y"],[68,"Z"],[69,"a"],[70,"b"],[71,"c"],[72,"d"],[73,"e"],[74,"f"],[75,"g"],[76,"h"],[77,"i"],[78,"j"],[79,"k"],[80,"l"],[81,"m"],[82,"n"],[83,"o"],[84,"p"],[85,"q"],[86,"r"],[87,"s"],[88,"t"],[89,"u"],[90,"v"],[91,"w"],[92,"x"],[93,"y"],[94,"z"],[108,"°"],[133,"É"],[156,"à"],[163,"ç"],[164,"è"],[165,"é"],[698,"–"],[699,"—"],[703,"’"],[716,"⁰"],[18709," "]];
/* Dispatch sheet scanner. Runs in a worker on this device; nothing is sent anywhere.
   Page corners: DocAligner lcnet100 (Apache-2.0). Reading: PP-OCRv6 small (PaddleOCR, Apache-2.0). Both on onnxruntime-web (MIT).
   {id,k:'warm'}                         get the reader ready while he is still lining up the sheet
   {id,k:'find',d:rgba buffer,w,h}   ->  {id,p}   p = {q:[[x,y]x4 as 0..1, clockwise from top-left],e:edge 0..1,touch:sides cut off} or null
   {id,k:'flat',blob,q,whole}        ->  {id,blob,w,h,found,q,view}   the page cut out, flattened and cleaned up. q = corners set by hand
   {id,k:'read'}                     ->  {id,step}... then {id,lines:[{t,s,b}],w,h,turn,blob,sure}   reads the page from the last 'flat'. blob = the page turned the right way up, if it had to be. sure 0..1
   {k:'stop'}                            drop the reading in progress
   {k:'helper',port}                     another of these workers, opened as scan.js#r, that can read strips
   anything that goes wrong          ->  {id,err} */
const HELP=self.location.hash==='#r';
importScripts('ort.wasm.min.js');
ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./',self.location.href).href;
const SES={};
const model=f=>SES[f]||(SES[f]=fetch(new URL(f,self.location.href)).then(r=>{if(!r.ok)throw Error('download '+r.status);return r.arrayBuffer()}).then(b=>ort.InferenceSession.create(b,{executionProviders:['wasm']})).catch(e=>{delete SES[f];throw e}));
const cv=(w,h)=>new OffscreenCanvas(Math.max(1,Math.round(w)),Math.max(1,Math.round(h))),ctx=c=>{const x=c.getContext('2d',{willReadFrequently:true});x.imageSmoothingQuality='high';return x};
const len=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
/* ----- reading one strip of text (this part also runs in helper workers) ----- */
const CH={};LAB.forEach(l=>CH[l[0]]=l[1]);
async function readStrip(d,W){const rec=await model('rec.onnx'),P=Math.max(96,Math.ceil(W/8)*8+16),x=new Float32Array(3*48*P);for(let y=0;y<48;y++)for(let i=0;i<W;i++){const a=(y*W+i)*4,j=y*P+i;x[j]=d[a+2]/127.5-1;x[48*P+j]=d[a+1]/127.5-1;x[96*P+j]=d[a]/127.5-1}
  const o=(await rec.run({[rec.inputNames[0]]:new ort.Tensor('float32',x,[1,3,48,P])}))[rec.outputNames[0]],T=o.dims[1],N=o.dims[2],q=o.data;let s='',last=0,sc=0,n=0;
  for(let t=0;t<T;t++){const z=t*N;let bi=0,bv=q[z];for(const l of LAB)if(q[z+l[0]]>bv){bv=q[z+l[0]];bi=l[0]}if(bi&&bi!==last){s+=CH[bi];sc+=bv;n++}last=bi}
  return {t:s.trim(),s:n?sc/n:0}}
if(HELP){self.onmessage=e=>{const pt=e.data.port;let q=Promise.resolve();pt.onmessage=e=>{q=q.then(async()=>{const m=e.data;try{if(m.warm){await model('rec.onnx');return}pt.postMessage({r:await readStrip(m.d,m.W)})}catch(x){pt.postMessage({err:String(x&&x.message||x)})}})}}}
else{
/* ----- the page: four corners ----- */
function hull(p){p.sort((a,b)=>a[0]-b[0]||a[1]-b[1]);const cr=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]),half=q=>{const r=[];for(const s of q){while(r.length>1&&cr(r[r.length-2],r[r.length-1],s)<=0)r.pop();r.push(s)}r.pop();return r};
  return p.length<3?p:half(p).concat(half(p.slice().reverse()))}
function otsu(H,n){let s=0,i;for(i=0;i<256;i++)s+=i*H[i];let wb=0,sb=0,m=0,t=127;for(i=0;i<256;i++){wb+=H[i];if(!wb)continue;const wf=n-wb;if(!wf)break;sb+=i*H[i];const d=sb/wb-(s-sb)/wf,v=wb*wf*d*d;if(v>m){m=v;t=i}}return t}
const area=q=>{let a=0;for(let i=0;i<q.length;i++){const b=q[(i+1)%q.length];a+=q[i][0]*b[1]-b[0]*q[i][1]}return Math.abs(a)/2};
function quad(h){h=h.slice();while(h.length>14){let bi=0,bv=1e9;for(let i=0;i<h.length;i++){const v=area([h[(i+h.length-1)%h.length],h[i],h[(i+1)%h.length]]);if(v<bv){bv=v;bi=i}}h.splice(bi,1)}
  let best=null,ba=0;const n=h.length;for(let a=0;a<n-3;a++)for(let b=a+1;b<n-2;b++)for(let c=b+1;c<n-1;c++)for(let d=c+1;d<n;d++){const q=[h[a],h[b],h[c],h[d]],v=area(q);if(v>ba){ba=v;best=q}}return best}
/* top-left first, then clockwise */
function orderQ(q){const cx=q.reduce((a,p)=>a+p[0],0)/4,cy=q.reduce((a,p)=>a+p[1],0)/4,s=q.slice().sort((a,b)=>Math.atan2(a[1]-cy,a[0]-cx)-Math.atan2(b[1]-cy,b[0]-cx));let k=0,m=1e9;s.forEach((p,i)=>{if(p[0]+p[1]<m){m=p[0]+p[1];k=i}});return s.slice(k).concat(s.slice(0,k))}
/* by brightness alone: only used when the corner model can't be loaded */
function findOld(g0,w,h,fine){const N=w*h,g=new Uint8Array(N);for(let y=0;y<h;y++)for(let x=0;x<w;x++){let s=0,n=0;for(let b=Math.max(0,y-1);b<=Math.min(h-1,y+1);b++)for(let a=Math.max(0,x-1);a<=Math.min(w-1,x+1);a++){s+=g0[b*w+a];n++}g[y*w+x]=s/n}
  const H=new Uint32Array(256);for(let i=0;i<N;i++)H[g[i]]++;const t0=otsu(H,N),T=new Set([.7,.8,.9,1,1.1,1.2,1.3].map(k=>Math.round(t0*k)));let c=0;const P=[.35,.5,.65,.8];for(let i=0,j=0;i<256&&j<P.length;i++){c+=H[i];while(j<P.length&&c>=P[j]*N){T.add(i);j++}}
  for(let t=32;t<236;t+=fine?6:12)T.add(t);
  let best=null;const lab=new Uint8Array(N),st=new Int32Array(N);
  for(const t of T){if(t<25||t>248)continue;for(let i=0;i<N;i++)lab[i]=g[i]>t?1:0;
    for(let i=0;i<N;i++){if(lab[i]!==1)continue;let sp=0,n=0;st[sp++]=i;lab[i]=2;const L=new Int32Array(h).fill(w),R=new Int32Array(h).fill(-1);
      while(sp){const q=st[--sp],x=q%w,y=(q-x)/w;n++;if(x<L[y])L[y]=x;if(x>R[y])R[y]=x;if(x&&lab[q-1]===1){lab[q-1]=2;st[sp++]=q-1}if(x<w-1&&lab[q+1]===1){lab[q+1]=2;st[sp++]=q+1}if(y&&lab[q-w]===1){lab[q-w]=2;st[sp++]=q-w}if(y<h-1&&lab[q+w]===1){lab[q+w]=2;st[sp++]=q+w}}
      if(n<.06*N)continue;const e=[];for(let y=0;y<h;y++)if(R[y]>=0){e.push([L[y],y]);e.push([R[y]+1,y]);e.push([L[y],y+1]);e.push([R[y]+1,y+1])}
      const hl=hull(e),ha=area(hl);if(hl.length<4||n<.55*ha)continue;const q0=quad(hl);if(!q0)continue;const q=orderQ(q0),qa=area(q);if(qa<.92*ha||qa<.08*N)continue;
      let ok=true,touch=0,con=0,sides=0;const cx=q.reduce((a,p)=>a+p[0],0)/4,cy=q.reduce((a,p)=>a+p[1],0)/4,D=Math.max(3,Math.round(w/90));
      for(let i=0;i<4&&ok;i++){const a=q[i],b=q[(i+1)%4],p=q[(i+3)%4],l=Math.hypot(b[0]-a[0],b[1]-a[1]),l2=Math.hypot(p[0]-a[0],p[1]-a[1]),cs=((b[0]-a[0])*(p[0]-a[0])+(b[1]-a[1])*(p[1]-a[1]))/(l*l2||1);if(Math.abs(cs)>.6||l<.12*Math.min(w,h)){ok=false;break}
        const nx=-(b[1]-a[1])/l,ny=(b[0]-a[0])/l,sg=(cx-a[0])*nx+(cy-a[1])*ny>0?1:-1;let s=0,m=0,out=0,hit=0;
        for(let k=2;k<=18;k++){const px=a[0]+(b[0]-a[0])*k/20,py=a[1]+(b[1]-a[1])*k/20,X=v=>Math.round(px+sg*nx*v),Y=v=>Math.round(py+sg*ny*v),ix=X(D),iy=Y(D),ox=X(-D),oy=Y(-D);if(ox<0||oy<0||ox>=w||oy>=h){out++;continue}if(ix<0||iy<0||ix>=w||iy>=h)continue;const z=g[iy*w+ix]-g[oy*w+ox];s+=z;m++;if(z>8)hit++}
        if(out>8)touch++;else{sides++;const d=m?s/m:0;if(d<9||hit<.8*m)ok=false;con+=d}}   /* a real paper edge shows a step along most of its length */
      if(!ok||sides<2)continue;const v=Math.sqrt(qa/N)*Math.pow(qa/ha,2)*Math.min(1,con/sides/35);if(!best||v>best.v)best={v,q:q.map(p=>[Math.min(1,Math.max(0,p[0]/w)),Math.min(1,Math.max(0,p[1]/h))]),a:qa/N,touch}}}
  return best&&{q:best.q,a:best.a,touch:best.touch}}
async function heat(c){const s=await model('corners.onnx'),k=cv(256,256),x=ctx(k);x.drawImage(c,0,0,256,256);const d=x.getImageData(0,0,256,256).data,N=65536,t=new Float32Array(3*N);for(let i=0;i<N;i++){t[i]=d[i*4+2]/255;t[N+i]=d[i*4+1]/255;t[2*N+i]=d[i*4]/255}
  const o=(await s.run({[s.inputNames[0]]:new ort.Tensor('float32',t,[1,3,256,256])}))[s.outputNames[0]],H=o.dims[2],W=o.dims[3],h=o.data,P=[];let conf=1;
  for(let c=0;c<4;c++){const z=c*H*W;let b=0,m=-1;for(let i=0;i<H*W;i++)if(h[z+i]>m){m=h[z+i];b=i}conf=Math.min(conf,m);const seen=new Uint8Array(H*W),st=[b];seen[b]=1;let sx=0,sy=0,sw=0;while(st.length){const i=st.pop(),x=i%W,y=(i-x)/W,v=h[z+i];sx+=(x+.5)*v;sy+=(y+.5)*v;sw+=v;for(const [j,ok] of [[i-1,x],[i+1,x<W-1],[i-W,y],[i+W,y<H-1]])if(ok&&!seen[j]&&h[z+j]>m*.5){seen[j]=1;st.push(j)}}P.push([sx/sw/W,sy/sw/H])}
  return {P,conf}}
/* does a real paper edge run along each side? 0..1. Sides outside the picture don't count */
function edges(d,w,h,q){const Q=q.map(p=>[p[0]*w,p[1]*h]),cx=Q.reduce((a,p)=>a+p[0],0)/4,cy=Q.reduce((a,p)=>a+p[1],0)/4,S=[];let touch=0;
  for(let i=0;i<4;i++){const a=Q[(i+3)%4],b=Q[i],c=Q[(i+1)%4];if((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0])<=0)return {e:0,touch:4}}
  for(let i=0;i<4;i++){const a=Q[i],b=Q[(i+1)%4],l=len(a,b);if(l<.1*w)return {e:0,touch:4};let nx=-(b[1]-a[1])/l,ny=(b[0]-a[0])/l;if((cx-a[0])*nx+(cy-a[1])*ny<0){nx=-nx;ny=-ny}let n=0,hit=0;
    for(let t=0;t<32;t++){const f=.04+.92*t/31,px=a[0]+(b[0]-a[0])*f,py=a[1]+(b[1]-a[1])*f,V=[];for(let k=-9;k<10;k++){const x=Math.round(px+nx*k),y=Math.round(py+ny*k);V.push(x<0||y<0||x>=w||y>=h?-1:(y*w+x)*4)}
      let out=0;for(let k=4;k<14;k++)if(V[k]<0)out=1;if(out)continue;const G=[];for(let k=0;k<17;k++){const u=V[k]<0?V[9]:V[k],v=V[k+2]<0?V[9]:V[k+2];G.push(Math.max(Math.abs(d[u]-d[v]),Math.abs(d[u+1]-d[v+1]),Math.abs(d[u+2]-d[v+2])))}
      const pk=Math.max(...G.slice(4,13)),ns=G.slice(0,4).concat(G.slice(13)).sort((x,y)=>x-y)[4];n++;if(pk>Math.max(5,2.2*ns))hit++}
    if(n>8)S.push(hit/n);else touch++}
  return {e:S.length>1?(Math.min(...S)+S.reduce((a,x)=>a+x,0)/S.length)/2:0,touch}}
const areaQ=q=>area(q),apart=(a,b)=>Math.max(...a.map((p,i)=>Math.max(Math.abs(p[0]-b[i][0]),Math.abs(p[1]-b[i][1]))));
/* tries the picture as it is, turned, and with a border around it, and keeps the outline that lies on a real paper edge */
let FLIP=0;
async function pageOf(c,live){const w=c.width,h=c.height,s=cv(w,h),sx=ctx(s);sx.filter='blur(.8px)';sx.drawImage(c,0,0);const d=sx.getImageData(0,0,w,h).data,T=[];
  const pd=Math.round(.12*Math.max(w,h)),run=async(turn,pad)=>{const W=w+2*pad,H=h+2*pad,k=turn?cv(H,W):cv(W,H),x=ctx(k);x.fillStyle='#000';x.fillRect(0,0,k.width,k.height);if(turn){x.translate(H,0);x.rotate(Math.PI/2)}x.drawImage(c,pad,pad);const r=await heat(k),q=orderQ(r.P.map(p=>turn?[p[1],1-p[0]]:p).map(p=>[(p[0]*W-pad)/w,(p[1]*H-pad)/h])),e=edges(d,w,h,q);T.push({q,conf:r.conf,e:e.e,touch:e.touch,a:areaQ(q),v:e.e+.3*r.conf});return T[T.length-1]};
  const ok=t=>t.e>=.85&&t.conf>=.5&&t.a>.03;let a=await run(0,0);if(!ok(a)){const b=await run(1,0);const same=apart(a.q,b.q)<.035&&Math.min(a.conf,b.conf)>.7;   /* paper that is curled or folded has no straight edge, but both looks agree on it */
    if(same&&a.a>.03){a.same=1;return a}if(!ok(b)){if(live){if(!ok(await run(FLIP,pd)))FLIP^=1}else{await run(0,pd);await run(1,pd)}}}   /* live: the bordered looks take turns until one works, then it sticks with that one */
  const g=T.filter(t=>t.e>=.8&&t.a>.03&&t.touch<3).sort((x,y)=>y.v-x.v)[0];return g||null}
function greyOf(src,W,H,m,lo){const k=Math.min(1,m/Math.max(W,H)),w=Math.round(W*k),h=Math.round(H*k),c=cv(w,h),x=c.getContext('2d',{willReadFrequently:true});x.imageSmoothingQuality='high';x.drawImage(src,0,0,w,h);const d=x.getImageData(0,0,w,h).data,g=new Uint8Array(w*h);for(let i=0;i<g.length;i++)g[i]=lo?Math.min(d[i*4],d[i*4+1],d[i*4+2]):(d[i*4]*77+d[i*4+1]*151+d[i*4+2]*28)>>8;return {g,w,h}}
function homog(q,W,H){const s=[[0,0],[W,0],[W,H],[0,H]],A=[];for(let i=0;i<4;i++){const [x,y]=s[i],[u,v]=q[i];A.push([x,y,1,0,0,0,-u*x,-u*y,u]);A.push([0,0,0,x,y,1,-v*x,-v*y,v])}
  for(let i=0;i<8;i++){let p=i;for(let r=i+1;r<8;r++)if(Math.abs(A[r][i])>Math.abs(A[p][i]))p=r;[A[i],A[p]]=[A[p],A[i]];for(let r=0;r<8;r++)if(r!==i){const f=A[r][i]/A[i][i];for(let c=i;c<9;c++)A[r][c]-=f*A[i][c]}}return A.map((r,i)=>r[8]/r[i])}
/* cut the page out and lay it flat. Only the part of the picture under the page is copied, to spare memory */
let PX=null;   /* the pixels the strips are sampled from: the flat page before it is cleaned up */
function warp(src,q,W,H){const X0=Math.max(0,Math.floor(Math.min(...q.map(p=>p[0])))-2),Y0=Math.max(0,Math.floor(Math.min(...q.map(p=>p[1])))-2),X1=Math.min(src.width,Math.ceil(Math.max(...q.map(p=>p[0])))+3),Y1=Math.min(src.height,Math.ceil(Math.max(...q.map(p=>p[1])))+3),sw=X1-X0,sh=Y1-Y0,S=ctx(src).getImageData(X0,Y0,sw,sh).data,o=cv(W,H),x=ctx(o),I=x.createImageData(o.width,o.height),D=I.data;W=o.width;H=o.height;const m=homog(q.map(p=>[p[0]-X0,p[1]-Y0]),W,H);
  for(let y=0;y<H;y++)for(let X=0;X<W;X++){const z=m[6]*X+m[7]*y+1;let u=(m[0]*X+m[1]*y+m[2])/z,v=(m[3]*X+m[4]*y+m[5])/z;u=u<0?0:u>sw-1.01?sw-1.01:u;v=v<0?0:v>sh-1.01?sh-1.01:v;const a=u|0,b=v|0,f=u-a,g=v-b,i=(b*sw+a)*4,j=i+sw*4,k=(y*W+X)*4,p=(1-f)*(1-g),r=f*(1-g),s=(1-f)*g,t=f*g;
    D[k]=S[i]*p+S[i+4]*r+S[j]*s+S[j+4]*t;D[k+1]=S[i+1]*p+S[i+5]*r+S[j+1]*s+S[j+5]*t;D[k+2]=S[i+2]*p+S[i+6]*r+S[j+2]*s+S[j+6]*t;D[k+3]=255}
  x.putImageData(I,0,0);return o}
function clean(c){const W=c.width,H=c.height,s=greyOf(c,W,H,200),w=s.w,h=s.h;let b=Float32Array.from(s.g);const run=(f,r)=>{for(const [n,m,a,st] of [[h,w,w,1],[w,h,1,w]]){const o=new Float32Array(w*h);for(let i=0;i<n;i++)for(let j=0;j<m;j++){let v=f?0:-1,k=0;for(let q=Math.max(0,j-r);q<=Math.min(m-1,j+r);q++){const z=b[i*a+q*st];if(f){v+=z;k++}else if(z>v)v=z}o[i*a+j*st]=f?v/k:v}b=o}};
  run(0,5);run(1,7);run(1,7);const x=ctx(c),I=x.getImageData(0,0,W,H),D=I.data,gx=(w-1)/Math.max(1,W-1),gy=(h-1)/Math.max(1,H-1);
  for(let y=0;y<H;y++){const v=y*gy,b0=Math.min(h-2,v|0),fy=v-b0;for(let X=0;X<W;X++){const u=X*gx,a0=Math.min(w-2,u|0),fx=u-a0,i=b0*w+a0,L=(b[i]*(1-fx)+b[i+1]*fx)*(1-fy)+(b[i+w]*(1-fx)+b[i+w+1]*fx)*fy,G=Math.min(2.6,Math.max(1,246/Math.max(60,L))),k=(y*W+X)*4;for(let q=0;q<3;q++){const z=D[k+q]*G;D[k+q]=z>255?255:z}}}
  /* the colour of the light: the middle value of the paper itself becomes white */
  const Q=[new Uint32Array(256),new Uint32Array(256),new Uint32Array(256)];let n=0;for(let i=0;i<D.length;i+=52)if(Math.max(D[i],D[i+1],D[i+2])>225&&Math.min(D[i],D[i+1],D[i+2])>165){n++;for(let q=0;q<3;q++)Q[q][D[i+q]]++}
  if(n>D.length/52*.3){const f=Q.map(h=>{let c=0,i=0;while(i<255&&(c+=h[i])<n/2)i++;return 250/Math.max(170,i)});for(let i=0;i<D.length;i+=4)for(let q=0;q<3;q++){const z=D[i+q]*f[q];D[i+q]=z>255?255:z}}
  x.putImageData(I,0,0);return c}
/* ----- the text ----- */
function minRect(h){let best=null;for(let i=0;i<h.length;i++){const a=h[i],b=h[(i+1)%h.length],l=Math.hypot(b[0]-a[0],b[1]-a[1]);if(!l)continue;const ux=(b[0]-a[0])/l,uy=(b[1]-a[1])/l;
    let u0=1e9,u1=-1e9,v0=1e9,v1=-1e9;for(const p of h){const u=p[0]*ux+p[1]*uy,v=-p[0]*uy+p[1]*ux;if(u<u0)u0=u;if(u>u1)u1=u;if(v<v0)v0=v;if(v>v1)v1=v}
    const ar=(u1-u0)*(v1-v0);if(!best||ar<best.ar)best={ar,ux,uy,u0,u1,v0,v1}}return best}
const corners=(r,d)=>[[r.u0-d,r.v0-d],[r.u1+d,r.v0-d],[r.u1+d,r.v1+d],[r.u0-d,r.v1+d]].map(([u,v])=>[u*r.ux-v*r.uy,u*r.uy+v*r.ux]);
function order(p){const s=p.slice().sort((a,b)=>a[0]-b[0]),L=s.slice(0,2).sort((a,b)=>a[1]-b[1]),R=s.slice(2).sort((a,b)=>a[1]-b[1]);return [L[0],R[0],R[1],L[1]]}
async function detect(src,long){const det=await model('det.onnx'),W=src.width,H=src.height,r=Math.min(1.5,long/Math.max(W,H)),w=Math.max(32,Math.round(W*r/32)*32),h=Math.max(32,Math.round(H*r/32)*32),c=cv(w,h),x=ctx(c);x.drawImage(src,0,0,w,h);const d=x.getImageData(0,0,w,h).data,N=w*h,t=new Float32Array(3*N);for(let i=0;i<N;i++){t[i]=d[i*4+2]/127.5-1;t[N+i]=d[i*4+1]/127.5-1;t[2*N+i]=d[i*4]/127.5-1}
  const p=(await det.run({[det.inputNames[0]]:new ort.Tensor('float32',t,[1,3,h,w])}))[det.outputNames[0]].data,seen=new Uint8Array(N),B=[],st=[];
  for(let i=0;i<N;i++){if(seen[i]||p[i]<=.3)continue;let sum=0,n=0;const edge=[];st.push(i);seen[i]=1;
    while(st.length){const q=st.pop(),X=q%w,Y=(q-X)/w;sum+=p[q];n++;let e=X===0||Y===0||X===w-1||Y===h-1;for(let dy=-1;dy<2;dy++)for(let dx=-1;dx<2;dx++){const a=X+dx,b=Y+dy;if(a<0||b<0||a>=w||b>=h)continue;const j=b*w+a;if(p[j]<=.3){e=true;continue}if(!seen[j]){seen[j]=1;st.push(j)}}if(e)edge.push([X,Y])}
    if(n<12||edge.length<4)continue;const b=minRect(hull(edge));if(!b)continue;const bw=b.u1-b.u0,bh=b.v1-b.v0;if(Math.min(bw,bh)<3||sum/n<.5)continue;
    B.push(order(corners(b,bw*bh*1.6/(2*(bw+bh)))).map(q=>[Math.min(W-1,Math.max(0,q[0]*W/w)),Math.min(H-1,Math.max(0,q[1]*H/h))]));if(B.length>400)break}
  return B}
/* one strip, 48 high, sampled finely (cubic, and averaged when the print is bigger than that) */
function strip(b,back){const w=Math.max(len(b[0],b[1]),len(b[3],b[2])),h=Math.max(len(b[0],b[3]),len(b[1],b[2]));if(w<4||h<4)return null;const W=Math.min(2400,Math.max(16,Math.round(48*w/h))),{S,sw,sh,m}=PX,G=homog(b,W,48);
  const at=(X,Y)=>{const z=G[6]*X+G[7]*Y+1,p=back((G[0]*X+G[1]*Y+G[2])/z,(G[3]*X+G[4]*Y+G[5])/z),y=m[6]*p[0]+m[7]*p[1]+1;return [(m[0]*p[0]+m[1]*p[1]+m[2])/y,(m[3]*p[0]+m[4]*p[1]+m[5])/y]};
  const c=at(W/2,24),u=at(W/2+1,24),v=at(W/2,25),k=Math.min(4,Math.max(1,Math.ceil(Math.max(len(c,u),len(c,v))-.15))),D=new Uint8ClampedArray(W*48*4),K=t=>{const a=-.6,q=1-t,r=1+t,n=2-t;return [((a*r-5*a)*r+8*a)*r-4*a,((a+2)*t-(a+3))*t*t+1,((a+2)*q-(a+3))*q*q+1,((a*n-5*a)*n+8*a)*n-4*a]};
  for(let y=0;y<48;y++)for(let x=0;x<W;x++){let r=0,g=0,l=0;for(let j=0;j<k;j++)for(let i=0;i<k;i++){let [a,e]=at(x+(i+.5)/k,y+(j+.5)/k);a-=.5;e-=.5;const x0=Math.floor(a),y0=Math.floor(e),kx=K(a-x0),ky=K(e-y0);for(let q=0;q<4;q++){const yy=Math.min(sh-1,Math.max(0,y0-1+q))*sw;for(let o=0;o<4;o++){const f=ky[q]*kx[o],z=(yy+Math.min(sw-1,Math.max(0,x0-1+o)))*4;r+=S[z]*f;g+=S[z+1]*f;l+=S[z+2]*f}}}const z=(y*W+x)*4,n=k*k;D[z]=r/n;D[z+1]=g/n;D[z+2]=l/n;D[z+3]=255}
  return {d:D,W}}
/* helpers: the same file again, started by the page, each reading strips on its own core. One that goes quiet is dropped and its strip read here */
const POOL=[];
function helper(pt){const w={pt,busy:null,dead:0,n:0};pt.onmessage=e=>{const b=w.busy;w.busy=null;if(!b)return;clearTimeout(b.t);if(e.data.err){w.dead=1;b.no(Error('helper'))}else{w.n++;b.ok(e.data.r)}};POOL.push(w)}
const lend=(w,s)=>new Promise((ok,no)=>{const b=w.busy={ok,no};b.t=setTimeout(()=>{w.busy=null;w.dead=1;no(Error('quiet'))},w.n?6000:12000);w.pt.postMessage({d:s.d,W:s.W})});
async function readAll(back,B,say){const cur=CUR;const out=new Array(B.length);let nx=0,done=0;const one=async w=>{while(nx<B.length){if(cur!==CUR)throw Error('stopped');const i=nx++,s=strip(B[i],back);let r=null;if(s){if(w&&!w.dead)try{r=await lend(w,s)}catch(e){r=await readStrip(s.d,s.W)}else r=await readStrip(s.d,s.W)}if(r&&r.t)out[i]={t:r.t,s:r.s,b:B[i]};done++;if(say&&done%4===0)say('Reading '+Math.round(100*done/B.length)+'%')}};
  const P=POOL.filter(w=>!w.dead&&!w.busy);await Promise.all(P.length?P.map(one):[one(null)]);return out.filter(Boolean)}
function turn(c,q){const s=q%2,o=cv(s?c.height:c.width,s?c.width:c.height),x=ctx(o);x.translate(o.width/2,o.height/2);x.rotate(q*Math.PI/2);x.drawImage(c,-c.width/2,-c.height/2);return o}
const good=r=>r.length?r.reduce((a,x)=>a+x.s*x.t.length,0)/r.reduce((a,x)=>a+x.t.length,0):0;
let PG=null,CUR=0;
self.onmessage=async ev=>{const m=ev.data,id=m.id;try{
  if(m.k==='stop'){CUR++;return}
  if(m.k==='warm'){POOL.forEach(w=>w.pt.postMessage({warm:1}));await Promise.all([model('corners.onnx'),model('det.onnx')]);return}
  if(m.k==='helper'){helper(m.port);return}
  if(m.k==='find'){const c=cv(m.w,m.h);ctx(c).putImageData(new ImageData(new Uint8ClampedArray(m.d),m.w,m.h),0,0);let p;try{p=await pageOf(c,1)}catch(e){const s=greyOf(c,m.w,m.h,320,1);p=findOld(s.g,s.w,s.h);if(p)p.e=1}postMessage({id,p:p&&{q:p.q,e:p.e,a:p.a,touch:p.touch}});return}
  if(m.k==='flat'){CUR++;const im=await createImageBitmap(m.blob,{imageOrientation:'from-image'}),saf=/^((?!chrome|android).)*safari/i.test(navigator.userAgent),k=Math.min(1,Math.sqrt((saf?15.9e6:24e6)/(im.width*im.height)));let c=cv(im.width*k,im.height*k);ctx(c).drawImage(im,0,0,c.width,c.height);im.close();const W=c.width,H=c.height;
    const vk=Math.min(1,1400/Math.max(W,H)),v=cv(W*vk,H*vk);ctx(v).drawImage(c,0,0,v.width,v.height);const view=m.view?await v.convertToBlob({type:'image/jpeg',quality:.85}):null;
    let p=null;if(m.q)p={q:m.q,hand:1};else if(!m.whole){const sk=640/Math.max(W,H),s=cv(W*sk,H*sk);ctx(s).drawImage(v,0,0,s.width,s.height);try{p=await pageOf(s)}catch(e){const g=greyOf(c,W,H,480,1);p=findOld(g.g,g.w,g.h,1);if(p&&(p.touch>2||p.a<.1))p=null}}
    if(p){const ex=p.hand?1:p.same?1.03:1.012,mx=p.q.reduce((a,z)=>a+z[0],0)/4,my=p.q.reduce((a,z)=>a+z[1],0)/4,q=p.q.map(z=>[(mx+(z[0]-mx)*ex)*W,(my+(z[1]-my)*ex)*H]),w=Math.max(len(q[0],q[1]),len(q[3],q[2])),h=Math.max(len(q[0],q[3]),len(q[1],q[2])),r=Math.min(1.25,3800/Math.max(w,h));c=warp(c,q,w*r,h*r)}
    else if(Math.max(W,H)>4000){const r=4000/Math.max(W,H),o=cv(W*r,H*r);ctx(o).drawImage(c,0,0,o.width,o.height);c=o}
    PX={S:ctx(c).getImageData(0,0,c.width,c.height).data,sw:c.width,sh:c.height,m:[1,0,0,0,1,0,0,0]};const raw=cv(c.width,c.height);ctx(raw).drawImage(c,0,0);PG={c:raw,page:!!p,fine:clean(c)};postMessage({id,blob:await c.convertToBlob({type:'image/jpeg',quality:.9}),w:c.width,h:c.height,found:!!p,q:p&&p.q,view});return}
  if(m.k==='read'){const say=step=>postMessage({id,step});let c=PG.c,long=PG.page?1600:2240,tn=0,back=(x,y)=>[x,y];say('Getting the reader ready…');await model('det.onnx');say('Looking for the text…');let B=await detect(c,long);
    if(B.length>3&&B.filter(b=>len(b[0],b[3])>1.4*len(b[0],b[1])).length>B.length*.6){const h=c.height;c=turn(c,1);tn=1;back=(x,y)=>[y,h-x];B=await detect(c,long)}
    /* right way up? read a few of the longest lines, and again upside down if they make no sense */
    const S=B.slice().sort((a,b)=>len(b[0],b[1])-len(a[0],a[1])).slice(0,8);if(B.length>3){const a=good(await readAll(back,S));if(a<.93){const w=c.width,h=c.height,b0=back,b2=(x,y)=>b0(w-x,h-y),F=b=>[b[2],b[3],b[0],b[1]].map(p=>[w-p[0],h-p[1]]),z=good(await readAll(b2,S.map(F)));if(z>a+.03){back=b2;tn+=2;B=B.map(F)}}}
    const lines=await readAll(back,B,say),sure=good(lines),out=tn?turn(PG.fine,tn):null;postMessage({id,lines,w:c.width,h:c.height,turn:tn,sure,blob:out?await out.convertToBlob({type:'image/jpeg',quality:.9}):null});return}
}catch(e){postMessage({id,err:String(e&&e.message||e)})}};
}
