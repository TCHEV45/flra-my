const LAB=[[1,"!"],[2,"\""],[3,"#"],[4,"$"],[5,"%"],[6,"&"],[7,"'"],[8,"("],[9,")"],[10,"*"],[11,"+"],[12,","],[13,"-"],[14,"."],[15,"/"],[16,":"],[17,";"],[18,"<"],[19,"="],[20,">"],[21,"?"],[22,"@"],[23,"["],[24,"\\"],[25,"]"],[26,"^"],[27,"_"],[28,"`"],[29,"{"],[30,"|"],[31,"}"],[32,"~"],[33,"0"],[34,"1"],[35,"2"],[36,"3"],[37,"4"],[38,"5"],[39,"6"],[40,"7"],[41,"8"],[42,"9"],[43,"A"],[44,"B"],[45,"C"],[46,"D"],[47,"E"],[48,"F"],[49,"G"],[50,"H"],[51,"I"],[52,"J"],[53,"K"],[54,"L"],[55,"M"],[56,"N"],[57,"O"],[58,"P"],[59,"Q"],[60,"R"],[61,"S"],[62,"T"],[63,"U"],[64,"V"],[65,"W"],[66,"X"],[67,"Y"],[68,"Z"],[69,"a"],[70,"b"],[71,"c"],[72,"d"],[73,"e"],[74,"f"],[75,"g"],[76,"h"],[77,"i"],[78,"j"],[79,"k"],[80,"l"],[81,"m"],[82,"n"],[83,"o"],[84,"p"],[85,"q"],[86,"r"],[87,"s"],[88,"t"],[89,"u"],[90,"v"],[91,"w"],[92,"x"],[93,"y"],[94,"z"],[108,"°"],[133,"É"],[156,"à"],[163,"ç"],[164,"è"],[165,"é"],[698,"–"],[699,"—"],[703,"’"],[716,"⁰"],[18709," "]];
/* Dispatch sheet reader. Runs in a worker on the device: PP-OCRv6 small (PaddleOCR, Apache-2.0) on onnxruntime-web (MIT). Nothing is sent anywhere.
   in: {id,blob}   out: {id,step} while working, then {id,lines:[{t,s,b}],w,h} or {id,err} */
importScripts('ort.wasm.min.js');
ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./',self.location.href).href;
let ses=null;
const load=()=>ses||(ses=Promise.all(['det.onnx','rec.onnx'].map(f=>fetch(f).then(r=>{if(!r.ok)throw Error('download '+r.status);return r.arrayBuffer()}).then(b=>ort.InferenceSession.create(b,{executionProviders:['wasm']})))).catch(e=>{ses=null;throw e}));
const canv=(w,h)=>new OffscreenCanvas(Math.max(1,Math.round(w)),Math.max(1,Math.round(h)));
function toTensor(c,W,H,pw){const d=c.getContext('2d',{willReadFrequently:true}).getImageData(0,0,W,H).data,P=pw||W,o=new Float32Array(3*H*P);
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){const i=(y*W+x)*4,j=y*P+x;for(let k=0;k<3;k++)o[k*H*P+j]=d[i+2-k]/127.5-1}   /* blue, green, red */
  return new ort.Tensor('float32',o,[1,3,H,P])}
/* smallest rectangle around a set of points: [corner x4], long edge direction kept by the caller's ordering */
function hull(p){p.sort((a,b)=>a[0]-b[0]||a[1]-b[1]);const cr=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]),half=q=>{const r=[];for(const s of q){while(r.length>1&&cr(r[r.length-2],r[r.length-1],s)<=0)r.pop();r.push(s)}r.pop();return r};
  return p.length<3?p:half(p).concat(half(p.slice().reverse()))}
function minRect(h){let best=null;for(let i=0;i<h.length;i++){const a=h[i],b=h[(i+1)%h.length],l=Math.hypot(b[0]-a[0],b[1]-a[1]);if(!l)continue;const ux=(b[0]-a[0])/l,uy=(b[1]-a[1])/l;
    let u0=1e9,u1=-1e9,v0=1e9,v1=-1e9;for(const p of h){const u=p[0]*ux+p[1]*uy,v=-p[0]*uy+p[1]*ux;if(u<u0)u0=u;if(u>u1)u1=u;if(v<v0)v0=v;if(v>v1)v1=v}
    const ar=(u1-u0)*(v1-v0);if(!best||ar<best.ar)best={ar,ux,uy,u0,u1,v0,v1}}return best}
const corners=(r,d)=>[[r.u0-d,r.v0-d],[r.u1+d,r.v0-d],[r.u1+d,r.v1+d],[r.u0-d,r.v1+d]].map(([u,v])=>[u*r.ux-v*r.uy,u*r.uy+v*r.ux]);
function order(p){const s=p.slice().sort((a,b)=>a[0]-b[0]),L=s.slice(0,2).sort((a,b)=>a[1]-b[1]),R=s.slice(2).sort((a,b)=>a[1]-b[1]);return [L[0],R[0],R[1],L[1]]}
async function detect(src,W,H,det){const m=Math.min(W,H),r=m<736?736/m:Math.min(1,960/m),w=Math.max(32,Math.round(W*r/32)*32),h=Math.max(32,Math.round(H*r/32)*32),c=canv(w,h),x=c.getContext('2d',{willReadFrequently:true});
  x.imageSmoothingQuality='high';x.drawImage(src,0,0,w,h);const out=await det.run({[det.inputNames[0]]:toTensor(c,w,h)}),p=out[det.outputNames[0]].data;
  const seen=new Uint8Array(w*h),boxes=[],st=[];
  for(let i=0;i<w*h;i++){if(seen[i]||p[i]<=.3)continue;let sum=0,n=0;const edge=[];st.push(i);seen[i]=1;
    while(st.length){const q=st.pop(),X=q%w,Y=(q-X)/w;sum+=p[q];n++;let e=X===0||Y===0||X===w-1||Y===h-1;
      for(let dy=-1;dy<2;dy++)for(let dx=-1;dx<2;dx++){const a=X+dx,b=Y+dy;if(a<0||b<0||a>=w||b>=h)continue;const j=b*w+a;if(p[j]<=.3){e=true;continue}if(!seen[j]){seen[j]=1;st.push(j)}}
      if(e)edge.push([X,Y])}
    if(n<12||edge.length<4)continue;const b=minRect(hull(edge));if(!b)continue;const bw=b.u1-b.u0,bh=b.v1-b.v0;if(Math.min(bw,bh)<3||sum/n<.5)continue;
    boxes.push(order(corners(b,bw*bh*1.6/(2*(bw+bh)))).map(q=>[Math.min(W-1,Math.max(0,q[0]*W/w)),Math.min(H-1,Math.max(0,q[1]*H/h))]));if(boxes.length>400)break}
  return boxes}
const len=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
function crop(src,b){const w=Math.max(len(b[0],b[1]),len(b[3],b[2])),h=Math.max(len(b[0],b[3]),len(b[1],b[2]));if(w<4||h<4)return null;
  const W=Math.min(2400,Math.max(16,Math.round(48*w/h))),c=canv(W,48),x=c.getContext('2d',{willReadFrequently:true});x.imageSmoothingQuality='high';
  /* picture -> box: solve the affine that puts the top-left, top-right and bottom-left corners at (0,0), (W,0), (0,48) */
  const a=(b[1][0]-b[0][0])/W,d=(b[1][1]-b[0][1])/W,e=(b[3][0]-b[0][0])/48,f=(b[3][1]-b[0][1])/48,D=a*f-d*e;if(Math.abs(D)<1e-6)return null;
  const A=f/D,B=-d/D,C=-e/D,E=a/D;x.setTransform(A,B,C,E,-(A*b[0][0]+C*b[0][1]),-(B*b[0][0]+E*b[0][1]));x.drawImage(src,0,0);return {c,W}}
async function read1(src,b,rec){const k=crop(src,b);if(!k)return null;const P=Math.max(320,Math.ceil(k.W/8)*8),o=(await rec.run({[rec.inputNames[0]]:toTensor(k.c,k.W,48,P)}))[rec.outputNames[0]],T=o.dims[1],N=o.dims[2],q=o.data;
  let s='',last=0,sc=0,n=0;for(let t=0;t<T;t++){const z=t*N;let bi=0,bv=q[z];for(const l of LAB)if(q[z+l[0]]>bv){bv=q[z+l[0]];bi=l[0]}if(bi&&bi!==last){s+=CH[bi];sc+=bv;n++}last=bi}
  s=s.trim();return s?{t:s,s:n?sc/n:0,b}:null}
const CH={};LAB.forEach(l=>CH[l[0]]=l[1]);
function turn(c,q){const s=q%2,o=canv(s?c.height:c.width,s?c.width:c.height),x=o.getContext('2d');x.translate(o.width/2,o.height/2);x.rotate(q*Math.PI/2);x.drawImage(c,-c.width/2,-c.height/2);return o}
async function pass(c,m,say){const bx=await detect(c,c.width,c.height,m[0]),out=[];for(let i=0;i<bx.length;i++){if(say&&i%4===0)say('Reading '+Math.round(100*i/bx.length)+'%');const r=await read1(c,bx[i],m[1]);if(r)out.push(r)}return {c,bx,out}}
const good=r=>r.out.length?r.out.reduce((a,x)=>a+x.s*x.t.length,0)/r.out.reduce((a,x)=>a+x.t.length,0):0;
self.onmessage=async ev=>{const {id,blob}=ev.data,say=step=>postMessage({id,step});
  try{say('Getting the reader ready…');const m=await load();say('Looking for the text…');
    const im=await createImageBitmap(blob,{imageOrientation:'from-image'}),k=Math.min(1,2400/Math.max(im.width,im.height));let c=canv(im.width*k,im.height*k);const x=c.getContext('2d');x.imageSmoothingQuality='high';x.drawImage(im,0,0,c.width,c.height);im.close();
    /* a sheet lying sideways: the text boxes are taller than they are wide */
    let bx=await detect(c,c.width,c.height,m[0]);const tall=bx.filter(b=>len(b[0],b[3])>1.4*len(b[0],b[1])).length;if(bx.length>3&&tall>bx.length*.6)c=turn(c,1);
    let r=await pass(c,m,say);if(r.bx.length>3&&good(r)<.75){say('Trying it the other way up…');const r2=await pass(turn(c,2),m,say);if(good(r2)>good(r))r=r2}
    postMessage({id,lines:r.out,w:r.c.width,h:r.c.height})}
  catch(e){postMessage({id,err:String(e&&e.message||e)})}};
