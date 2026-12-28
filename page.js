/* Page scanner. Runs in a worker on the device: finds a sheet of paper in a picture, flattens it and evens out the light. Nothing is sent anywhere.
   {id,k:'find',g:Uint8Array grey,w,h} -> {id,p}          p = {q:[[x,y]x4 as 0..1, top-left first],a:area 0..1,touch:sides cut off} or null
   {id,k:'flat',blob,whole}            -> {id,blob,w,h,found} or {id,err} */
function otsu(H,n){let s=0,i;for(i=0;i<256;i++)s+=i*H[i];let wb=0,sb=0,m=0,t=127;for(i=0;i<256;i++){wb+=H[i];if(!wb)continue;const wf=n-wb;if(!wf)break;sb+=i*H[i];const d=sb/wb-(s-sb)/wf,v=wb*wf*d*d;if(v>m){m=v;t=i}}return t}
function hull(p){p.sort((a,b)=>a[0]-b[0]||a[1]-b[1]);const cr=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]),half=q=>{const r=[];for(const s of q){while(r.length>1&&cr(r[r.length-2],r[r.length-1],s)<=0)r.pop();r.push(s)}r.pop();return r};return p.length<3?p:half(p).concat(half(p.slice().reverse()))}
const area=q=>{let a=0;for(let i=0;i<q.length;i++){const b=q[(i+1)%q.length];a+=q[i][0]*b[1]-b[0]*q[i][1]}return Math.abs(a)/2};
function quad(h){h=h.slice();while(h.length>14){let bi=0,bv=1e9;for(let i=0;i<h.length;i++){const v=area([h[(i+h.length-1)%h.length],h[i],h[(i+1)%h.length]]);if(v<bv){bv=v;bi=i}}h.splice(bi,1)}
  let best=null,ba=0;const n=h.length;for(let a=0;a<n-3;a++)for(let b=a+1;b<n-2;b++)for(let c=b+1;c<n-1;c++)for(let d=c+1;d<n;d++){const q=[h[a],h[b],h[c],h[d]],v=area(q);if(v>ba){ba=v;best=q}}return best}
/* top-left first, then clockwise */
function order(q){const cx=q.reduce((a,p)=>a+p[0],0)/4,cy=q.reduce((a,p)=>a+p[1],0)/4,s=q.slice().sort((a,b)=>Math.atan2(a[1]-cy,a[0]-cx)-Math.atan2(b[1]-cy,b[0]-cx));let k=0,m=1e9;s.forEach((p,i)=>{if(p[0]+p[1]<m){m=p[0]+p[1];k=i}});return s.slice(k).concat(s.slice(0,k))}
function find(g0,w,h,fine){const N=w*h,g=new Uint8Array(N);for(let y=0;y<h;y++)for(let x=0;x<w;x++){let s=0,n=0;for(let b=Math.max(0,y-1);b<=Math.min(h-1,y+1);b++)for(let a=Math.max(0,x-1);a<=Math.min(w-1,x+1);a++){s+=g0[b*w+a];n++}g[y*w+x]=s/n}
  const H=new Uint32Array(256);for(let i=0;i<N;i++)H[g[i]]++;const t0=otsu(H,N),T=new Set([.7,.8,.9,1,1.1,1.2,1.3].map(k=>Math.round(t0*k)));let c=0;const P=[.35,.5,.65,.8];for(let i=0,j=0;i<256&&j<P.length;i++){c+=H[i];while(j<P.length&&c>=P[j]*N){T.add(i);j++}}
  for(let t=32;t<236;t+=fine?6:12)T.add(t);
  let best=null;const lab=new Uint8Array(N),st=new Int32Array(N);
  for(const t of T){if(t<25||t>248)continue;for(let i=0;i<N;i++)lab[i]=g[i]>t?1:0;
    for(let i=0;i<N;i++){if(lab[i]!==1)continue;let sp=0,n=0;st[sp++]=i;lab[i]=2;const L=new Int32Array(h).fill(w),R=new Int32Array(h).fill(-1);
      while(sp){const q=st[--sp],x=q%w,y=(q-x)/w;n++;if(x<L[y])L[y]=x;if(x>R[y])R[y]=x;if(x&&lab[q-1]===1){lab[q-1]=2;st[sp++]=q-1}if(x<w-1&&lab[q+1]===1){lab[q+1]=2;st[sp++]=q+1}if(y&&lab[q-w]===1){lab[q-w]=2;st[sp++]=q-w}if(y<h-1&&lab[q+w]===1){lab[q+w]=2;st[sp++]=q+w}}
      if(n<.06*N)continue;const e=[];for(let y=0;y<h;y++)if(R[y]>=0){e.push([L[y],y]);e.push([R[y]+1,y]);e.push([L[y],y+1]);e.push([R[y]+1,y+1])}
      const hl=hull(e),ha=area(hl);if(hl.length<4||n<.55*ha)continue;const q0=quad(hl);if(!q0)continue;const q=order(q0),qa=area(q);if(qa<.92*ha||qa<.08*N)continue;
      let ok=true,touch=0,con=0,sides=0;const cx=q.reduce((a,p)=>a+p[0],0)/4,cy=q.reduce((a,p)=>a+p[1],0)/4,D=Math.max(3,Math.round(w/90));
      for(let i=0;i<4&&ok;i++){const a=q[i],b=q[(i+1)%4],p=q[(i+3)%4],l=Math.hypot(b[0]-a[0],b[1]-a[1]),l2=Math.hypot(p[0]-a[0],p[1]-a[1]),cs=((b[0]-a[0])*(p[0]-a[0])+(b[1]-a[1])*(p[1]-a[1]))/(l*l2||1);if(Math.abs(cs)>.6||l<.12*Math.min(w,h)){ok=false;break}
        const nx=-(b[1]-a[1])/l,ny=(b[0]-a[0])/l,sg=(cx-a[0])*nx+(cy-a[1])*ny>0?1:-1;let s=0,m=0,out=0,hit=0;
        for(let k=2;k<=18;k++){const px=a[0]+(b[0]-a[0])*k/20,py=a[1]+(b[1]-a[1])*k/20,X=v=>Math.round(px+sg*nx*v),Y=v=>Math.round(py+sg*ny*v),ix=X(D),iy=Y(D),ox=X(-D),oy=Y(-D);if(ox<0||oy<0||ox>=w||oy>=h){out++;continue}if(ix<0||iy<0||ix>=w||iy>=h)continue;const z=g[iy*w+ix]-g[oy*w+ox];s+=z;m++;if(z>8)hit++}
        if(out>8)touch++;else{sides++;const d=m?s/m:0;if(d<9||hit<.8*m)ok=false;con+=d}}   /* a real paper edge shows a step along most of its length */
      if(!ok||sides<2)continue;const v=Math.sqrt(qa/N)*Math.pow(qa/ha,2)*Math.min(1,con/sides/35);if(!best||v>best.v)best={v,q:q.map(p=>[Math.min(1,Math.max(0,p[0]/w)),Math.min(1,Math.max(0,p[1]/h))]),a:qa/N,touch}}}
  return best&&{q:best.q,a:best.a,touch:best.touch}}
const cv=(w,h)=>new OffscreenCanvas(Math.max(1,Math.round(w)),Math.max(1,Math.round(h)));
/* lo: the darkest of the three colours instead of the brightness. A wood or coloured table drops well below white paper even when the paper is in shadow */
function greyOf(src,W,H,m,lo){const k=Math.min(1,m/Math.max(W,H)),w=Math.round(W*k),h=Math.round(H*k),c=cv(w,h),x=c.getContext('2d',{willReadFrequently:true});x.imageSmoothingQuality='high';x.drawImage(src,0,0,w,h);const d=x.getImageData(0,0,w,h).data,g=new Uint8Array(w*h);for(let i=0;i<g.length;i++)g[i]=lo?Math.min(d[i*4],d[i*4+1],d[i*4+2]):(d[i*4]*77+d[i*4+1]*151+d[i*4+2]*28)>>8;return {g,w,h}}
/* the 3x3 that takes the flat page (W x H) to the four corners in the picture */
function homog(q,W,H){const s=[[0,0],[W,0],[W,H],[0,H]],A=[];for(let i=0;i<4;i++){const [x,y]=s[i],[u,v]=q[i];A.push([x,y,1,0,0,0,-u*x,-u*y,u]);A.push([0,0,0,x,y,1,-v*x,-v*y,v])}
  for(let i=0;i<8;i++){let p=i;for(let r=i+1;r<8;r++)if(Math.abs(A[r][i])>Math.abs(A[p][i]))p=r;[A[i],A[p]]=[A[p],A[i]];for(let r=0;r<8;r++)if(r!==i){const f=A[r][i]/A[i][i];for(let c=i;c<9;c++)A[r][c]-=f*A[i][c]}}return A.map((r,i)=>r[8]/r[i])}
function warp(src,q,W,H){const x0=src.getContext('2d',{willReadFrequently:true}),sw=src.width,sh=src.height,S=x0.getImageData(0,0,sw,sh).data,o=cv(W,H),x=o.getContext('2d',{willReadFrequently:true}),I=x.createImageData(o.width,o.height),D=I.data,m=homog(q,o.width,o.height);W=o.width;H=o.height;
  for(let y=0;y<H;y++)for(let X=0;X<W;X++){const z=m[6]*X+m[7]*y+1;let u=(m[0]*X+m[1]*y+m[2])/z,v=(m[3]*X+m[4]*y+m[5])/z;u=u<0?0:u>sw-1.01?sw-1.01:u;v=v<0?0:v>sh-1.01?sh-1.01:v;const a=u|0,b=v|0,f=u-a,g=v-b,i=(b*sw+a)*4,j=i+sw*4,k=(y*W+X)*4,p=(1-f)*(1-g),r=f*(1-g),s=(1-f)*g,t=f*g;
    D[k]=S[i]*p+S[i+4]*r+S[j]*s+S[j+4]*t;D[k+1]=S[i+1]*p+S[i+5]*r+S[j+1]*s+S[j+5]*t;D[k+2]=S[i+2]*p+S[i+6]*r+S[j+2]*s+S[j+6]*t;D[k+3]=255}
  x.putImageData(I,0,0);return o}
/* shadows and a yellow light out, paper white: divide by the light level of the paper around each spot */
function clean(c){const W=c.width,H=c.height,s=greyOf(c,W,H,200),w=s.w,h=s.h;let b=Float32Array.from(s.g);const run=(f,r)=>{for(const [n,m,a,st] of [[h,w,w,1],[w,h,1,w]]){const o=new Float32Array(w*h);for(let i=0;i<n;i++)for(let j=0;j<m;j++){let v=f?0:-1,k=0;for(let q=Math.max(0,j-r);q<=Math.min(m-1,j+r);q++){const z=b[i*a+q*st];if(f){v+=z;k++}else if(z>v)v=z}o[i*a+j*st]=f?v/k:v}b=o}};
  run(0,5);run(1,7);run(1,7);const x=c.getContext('2d',{willReadFrequently:true}),I=x.getImageData(0,0,W,H),D=I.data,gx=(w-1)/Math.max(1,W-1),gy=(h-1)/Math.max(1,H-1);
  for(let y=0;y<H;y++){const v=y*gy,b0=Math.min(h-2,v|0),fy=v-b0;for(let X=0;X<W;X++){const u=X*gx,a0=Math.min(w-2,u|0),fx=u-a0,i=b0*w+a0,L=(b[i]*(1-fx)+b[i+1]*fx)*(1-fy)+(b[i+w]*(1-fx)+b[i+w+1]*fx)*fy,G=Math.min(2.6,Math.max(1,246/Math.max(60,L))),k=(y*W+X)*4;for(let q=0;q<3;q++){const z=D[k+q]*G;D[k+q]=z>255?255:z}}}
  /* the colour of the light: the middle value of the paper itself becomes white */
  const Q=[new Uint32Array(256),new Uint32Array(256),new Uint32Array(256)];let n=0;for(let i=0;i<D.length;i+=52)if(Math.max(D[i],D[i+1],D[i+2])>225&&Math.min(D[i],D[i+1],D[i+2])>165){n++;for(let q=0;q<3;q++)Q[q][D[i+q]]++}
  if(n>D.length/52*.3){const f=Q.map(h=>{let c=0,i=0;while(i<255&&(c+=h[i])<n/2)i++;return 250/Math.max(170,i)});for(let i=0;i<D.length;i+=4)for(let q=0;q<3;q++){const z=D[i+q]*f[q];D[i+q]=z>255?255:z}}
  x.putImageData(I,0,0);return c}
self.onmessage=async e=>{const m=e.data;try{
  if(m.k==='find'){postMessage({id:m.id,p:find(m.g,m.w,m.h)});return}
  const im=await createImageBitmap(m.blob,{imageOrientation:'from-image'}),k=Math.min(1,4200/Math.max(im.width,im.height));let c=cv(im.width*k,im.height*k);const x=c.getContext('2d',{willReadFrequently:true});x.imageSmoothingQuality='high';x.drawImage(im,0,0,c.width,c.height);im.close();
  let p=null;if(!m.whole){const s=greyOf(c,c.width,c.height,480,1);p=find(s.g,s.w,s.h,1);if(p&&(p.touch>2||p.a<.1))p=null}
  if(p){const W=c.width,H=c.height,mx=p.q.reduce((a,z)=>a+z[0],0)/4,my=p.q.reduce((a,z)=>a+z[1],0)/4,q=p.q.map(z=>[Math.min(W-1,Math.max(0,(mx+(z[0]-mx)*1.006)*W)),Math.min(H-1,Math.max(0,(my+(z[1]-my)*1.006)*H))]),l=(a,b)=>Math.hypot(q[a][0]-q[b][0],q[a][1]-q[b][1]),w=Math.max(l(0,1),l(3,2)),h=Math.max(l(0,3),l(1,2)),r=Math.min(1.25,3200/Math.max(w,h));c=warp(c,q,w*r,h*r)}
  else if(Math.max(c.width,c.height)>3200){const r=3200/Math.max(c.width,c.height),o=cv(c.width*r,c.height*r),y=o.getContext('2d',{willReadFrequently:true});y.imageSmoothingQuality='high';y.drawImage(c,0,0,o.width,o.height);c=o}
  c=clean(c);postMessage({id:m.id,blob:await c.convertToBlob({type:'image/jpeg',quality:.93}),w:c.width,h:c.height,found:!!p})}
  catch(x){postMessage({id:m.id,err:String(x&&x.message||x)})}};
