"use strict";

// Euclidean clearance to occupied, unknown or out-of-map pixel centres.
// Horizontal distances followed by the lower envelope of vertical parabolas.
onmessage = ({data:{w,h,r,pixels}}) => {
  const d=new Float32Array(w*h), v=new Int32Array(h), z=new Float64Array(h+1);
  for (let y=0;y<h;y++) {
    let last=-1;
    for (let x=0;x<w;x++) {
      const i=y*w+x;
      if (pixels[4*i]<250 || pixels[4*i+3]!==255) last=x;
      d[i]=(x-last)**2;
    }
    last=w;
    for (let x=w-1;x>=0;x--) {
      const i=y*w+x;
      if (!d[i]) last=x;
      d[i]=Math.min(d[i],(x-last)**2);
    }
  }
  let free=0, wide=0;
  for (let x=0;x<w;x++) {
    let k=0;
    v[0]=0;z[0]=-Infinity;z[1]=Infinity;
    for (let y=1;y<h;y++) {
      let s;
      while (true) {
        const a=v[k];
        s=((d[y*w+x]+y*y)-(d[a*w+x]+a*a))/(2*(y-a));
        if (s>z[k]) break;
        k--;
      }
      v[++k]=y;z[k]=s;z[k+1]=Infinity;
    }
    k=0;
    for (let y=0;y<h;y++) {
      while (z[k+1]<y) k++;
      const dist=Math.min((y-v[k])**2+d[v[k]*w+x],(y+1)**2,(h-y)**2);
      const i=(y*w+x)*4;
      if (!dist) { pixels[i+3]=0;continue; }
      free++;
      const ok=dist>=r*r-1e-8;
      if (ok) wide++;
      pixels[i]=ok?5:248; pixels[i+1]=ok?181:128; pixels[i+2]=ok?140:55; pixels[i+3]=142;
    }
  }
  postMessage({pixels,free,wide},[pixels.buffer]);
};
