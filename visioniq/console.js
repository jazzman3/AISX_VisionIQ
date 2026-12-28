const e=id=>document.getElementById(id);
let sample=null;
function show(s){e('preview').src=s;e('preview').style.display='block';e('empty').style.display='none'}
e('sample').onclick=()=>{const c=document.createElement('canvas');c.width=c.height=256;const x=c.getContext('2d');x.fillStyle='#f8f8f8';x.fillRect(0,0,256,256);x.fillStyle='#31567c';x.beginPath();x.arc(56,70,29,0,Math.PI*2);x.fill();x.fillStyle='#943f34';x.fillRect(128,100,64,45);x.fillStyle='#2c7952';x.beginPath();x.moveTo(75,140);x.lineTo(35,211);x.lineTo(112,211);x.fill();sample=c.toDataURL('image/png');e('file').value='';show(sample)};
e('file').onchange=()=>{sample=null;const f=e('file').files[0];if(f)show(URL.createObjectURL(f))};
function read(f){return new Promise((ok,fail)=>{if(f.size>3000000)return fail(Error('Image exceeds 3 MB'));let r=new FileReader();r.onload=()=>ok(String(r.result).split(',')[1]);r.onerror=fail;r.readAsDataURL(f)})}
e('run').onclick=async()=>{e('run').disabled=true;e('status').textContent='Running';try{
 const mode=e('mode').value, files=[...e('file').files], path='/v1/'+mode;let body, method='POST';
 if(mode==='audit')method='GET';else{
 const imgs=sample?[sample.split(',')[1]]:await Promise.all(files.slice(0,12).map(read));if(!imgs.length)throw Error('Choose an image');
 body={image:imgs[0]};if(mode==='track')body={frames:imgs};if(['ask','workflow'].includes(mode))body.question=e('q').value;if(mode==='gallery'){method='PUT';body.id=e('id').value;body.profile=e('profile').value}if(mode==='search')body.profile=e('profile').value;if(mode==='deep')body.segment=e('sam').checked;
 }
 let r=await fetch(path,{method,headers:{Authorization:'Bearer '+e('token').value,'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined});let j=await r.json();let result=j.result||j;if(result.preview_png)show('data:image/png;base64,'+result.preview_png);if(j.frames?.length)show('data:image/png;base64,'+j.frames.at(-1).preview_png);e('count').textContent=result.objects?.length??'—';e('model').textContent=result.model||result.method||'—';e('result').textContent=JSON.stringify(j,(k,v)=>k==='preview_png'?'[image preview]':k==='rle'?'[mask RLE]':v,2);e('status').textContent='HTTP '+r.status;
 }catch(err){e('status').textContent=err.message}finally{e('run').disabled=false}};
fetch('/ready').then(r=>r.json()).then(j=>e('health').textContent=j.status==='ready'?'● Service ready':'Unavailable').catch(()=>e('health').textContent='Unavailable');
