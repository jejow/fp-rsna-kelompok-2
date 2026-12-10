const get=id=>document.getElementById(id);
const form=get("form"), file=get("file"), sex=get("sex"), reference=get("reference");
const submit=get("predict"), sample=get("sample"), status=get("status"), progress=get("progress");
const display=get("preview");
const format=new Intl.NumberFormat("id-ID",{minimumFractionDigits:2,maximumFractionDigits:2});
let config, upload, worker, predictions, url;
let busy=false;

function message(text,error=false) {
  status.textContent=text;
  status.classList.toggle("error",error);
}

function enable() {
  submit.disabled=!(config && upload && sex.value!=="" && !busy);
  file.disabled=sex.disabled=busy;
  sample.disabled=busy || !config;
}

function preview(blob) {
  const previous=url;
  url=URL.createObjectURL(blob);
  display.onload=()=>{display.hidden=false;get("empty").hidden=true;};
  display.onerror=()=>{
    display.hidden=true;
    get("empty").hidden=false;
    get("empty").textContent="Pratinjau tersedia setelah citra diproses.";
  };
  display.src=url;
  if (previous) URL.revokeObjectURL(previous);
}

function setUpload(source,name) {
  upload=source;
  predictions=null;
  get("filename").textContent=name;
  preview(source);
  updateResult();
  enable();
}

function updateResult() {
  const chart=get("chart");
  chart.hidden=!predictions;
  get("empty-chart").hidden=!!predictions;
  if (!predictions) {
    get("age").value="—";
    get("difference").textContent="Isi usia referensi untuk menghitung galat absolut.";
    return;
  }
  const age=predictions.reduce((sum,model)=>sum+model.age,0)/predictions.length;
  const entered=reference.value!=="" && reference.validity.valid ? Number(reference.value) : null;
  get("age").value=format.format(age);
  get("difference").textContent=entered===null
    ? "Isi usia referensi untuk menghitung galat absolut."
    : "Galat absolut terhadap referensi · "+format.format(Math.abs(entered-age))+" bulan";
  const bars=get("bars");
  bars.replaceChildren();
  for (const [i,model] of [...predictions,{name:"Rata-rata ensemble",age}].entries()) {
    const row=document.createElement("div");
    if (i===predictions.length) row.className="final";
    const label=document.createElement("div");
    label.className="bar-label";
    const title=document.createElement("span"), value=document.createElement("strong");
    title.textContent=model.name;
    value.textContent=format.format(model.age)+" bln";
    label.append(title,value);
    const track=document.createElement("div"), fill=document.createElement("span");
    track.className="track";
    fill.className="fill";
    fill.style.width=(Math.min(240,Math.max(0,model.age))/2.4)+"%";
    track.append(fill);
    if (entered!==null) {
      const tick=document.createElement("span");
      tick.className="marker";
      tick.style.left=(entered/2.4)+"%";
      tick.title="Usia referensi · "+format.format(entered)+" bulan";
      track.append(tick);
    }
    row.append(label,track);
    bars.append(row);
  }
}

function finish(text,error=false) {
  busy=false;
  progress.hidden=true;
  message(text,error);
  enable();
}

file.addEventListener("change",()=>{
  const selected=file.files[0];
  if (!selected) return;
  if (selected.size>20*1024*1024 || !/\.(png|jpe?g|tiff?)$/i.test(selected.name)) {
    file.value="";
    upload=predictions=null;
    if (url) URL.revokeObjectURL(url);
    display.removeAttribute("src");
    display.hidden=true;
    get("empty").hidden=false;
    get("empty").textContent="Pratinjau radiograf";
    get("filename").textContent="PNG, JPEG, atau TIFF · maksimum 20 MB";
    updateResult();
    enable();
    message("Pilih PNG, JPEG, atau TIFF dengan ukuran maksimal 20 MB.",true);
    return;
  }
  reference.value="";
  sex.value="";
  setUpload(selected,selected.name);
  message("Pilih anotasi jenis kelamin untuk melanjutkan.");
});

sex.addEventListener("change",()=>{
  predictions=null;
  updateResult();
  enable();
});
reference.addEventListener("input",updateResult);

sample.addEventListener("click",async ()=>{
  busy=true;
  enable();
  try {
    const response=await fetch("contoh.png");
    if (!response.ok) throw new Error("Citra contoh gagal dimuat.");
    file.value="";
    sex.value=String(config.sample.sex);
    reference.value=config.sample.reference;
    setUpload(await response.blob(),"Contoh RSNA");
    finish("Citra contoh siap diprediksi.");
  } catch(error) {finish(error.message,true);}
});

form.addEventListener("submit",async event=>{
  event.preventDefault();
  if (busy || !upload || sex.value==="") return;
  busy=true;
  predictions=null;
  updateResult();
  enable();
  message("Menyiapkan inferensi…");
  try {
    if (!worker) {
      worker=new Worker("worker.js");
      worker.onmessage=({data})=>{
        if (data.status) message(data.status);
        if (typeof data.progress==="number") {
          progress.hidden=false;
          progress.value=data.progress;
        }
        if (data.preview) preview(new Blob([data.preview],{type:"image/png"}));
        if (data.error) {
          worker.terminate();
          worker=null;
          finish(data.error,true);
        }
        if (data.predictions) {
          predictions=data.predictions;
          updateResult();
          finish("Prediksi selesai. Pratinjau menampilkan hasil prapemrosesan Bram.");
        }
      };
      worker.onerror=()=>{
        worker.terminate();
        worker=null;
        finish("Browser gagal menjalankan mesin prediksi. Muat ulang halaman dan coba lagi.",true);
      };
    }
    const bytes=await upload.arrayBuffer();
    worker.postMessage({upload:bytes,sex:Number(sex.value)},[bytes]);
  } catch(error) {finish(error.message,true);}
});

try {
  const response=await fetch("config.json");
  if (!response.ok) throw new Error("Konfigurasi model belum tersedia.");
  config=await response.json();
  const bytes=config.models.flatMap(model=>model.parts).reduce((sum,part)=>sum+part.bytes,0);
  get("size").textContent=" (sekitar "+Math.round(bytes/1e6)+" MB)";
  enable();
  message("Pilih citra atau gunakan contoh RSNA.");
} catch(error) {message(error.message,true);}
