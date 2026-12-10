const PYTHON = "https://cdn.jsdelivr.net/pyodide/v0.28.3/full/";
const RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
let python;
let configuration;

async function checkedFetch(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error("Gagal memuat " + path);
  return response;
}

async function initialize() {
  if (python) return;
  self.postMessage({status:"Menyiapkan pemroses citra…"});
  importScripts(PYTHON+"pyodide.js", RUNTIME+"ort.wasm.min.js");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = RUNTIME;
  configuration = await (await checkedFetch("config.json")).json();
  const runtime = await loadPyodide({indexURL:PYTHON});
  await runtime.loadPackage(["opencv-python","numpy","pillow"]);
  await runtime.runPythonAsync(await (await checkedFetch("preprocess.py")).text());
  runtime.globals.set("configuration_json",JSON.stringify(configuration));
  await runtime.runPythonAsync("import json\nconfiguration = json.loads(configuration_json)");
  python=runtime;
}

async function loadWeights(model, onBytes) {
  const bytes = new Uint8Array(model.parts.reduce((total,part)=>total+part.bytes,0));
  let position=0;
  for (const part of model.parts) {
    const data=await (await checkedFetch(part.url)).arrayBuffer();
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",data)),
      byte=>byte.toString(16).padStart(2,"0")).join("");
    if (data.byteLength!==part.bytes || hash!==part.sha256) throw new Error("Bobot model tidak lolos pemeriksaan integritas.");
    bytes.set(new Uint8Array(data),position);
    position+=data.byteLength;
    onBytes(data.byteLength);
  }
  return bytes;
}

self.onmessage=async ({data:{upload,sex}})=>{
  try {
    await initialize();
    self.postMessage({status:"Menyiapkan tiga tampilan radiograf…"});
    python.FS.writeFile("/input-image",new Uint8Array(upload));
    try {
      await python.runPythonAsync([
        "with open('/input-image','rb') as f: views = prepare(f.read(),configuration)",
        "with open('/views','wb') as f: f.write(views.tobytes())",
        "Image.fromarray(views[-1]).save('/preview.png')",
        "del views",
      ].join("\n"));
    } finally {
      python.FS.unlink("/input-image");
    }
    const views=python.FS.readFile("/views");
    const preview=python.FS.readFile("/preview.png");
    python.FS.unlink("/views");
    python.FS.unlink("/preview.png");
    self.postMessage({preview},[preview.buffer]);
    const pixels=512*512;
    let received=0;
    const total=configuration.models.flatMap(model=>model.parts).reduce((sum,part)=>sum+part.bytes,0);
    const predictions=[];
    for (const [index,model] of configuration.models.entries()) {
      self.postMessage({status:"Memuat bobot " + model.name + "…", progress:100*received/total});
      const bytes=await loadWeights(model,(count)=>{
        received+=count;
        self.postMessage({progress:100*received/total});
      });
      const session=await ort.InferenceSession.create(bytes,{executionProviders:["wasm"],graphOptimizationLevel:"all"});
      try {
        self.postMessage({status:"Menghitung prediksi " + model.name + "…"});
        const image=new ort.Tensor("float32",Float32Array.from(views.subarray(index*pixels,(index+1)*pixels)),[1,1,512,512]);
        const annotation=new ort.Tensor("int64",BigInt64Array.of(BigInt(sex)),[1]);
        const outputs=await session.run({image,sex:annotation});
        const age=Number(outputs.age.data[0]);
        outputs.age.dispose();
        if (!Number.isFinite(age)) throw new Error("Model menghasilkan nilai tidak valid.");
        predictions.push({name:model.name,age});
      } finally {
        await session.release();
      }
    }
    self.postMessage({predictions});
  } catch (error) {
    const reason=String(error.message || error);
    const friendly=reason.match(/ValueError: (.+)/)?.[1] || reason;
    self.postMessage({error:friendly});
  }
};
