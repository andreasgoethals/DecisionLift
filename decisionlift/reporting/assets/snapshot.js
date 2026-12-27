"use strict";

async function readReport() {
  const snapshot = JSON.parse(document.getElementById("data").textContent);
  if (!snapshot.tables_gzip) return snapshot;
  const {tables_gzip: encoded, ...metadata} = snapshot;
  let bytes;
  if (Uint8Array.fromBase64) {
    bytes = Uint8Array.fromBase64(encoded);
  } else {
    const binary = atob(encoded);
    bytes = new Uint8Array(binary.length);
    for (let i=0; i<bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  const tables = await new Response(stream).json();
  return {...metadata, ...tables};
}

function mountReport(D) {
__RENDER__
}

readReport().then(mountReport).catch(error => {
  const message = document.createElement("p");
  message.setAttribute("role", "alert");
  message.textContent = typeof DecompressionStream === "undefined"
    ? "Open this report in a recent browser that supports gzip decompression."
    : "The report could not load. Reload the page or open a fresh copy.";
  document.getElementById("content").replaceChildren(message);
  console.error(error);
});
