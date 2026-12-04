// Thin client for the FastAPI backend (through the same-origin /api proxy).

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`/api${path}`, options);
  } catch {
    throw new Error("Network error: the frontend server is unreachable.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const error = body?.error;
    const details = Array.isArray(error?.details)
      ? " " + error.details.map((d) => `${d.field}: ${d.message}`).join("; ")
      : "";
    throw new Error(error ? `${error.message}${details}` : `Request failed (HTTP ${response.status}).`);
  }
  return body;
}

export const getHealth = () => request("/health");
export const getConfig = () => request("/v1/config");
export const getDocuments = () => request("/v1/documents");
export const getChunk = (chunkId) => request(`/v1/chunks/${encodeURIComponent(chunkId)}`);

export const ask = (question, retrievalMode, correction) =>
  request("/v1/ask", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ question, retrieval_mode: retrievalMode, correction }),
  });

export function ingest(file, chunkingStrategy) {
  const form = new FormData();
  form.append("file", file);
  form.append("chunking_strategy", chunkingStrategy);
  return request("/v1/ingest", { method: "POST", body: form });
}

export const MODE_LABELS = {
  dense: "Dense only",
  hybrid: "Hybrid (dense + BM25, RRF)",
  hybrid_rerank: "Hybrid + reranker",
};
