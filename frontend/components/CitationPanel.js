"use client";

import { useEffect, useState } from "react";
import { getChunk, MODE_LABELS } from "../lib/api";

const VERDICT_CLASS = { supported: "ok", partially_supported: "warn" };

// Side panel for one cited/retrieved chunk. The stored chunk is fetched from
// GET /v1/chunks/{id}; the judge verdicts come from the /v1/ask response.
export default function CitationPanel({ selection, onClose }) {
  const { item, mode } = selection;
  const [chunk, setChunk] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let current = true; // ignore a late response after another citation was opened
    setChunk(null);
    setError(null);
    if (item.chunk_id) {
      getChunk(item.chunk_id)
        .then((c) => current && setChunk(c))
        .catch((e) => current && setError(e.message));
    }
    return () => { current = false; };
  }, [item.chunk_id]);

  return (
    <aside className="panel" role="dialog" aria-label={`Citation ${item.ref}`}>
      <div className="panel-head">
        <h2>Citation [{item.ref}]</h2>
        <button className="link" onClick={onClose}>Close ✕</button>
      </div>
      <p className="muted small">{MODE_LABELS[mode]} · rank {item.rank}</p>
      <dl>
        <dt>Source</dt><dd>{item.source_document}</dd>
        <dt>Section</dt><dd>{item.section_heading || "—"}</dd>
        <dt>Page</dt><dd>{item.page_number ?? "—"}</dd>
        <dt>Rerank score</dt><dd>{item.rerank_score?.toFixed(3) ?? "— (no reranker)"}</dd>
        {chunk && (
          <>
            <dt>Chunk</dt>
            <dd className="small">#{chunk.chunk_index} · {chunk.chunking_strategy} · {chunk.character_count} chars</dd>
            <dt>Chunk id</dt><dd className="small mono">{chunk.chunk_id}</dd>
          </>
        )}
      </dl>

      <h3>Verification</h3>
      {item.verification.length === 0 ? (
        <p className="muted small">No claim in the answer cites this chunk.</p>
      ) : (
        <ul className="claims">
          {item.verification.map((v, i) => (
            <li key={i}>
              <span className={`badge ${VERDICT_CLASS[v.verdict] || "error"}`}>{v.verdict.replace("_", " ")}</span>{" "}
              {v.statement}
              <div className="muted small">{v.reason}</div>
            </li>
          ))}
        </ul>
      )}

      <h3>Chunk text</h3>
      {error && <p className="small error">{error}</p>}
      <pre className="chunk-full">{chunk ? chunk.text : item.text}</pre>
    </aside>
  );
}
