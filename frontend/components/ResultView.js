"use client";

import { useState } from "react";
import { MODE_LABELS } from "../lib/api";

const pct = (v) => (v === null || v === undefined ? "n/a" : `${Math.round(v * 100)}%`);
const VERDICT_CLASS = {
  supported: "ok",
  partially_supported: "warn",
  not_supported: "error",
  error: "error",
};

// Answer text with every [n] turned into a clickable citation.
function AnswerText({ text, onCite }) {
  return (
    <div className="answer">
      {text.split("\n").map((line, i) => (
        <p key={i}>
          {line.split(/(\[\d+\])/g).map((piece, j) => {
            const match = piece.match(/^\[(\d+)\]$/);
            return match ? (
              <button key={j} className="cite" onClick={() => onCite(Number(match[1]))}>
                {piece}
              </button>
            ) : (
              <span key={j}>{piece}</span>
            );
          })}
        </p>
      ))}
    </div>
  );
}

function Confidence({ confidence, mode }) {
  const c = confidence.components;
  const rows = [
    ["Retrieval", c.retrieval, mode === "hybrid_rerank" ? null : "needs reranker"],
    ["Citation support", c.citation_support],
    ["Completeness", c.completeness],
    ["Composite", confidence.composite],
  ];
  return (
    <div className="confidence">
      {rows.map(([label, value, note]) => (
        <div key={label} className={label === "Composite" ? "conf-row composite" : "conf-row"}>
          <span>{label}</span>
          <div className="bar"><div style={{ width: pct(value === null ? 0 : value) }} /></div>
          <span className="num" title={value === null && note ? note : undefined}>
            {pct(value)}{value === null && note ? "*" : ""}
          </span>
        </div>
      ))}
      <p className="muted small">
        Weights: {Object.entries(confidence.weights).map(([k, w]) => `${k} ${w}`).join(", ")}
        {confidence.components.retrieval === null && " · *retrieval confidence needs reranker scores"}
      </p>
    </div>
  );
}

function EvidenceCard({ item, onCite }) {
  const [open, setOpen] = useState(false);
  const text = item.text || "";
  return (
    <li className={item.cited ? "evidence cited" : "evidence"}>
      <div className="evidence-head">
        <button className="cite" onClick={() => onCite(item.ref)}>[{item.ref}]</button>
        <strong>{item.source_document}</strong>
        {item.page_number && <span className="muted"> · p. {item.page_number}</span>}
        {item.rerank_score !== null && (
          <span className="muted small"> · rerank {item.rerank_score.toFixed(2)}</span>
        )}
        {item.cited && <span className="badge ok">cited</span>}
      </div>
      {item.section_heading && <div className="muted small">{item.section_heading}</div>}
      <p className="chunk-text">
        {open || text.length <= 280 ? text : `${text.slice(0, 280)}…`}
        {text.length > 280 && (
          <button className="link" onClick={() => setOpen(!open)}>{open ? " less" : " more"}</button>
        )}
      </p>
    </li>
  );
}

export default function ResultView({ result, onCite }) {
  const v = result.citation_verification;
  const correction = result.correction;
  const insufficient = result.insufficient_evidence;
  const cite = (ref) => {
    const item = result.evidence.find((e) => e.ref === ref);
    if (item) onCite(item, result.retrieval_mode);
  };

  return (
    <div className="result">
      <div className="badges">
        <span className={`badge ${result.status === "answered" ? "ok" : result.status === "partial" ? "warn" : "error"}`}>
          {result.status.replace("_", " ")}
        </span>
        <span className="badge">evidence: {result.evidence_status || "n/a"}</span>
        <span className="badge">{MODE_LABELS[result.retrieval_mode]}</span>
        <span className="badge">confidence {pct(result.confidence.composite)}</span>
        <span className="muted small">{(result.latency_ms / 1000).toFixed(1)} s</span>
      </div>

      <AnswerText text={result.answer} onCite={cite} />

      {insufficient && (
        <div className="note">
          <strong>Insufficient evidence</strong> (decided by {insufficient.decided_by}): {insufficient.reason}
          {insufficient.not_established.length > 0 && (
            <ul>{insufficient.not_established.map((n, i) => <li key={i}>Not established: {n}</li>)}</ul>
          )}
        </div>
      )}

      <h3>Confidence</h3>
      <Confidence confidence={result.confidence} mode={result.retrieval_mode} />

      {v && (
        <>
          <h3>Citation verification</h3>
          <p className="small">
            {v.summary.supported}/{v.summary.total_claims} claims supported ·{" "}
            {v.summary.supported_citations}/{v.summary.total_citations} citations supported
            {v.summary.flagged_citations > 0 && ` · ${v.summary.flagged_citations} flagged`}
          </p>
          <ul className="claims">
            {v.claims.map((claim, i) => (
              <li key={i}>
                <span className={`badge ${VERDICT_CLASS[claim.status] || "error"}`}>{claim.status.replace("_", " ")}</span>{" "}
                {claim.statement}{" "}
                {claim.citations.map((c) => (
                  <button key={c.ref} className="cite" title={c.reason} onClick={() => cite(c.ref)}>[{c.ref}]</button>
                ))}
              </li>
            ))}
          </ul>
        </>
      )}

      {correction.enabled && (
        <p className="small muted">
          Corrective retrieval: {correction.triggered
            ? `triggered (${correction.trigger_reason}); rewritten query “${correction.rewritten_query}”, ` +
              `${correction.retry_count}/${correction.max_retries} retries, used attempt ${correction.selected_attempt + 1}`
            : `not needed (evidence graded ${result.grade?.verdict})`}
        </p>
      )}

      <h3>Retrieved evidence ({result.evidence.length}, ranked)</h3>
      <ol className="evidence-list">
        {result.evidence.map((item) => <EvidenceCard key={item.ref} item={item} onCite={cite} />)}
      </ol>
    </div>
  );
}
