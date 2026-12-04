"use client";

import { useEffect, useState } from "react";
import { getDocuments, ingest } from "../lib/api";

export default function Documents({ config }) {
  const [documents, setDocuments] = useState(null);
  const [files, setFiles] = useState([]);
  const [strategy, setStrategy] = useState("recursive");
  const [busy, setBusy] = useState(false);
  const [log, setLog] = useState([]);
  const [error, setError] = useState(null);

  const refresh = () =>
    getDocuments().then(setDocuments).catch((e) => setError(e.message));

  useEffect(() => {
    refresh();
  }, []);

  async function upload(event) {
    event.preventDefault();
    if (!files.length) return;
    setBusy(true);
    setLog([]);
    for (const file of files) {
      try {
        const r = await ingest(file, strategy);
        setLog((l) => [...l, {
          ok: true,
          text: `${r.source_document}: ${r.chunks_indexed} chunks indexed, ` +
                `${r.duplicates_skipped} duplicates skipped (${r.chunking_strategy}).`,
        }]);
      } catch (e) {
        setLog((l) => [...l, { ok: false, text: `${file.name}: ${e.message}` }]);
      }
    }
    setBusy(false);
    setFiles([]);
    event.target.reset();
    refresh();
  }

  return (
    <section className="card">
      <h2>Documents</h2>
      <form onSubmit={upload} className="stack">
        <input
          type="file"
          multiple
          accept={config?.supported_file_types?.join(",")}
          onChange={(e) => setFiles([...e.target.files])}
        />
        <label className="row">
          Chunking
          <select value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            {(config?.chunking_strategies || ["fixed", "recursive", "semantic"]).map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </label>
        <button type="submit" disabled={busy || !files.length}>
          {busy ? "Ingesting…" : "Ingest"}
        </button>
      </form>
      {config && (
        <p className="muted small">
          {config.supported_file_types.join(" ")} · max {config.max_upload_mb} MB · chunk{" "}
          {config.chunk_size}/{config.chunk_overlap} overlap
        </p>
      )}
      {log.map((entry, i) => (
        <p key={i} className={entry.ok ? "small ok" : "small error"}>{entry.text}</p>
      ))}
      {error && <p className="small error">{error}</p>}

      <h3>
        Indexed{documents && ` · ${documents.total_documents} docs · ${documents.total_chunks} chunks`}
      </h3>
      {documents?.documents.length === 0 && (
        <p className="muted small">
          The index is empty. Upload documents above, or load the sample corpus with{" "}
          <code>python -m api.seed</code>.
        </p>
      )}
      <ul className="doc-list">
        {documents?.documents.map((d) => (
          <li key={d.source_document}>
            <strong>{d.source_document}</strong>
            <span className="muted small">
              {" "}{d.chunk_count} chunk{d.chunk_count === 1 ? "" : "s"} · {d.chunking_strategies.join(", ")}
              {d.pages.length > 0 && ` · pages ${d.pages[0]}–${d.pages[d.pages.length - 1]}`}
              {d.section_count > 0 && ` · ${d.section_count} section${d.section_count === 1 ? "" : "s"}`}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}
