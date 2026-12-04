// Same-origin proxy: the browser calls /api/<path>, this forwards to the FastAPI backend.
// BACKEND_URL is read at request time, so one build works locally (http://localhost:8000)
// and in Docker Compose (http://backend:8000) without rebuilding or CORS.
import { Agent, fetch } from "undici";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const BACKEND_URL = (process.env.BACKEND_URL || "http://localhost:8000").replace(/\/$/, "");
// One ask runs several sequential LLM calls (each up to LLM_TIMEOUT_SECONDS), so allow
// longer than fetch's default 300 s before giving up on the backend's response.
const TIMEOUT_MS = Number(process.env.BACKEND_TIMEOUT_MS || 15 * 60 * 1000);
const dispatcher = new Agent({ headersTimeout: TIMEOUT_MS, bodyTimeout: TIMEOUT_MS });

async function proxy(request, { params }) {
  const { path } = await params;
  const search = new URL(request.url).search;
  const target = `${BACKEND_URL}/${path.map(encodeURIComponent).join("/")}${search}`;

  const headers = new Headers();
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);

  const init = { method: request.method, headers, dispatcher };
  if (request.method !== "GET" && request.method !== "HEAD") {
    init.body = request.body; // streamed (multipart uploads included)
    init.duplex = "half";
  }

  try {
    const response = await fetch(target, init);
    return new Response(response.body, {
      status: response.status,
      headers: { "content-type": response.headers.get("content-type") || "application/json" },
    });
  } catch (error) {
    const code = error?.cause?.code || error?.code || "";
    const timedOut = code.includes("TIMEOUT");
    return Response.json(
      timedOut
        ? { error: { code: "backend_timeout", message: `The API did not respond within ${TIMEOUT_MS / 1000} s.` } }
        : { error: { code: "backend_unreachable", message: `Cannot reach the API at ${BACKEND_URL}.` } },
      { status: timedOut ? 504 : 502 },
    );
  }
}

export { proxy as GET, proxy as POST };
