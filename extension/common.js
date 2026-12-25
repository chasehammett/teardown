// Shared helpers for popup + background
const DEFAULT_SERVER = "http://127.0.0.1:8765";

async function authHeaders() {
  const { password } = await chrome.storage.sync.get({ password: "" });
  return password ? { Authorization: "Basic " + btoa("teardown:" + password) } : {};
}

async function getServer() {
  const { server } = await chrome.storage.sync.get({ server: DEFAULT_SERVER });
  return server.replace(/\/+$/, "");
}

async function sendUrl(url, title) {
  const server = await getServer();
  const r = await fetch(`${server}/api/jobs/url`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(await authHeaders()) },
    body: JSON.stringify({ url, title: title || null, stems: true }),
  });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
  return body;
}

// Strip playlist / timestamp noise so yt-dlp grabs just the one track
function cleanUrl(u) {
  try {
    const url = new URL(u);
    if (/(^|\.)youtube\.com$/.test(url.hostname) && url.searchParams.get("v")) {
      return `https://www.youtube.com/watch?v=${url.searchParams.get("v")}`;
    }
    if (url.hostname === "youtu.be") return `https://youtu.be${url.pathname}`;
    if (/(^|\.)music\.youtube\.com$/.test(url.hostname) && url.searchParams.get("v")) {
      return `https://music.youtube.com/watch?v=${url.searchParams.get("v")}`;
    }
    return u;
  } catch { return u; }
}
