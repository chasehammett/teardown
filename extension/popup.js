const $ = id => document.getElementById(id);
let tabUrl = "", tabTitle = "";

async function checkServer() {
  const server = await getServer();
  $("server").value = server;
  try {
    const h = await (await fetch(`${server}/api/health`)).json();
    $("status").textContent = h.url_import ? "connected" : "connected · no yt-dlp";
    $("status").className = "status ok";
    $("send").disabled = !h.url_import || !/^https?:/.test(tabUrl);
    if (!h.url_import) setMsg("The app needs yt-dlp for links: pip install yt-dlp", true);
    return true;
  } catch {
    $("status").textContent = "not running";
    $("status").className = "status down";
    $("send").disabled = true;
    setMsg("Start the app first: teardown serve", true);
    return false;
  }
}

function setMsg(t, err) { $("msg").textContent = t; $("msg").className = "msg" + (err ? " err" : ""); }

async function watch(jobId) {
  const server = await getServer();
  $("bar").style.display = "block";
  const poll = async () => {
    try {
      const j = await (await fetch(`${server}/api/jobs/${jobId}`, { headers: await authHeaders() })).json();
      $("fill").style.width = Math.round((j.status === "done" ? 1 : j.progress) * 100) + "%";
      if (j.status === "error") { setMsg(j.error, true); return; }
      if (j.status === "done") {
        setMsg("Done. Opening…");
        chrome.tabs.create({ url: `${server}/#${encodeURIComponent(j.result)}` });
        return;
      }
      setMsg(j.message);
      setTimeout(poll, 1000);
    } catch (e) { setMsg(e.message, true); }
  };
  poll();
}

$("send").onclick = async () => {
  $("send").disabled = true;
  try {
    const job = await sendUrl(tabUrl);
    await chrome.storage.local.set({ lastJob: job.id });
    setMsg("Queued");
    watch(job.id);
  } catch (e) {
    setMsg(e.message, true);
    $("send").disabled = false;
  }
};

$("openApp").onclick = async () => chrome.tabs.create({ url: await getServer() });
$("server").onchange = async e => { await chrome.storage.sync.set({ server: e.target.value.trim() || DEFAULT_SERVER }); checkServer(); };
$("password").onchange = async e => { await chrome.storage.sync.set({ password: e.target.value }); checkServer(); };
chrome.storage.sync.get({ password: "" }).then(({ password }) => { $("password").value = password; });

(async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  tabUrl = cleanUrl(tab?.url || "");
  tabTitle = (tab?.title || "").replace(/ - YouTube$/, "");
  $("title").textContent = tabTitle || "–";
  $("url").textContent = tabUrl;
  await checkServer();
  // Resume progress for the last job if the popup was closed mid-run
  const { lastJob } = await chrome.storage.local.get("lastJob");
  if (lastJob) {
    try {
      const j = await (await fetch(`${await getServer()}/api/jobs/${lastJob}`, { headers: await authHeaders() })).json();
      if (j.status && j.status !== "done" && j.status !== "error") { setMsg(j.message); watch(lastJob); }
    } catch {}
  }
})();
