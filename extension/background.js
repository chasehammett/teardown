importScripts("common.js");

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: "td-page", title: "Tear down this song", contexts: ["page", "audio", "video"] });
  chrome.contextMenus.create({ id: "td-link", title: "Tear down linked song", contexts: ["link"] });
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  const url = cleanUrl(info.linkUrl || info.srcUrl || info.pageUrl || tab?.url);
  try {
    const job = await sendUrl(url, info.linkUrl ? null : null);
    notify("Sent to Teardown", job.title || url);
  } catch (e) {
    notify("Teardown couldn't take it", e.message.includes("Failed to fetch")
      ? "Is the app running? Start it with: teardown serve" : e.message);
  }
});

function notify(title, message) {
  chrome.notifications.create({ type: "basic", iconUrl: "icons/icon128.png", title, message: String(message).slice(0, 200) });
}
