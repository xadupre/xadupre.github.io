"use strict";

const LATEST_RELEASE_CACHE_TTL = 24 * 60 * 60 * 1000;

function releaseCache() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

// Unauthenticated GitHub API calls are limited to 60 per hour and per IP: cache
// the latest release of each repository and fall back to stale entries on errors.
async function fetchLatestRelease(repository) {
  const storage = releaseCache();
  const key = `github-latest-release:${repository}`;
  let cached = null;
  try {
    cached = JSON.parse(storage?.getItem(key) ?? "null");
  } catch {
    cached = null;
  }
  if (cached && Date.now() - cached.time < LATEST_RELEASE_CACHE_TTL) return cached;
  let entry;
  try {
    const response = await fetch(`https://api.github.com/repos/${repository}/releases/latest`,
      {signal: AbortSignal.timeout(12000)});
    if (response.status === 404) {
      entry = {time: Date.now(), status: 404, release: null};
    } else if (response.ok) {
      const {tag_name, published_at, assets} = await response.json();
      const release = {tag_name, published_at};
      if (Array.isArray(assets)) {
        release.assets = assets.map(({name, browser_download_url}) => ({name, browser_download_url}));
      }
      entry = {time: Date.now(), status: response.status, release};
    } else {
      throw new Error(`HTTP ${response.status}`);
    }
  } catch (error) {
    if (cached) return cached;
    throw error;
  }
  try {
    storage?.setItem(key, JSON.stringify(entry));
  } catch {
    // Storage may be full or disabled; the page still works without the cache.
  }
  return entry;
}
