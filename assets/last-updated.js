/*
 * Populates elements with class "data-updated" with a "Data last updated: ..."
 * message based on the HTTP Last-Modified header of one or more data sources
 * listed in the element's data-source attribute (comma-separated). The latest
 * date across all sources is shown. GitHub's raw host omits that header, so
 * _public_data sources use the corresponding commit metadata instead.
 */
(function () {
  var publicDataRoot = "https://raw.githubusercontent.com/xadupre/_public_data/main/";
  var commitsUrl = "https://api.github.com/repos/xadupre/_public_data/commits";

  function format(date) {
    if (!date || isNaN(date.getTime())) return null;
    return date.toISOString().replace("T", " ").replace(/\.\d+Z$/, " UTC");
  }

  function lastModified(url) {
    var publicData = url.startsWith(publicDataRoot);
    var requestUrl = publicData
      ? commitsUrl + "?sha=main&path=" +
        encodeURIComponent(url.slice(publicDataRoot.length)) + "&per_page=1"
      : url;
    return fetch(requestUrl, { method: "HEAD", cache: publicData ? "default" : "no-store" })
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        var lm = r.headers.get("Last-Modified");
        var date = lm ? new Date(lm) : null;
        if (!date || isNaN(date.getTime())) throw new Error("No valid modification date");
        return date;
      })
      .catch(function (error) {
        console.warn("Unable to determine the update time for " + url, error);
        return null;
      });
  }

  function update(el) {
    var raw = el.getAttribute("data-source") || "";
    var sources = raw.split(",").map(function (s) { return s.trim(); }).filter(Boolean);
    if (!sources.length) return;
    Promise.all(sources.map(lastModified)).then(function (dates) {
      var valid = dates.filter(function (d) { return d instanceof Date && !isNaN(d.getTime()); });
      if (!valid.length) {
        el.textContent = "Data update time unavailable.";
        el.style.display = "";
        return;
      }
      var max = new Date(Math.max.apply(null, valid.map(function (d) { return d.getTime(); })));
      var text = format(max);
      if (!text) return;
      el.textContent = "Data last updated: " + text +
        (valid.length < sources.length ? " (some sources unavailable)" : "");
      el.style.display = "";
    });
  }

  function init() {
    var els = document.querySelectorAll(".data-updated");
    for (var i = 0; i < els.length; i++) update(els[i]);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
