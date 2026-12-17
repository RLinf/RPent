// Show the live GitHub star count next to the repository icon in the sidebar.
// The count is cached in localStorage so page loads stay well below GitHub's
// unauthenticated API rate limit.
(function () {
  "use strict";

  var REPO = "RLinf/RPent";
  var CACHE_KEY = "rpent-github-stars";
  var CACHE_TTL = 6 * 60 * 60 * 1000; // 6 hours

  function render(count) {
    if (typeof count !== "number") return;
    var links = document.querySelectorAll(
      '.rpent-sidebar-tools a[href*="github.com/' + REPO + '"]'
    );
    links.forEach(function (link) {
      var badge = link.querySelector(".rpent-gh-stars");
      if (!badge) {
        badge = document.createElement("span");
        badge.className = "rpent-gh-stars";
        link.appendChild(badge);
        link.classList.add("rpent-gh-link");
      }
      badge.textContent = count.toLocaleString("en-US");
    });
  }

  function fetchStars() {
    fetch("https://api.github.com/repos/" + REPO)
      .then(function (resp) {
        return resp.ok ? resp.json() : null;
      })
      .then(function (data) {
        if (!data || typeof data.stargazers_count !== "number") return;
        render(data.stargazers_count);
        try {
          localStorage.setItem(
            CACHE_KEY,
            JSON.stringify({ count: data.stargazers_count, time: Date.now() })
          );
        } catch (_err) {
          // Storage unavailable; ignore.
        }
      })
      .catch(function () {
        // Offline or rate-limited; leave the icon as-is.
      });
  }

  function init() {
    try {
      var cached = JSON.parse(localStorage.getItem(CACHE_KEY) || "null");
      if (cached && typeof cached.count === "number") {
        render(cached.count);
        if (Date.now() - cached.time < CACHE_TTL) return;
      }
    } catch (_err) {
      // Malformed cache; fall through to fetch.
    }
    fetchStars();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
