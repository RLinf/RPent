// Point the sidebar language switcher at the same page in the other language.
// Read the Docs serves translations under /en/<version>/... and /zh-cn/<version>/...
// with identical relative paths (EN/ZH parity), so swapping the language segment
// keeps the reader on the same page. Off Read the Docs, the template's root links stay.
(function () {
  "use strict";

  function init() {
    var match = window.location.pathname.match(/^\/(en|zh-cn)\/([^/]+)\/(.*)$/);
    if (!match) return;

    var version = match[2];
    var page = match[3];
    var english = document.querySelector(".rpent-lang-en");
    var chinese = document.querySelector(".rpent-lang-zh");

    if (english) english.setAttribute("href", "/en/" + version + "/" + page);
    if (chinese) chinese.setAttribute("href", "/zh-cn/" + version + "/" + page);
  }

  window.rpentUpdateLanguageSwitcher = init;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
