/* rail.js : highlight the current rung on the gate ruler */
(function () {
  'use strict';
  document.addEventListener('DOMContentLoaded', function () {
    var links = Array.prototype.slice.call(document.querySelectorAll('.ruler a'));
    var map = {};
    links.forEach(function (a) { map[a.getAttribute('href').slice(1)] = a; });
    var ids = Object.keys(map), secs = ids.map(function (id) { return document.getElementById(id); }).filter(Boolean);
    function update() {
      var y = window.innerHeight * 0.3, cur = secs[0];
      secs.forEach(function (s) { if (s.getBoundingClientRect().top <= y) cur = s; });
      links.forEach(function (a) {
        var on = cur && a === map[cur.id];
        a.classList.toggle('on', on); a.parentNode.classList.toggle('on', on);
        if (on) a.setAttribute('aria-current', 'location'); else a.removeAttribute('aria-current');
      });
    }
    window.addEventListener('scroll', update, { passive: true });
    window.addEventListener('resize', update);
    update();
  });
})();
