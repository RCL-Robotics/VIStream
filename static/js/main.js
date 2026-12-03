// Scroll reveal, scene videos and BibTeX copy.
(function () {
  "use strict";

  var hasIO = "IntersectionObserver" in window;

  // Fade-in on scroll.
  var reveal = document.querySelectorAll(".reveal");
  if (hasIO) {
    var revealObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          revealObserver.unobserve(entry.target);
        }
      });
    }, { rootMargin: "0px 0px -8% 0px" });
    reveal.forEach(function (el) { revealObserver.observe(el); });
  } else {
    reveal.forEach(function (el) { el.classList.add("is-visible"); });
  }

  // Play videos only while they are on screen.
  var videos = document.querySelectorAll("video[data-autoplay]");
  if (hasIO) {
    var videoObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        var v = entry.target;
        if (entry.isIntersecting) {
          var p = v.play();
          if (p && p.catch) p.catch(function () {});
        } else {
          v.pause();
        }
      });
    }, { threshold: 0.25 });
    videos.forEach(function (v) { videoObserver.observe(v); });
  }

  // Scene rail switches the result video.
  document.querySelectorAll(".rail[data-target]").forEach(function (rail) {
    var video = document.querySelector(rail.getAttribute("data-target"));
    rail.addEventListener("click", function (event) {
      var item = event.target.closest(".rail-item");
      if (!item || item.classList.contains("is-active")) return;
      rail.querySelectorAll(".rail-item").forEach(function (el) {
        var active = el === item;
        el.classList.toggle("is-active", active);
        el.setAttribute("aria-selected", active ? "true" : "false");
      });
      var name = item.getAttribute("data-video");
      video.poster = "static/videos/" + name + "-poster.webp";
      video.src = "static/videos/" + name + ".mp4";
      var p = video.play();
      if (p && p.catch) p.catch(function () {});
    });
  });

  // BibTeX copy.
  document.querySelectorAll("[data-copy]").forEach(function (button) {
    button.addEventListener("click", function () {
      var target = document.querySelector(button.getAttribute("data-copy"));
      if (!target || !navigator.clipboard) return;
      navigator.clipboard.writeText(target.textContent).then(function () {
        button.textContent = "Copied";
        setTimeout(function () { button.textContent = "Copy"; }, 1500);
      });
    });
  });
})();
