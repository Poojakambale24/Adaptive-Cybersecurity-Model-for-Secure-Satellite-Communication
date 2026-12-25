"use strict";
const video = document.querySelector("#orbital-video");
const toggle = document.querySelector("#motion-toggle");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let userChoseMotion = false;

function updateControl() {
  toggle.textContent = video.paused ? "Play" : "Pause";
  toggle.setAttribute("aria-label", video.paused ? "Play animation" : "Pause animation");
}
function playMotion() {
  video.muted = true;
  video.play().catch(() => { updateControl(); });
}
function applyMotionPreference() {
  if (reducedMotion.matches) video.pause();
  else playMotion();
  updateControl();
}
video.addEventListener("play", updateControl);
video.addEventListener("pause", updateControl);
video.addEventListener("error", () => {
  toggle.hidden = true;
  document.querySelector(".visual-label").textContent = "Still visualization";
});
toggle.hidden = false;
toggle.addEventListener("click", () => {
  userChoseMotion = true;
  if (video.paused) playMotion();
  else video.pause();
});
reducedMotion.addEventListener("change", () => {
  if (!userChoseMotion || reducedMotion.matches) applyMotionPreference();
});
applyMotionPreference();
