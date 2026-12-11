(() => {
  const overview = document.getElementById("nefty-design-overview");
  if (!overview || overview.dataset.bound) return;
  overview.dataset.bound = "true";

  const scrolling = overview.closest("[data-testid='stMain']") || document;
  const map = overview.querySelector(".nefty-overview-map");
  const image = overview.querySelector(".nefty-overview-context");
  const sharp = overview.querySelector(".nefty-overview-sharp");
  const arrow = overview.querySelector(".nefty-overview-connector");
  const areas = [...overview.querySelectorAll(".nefty-overview-area")];
  const cards = [...overview.querySelectorAll(".nefty-overview-card")];
  const listeners = new AbortController();
  let activeIndex = -1;
  let frame = 0;

  sharp.style.backgroundImage = `url("${image.src}")`;
  overview.classList.add("is-ready");

  function select(index) {
    if (index === activeIndex) return;
    activeIndex = index;
    areas.forEach((area, i) => {
      if (i === index) area.setAttribute("aria-current", "true");
      else area.removeAttribute("aria-current");
      cards[i].classList.toggle("is-active", i === index);
    });
    const {left, top, width, height} = areas[index].style;
    sharp.style.clipPath = `inset(${top} calc(100% - ${left} - ${width}) calc(100% - ${top} - ${height}) ${left})`;
  }

  function drawConnector() {
    const bounds = overview.getBoundingClientRect();
    const source = areas[activeIndex].getBoundingClientRect();
    const target = cards[activeIndex].getBoundingClientRect();
    const stacked = target.left < map.getBoundingClientRect().right;
    const targetVisibleBelowMap = target.top > map.getBoundingClientRect().bottom - 1;
    arrow.hidden = stacked && !targetVisibleBelowMap;
    if (arrow.hidden) return;

    const x1 = stacked ? (source.left + source.right) / 2 : source.right;
    const y1 = stacked ? source.bottom : (source.top + source.bottom) / 2;
    const x2 = stacked ? x1 : target.left;
    const y2 = stacked ? target.top : Math.min(Math.max(y1, target.top + 25), target.bottom - 25);
    const dx = x2 - x1;
    const dy = y2 - y1;
    arrow.style.left = `${x1 - bounds.left}px`;
    arrow.style.top = `${y1 - bounds.top - 1}px`;
    arrow.style.width = `${Math.hypot(dx, dy)}px`;
    arrow.style.transform = `rotate(${Math.atan2(dy, dx)}rad)`;
  }

  function sync() {
    frame = 0;
    const mapBounds = map.getBoundingClientRect();
    const stacked = cards[0].getBoundingClientRect().left < mapBounds.right;
    const readingY = stacked ? Math.max(window.innerHeight * 0.69, mapBounds.bottom + 42)
      : window.innerHeight * 0.42;
    const index = cards.findIndex(card => card.getBoundingClientRect().bottom > readingY);
    select(index < 0 ? cards.length - 1 : index);
    drawConnector();
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(sync);
  }

  areas.forEach((area, index) => {
    area.addEventListener("click", event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const card = cards[index];
      card.scrollIntoView({block: "start", behavior: "instant"});
      card.focus({preventScroll: true});
      select(index);
      drawConnector();
    }, {signal: listeners.signal});
  });
  scrolling.addEventListener("scroll", schedule, {passive: true, signal: listeners.signal});
  const resize = new ResizeObserver(schedule);
  resize.observe(overview);
  const detach = new MutationObserver(() => {
    if (overview.isConnected) return;
    listeners.abort();
    resize.disconnect();
    detach.disconnect();
    if (frame) cancelAnimationFrame(frame);
  });
  detach.observe(document.body, {childList: true, subtree: true});
  select(0);
  drawConnector();
})();
