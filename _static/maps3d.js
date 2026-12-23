/* Interactive 3D maps: draws the atoms and isosurface meshes of a JSON file with 3Dmol.js. */
(function () {
  var CDN = "https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js";
  var COLORS = { C: "#8c8c8c", H: "#c4c4c4", N: "#4f7be8", O: "#e0443c" };
  var HEIGHT = 340;

  function decode(text, Type) {
    var raw = atob(text);
    var bytes = new Uint8Array(raw.length);
    for (var i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    return new Type(bytes.buffer);
  }

  function surface(viewer, s) {
    var flat = decode(s.vertices, Int16Array);
    var vertices = [];
    for (var i = 0; i < flat.length; i += 3) {
      vertices.push({ x: flat[i] * 0.005, y: flat[i + 1] * 0.005, z: flat[i + 2] * 0.005 });
    }
    viewer.addCustom({
      vertexArr: vertices,
      normalArr: [],
      faceArr: Array.from(decode(s.faces, Uint16Array)),
      color: s.colour,
      alpha: 0.85,
    });
  }

  function draw(parent, view) {
    var box = document.createElement("div");
    box.className = "ff-map-view";
    if (view.title) {
      var title = document.createElement("div");
      title.className = "ff-map-title";
      title.textContent = view.title;
      box.appendChild(title);
    }
    var canvas = document.createElement("div");
    canvas.className = "ff-map-canvas";
    canvas.style.height = HEIGHT + "px";
    box.appendChild(canvas);
    parent.appendChild(box);
    var viewer = $3Dmol.createViewer(canvas, { backgroundAlpha: 0 });
    viewer.addModel(view.xyz, "xyz");
    viewer.setStyle({}, { stick: { radius: 0.07 }, sphere: { scale: 0.22 } });
    Object.keys(COLORS).forEach(function (el) {
      viewer.setStyle({ elem: el }, {
        stick: { radius: 0.07, color: COLORS[el] },
        sphere: { scale: el === "H" ? 0.13 : 0.19, color: COLORS[el] },
      });
    });
    view.surfaces.forEach(function (s) { surface(viewer, s); });
    viewer.zoomTo({}, 0);
    viewer.rotate(-35, "x", 0);
    viewer.rotate(25, "y", 0);
    viewer.zoom(1.8, 0);
    viewer.render();
    return viewer;
  }

  function link(viewers) {
    var busy = false;
    viewers.forEach(function (source) {
      source.setViewChangeCallback(function () {
        if (busy) return;
        busy = true;
        var current = source.getView();
        viewers.forEach(function (other) {
          if (other !== source) { other.setView(current); }
        });
        busy = false;
      });
    });
  }

  function init(node) {
    var parent = node.querySelector(".ff-map-views");
    fetch(node.getAttribute("data-src"))
      .then(function (response) {
        if (!response.ok) throw new Error("Cannot load the map data");
        return response.json();
      })
      .then(function (data) {
        var viewers = data.views.map(function (view) { return draw(parent, view); });
        if (viewers.length > 1) {
          viewers.forEach(function (v) { v.setView(viewers[0].getView()); });
          link(viewers);
        }
        node.classList.add("ff-map-ready");
        window.addEventListener("resize", function () {
          viewers.forEach(function (v) { v.resize(); v.render(); });
        });
      })
      .catch(function () { parent.replaceChildren(); });
  }

  function start() {
    var nodes = document.querySelectorAll(".ff-map");
    if (!nodes.length || window.location.protocol === "file:") return;
    var script = document.createElement("script");
    script.src = CDN;
    script.onload = function () { nodes.forEach(init); };
    document.head.appendChild(script);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
